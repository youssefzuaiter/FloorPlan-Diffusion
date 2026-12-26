"""Rooms that stay while the others are drawn again."""

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon

from src.v2.build import build_plan
from src.v2.data import MAX_CORNERS
from src.v2.dataset import COORD_SCALE, encode, stretched
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.request import around, finish
from src.v2.sample import generate
from src.v2.train import diffusion_loss, keep_some, make_scheduler
from tests.test_furniture import G, SHAPES


def ccw(p):
    c = np.array(p, float)
    x, y = c.T
    return c if (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() > 0 else c[::-1]


FLOOR = {"rooms": [{"group": g, "corners": ccw(s).tolist(), "area_m2": Polygon(s).area} for g, s in zip(G, SHAPES)]}
FLOOR["area_m2"] = sum(r["area_m2"] for r in FLOOR["rooms"])


def tiny(keep=True):
    torch.manual_seed(0)
    m = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=1, keep=keep))
    torch.nn.init.normal_(m.out.weight, std=0.1)
    return m.eval()


def test_some_rooms_are_kept_but_never_all():
    b = {k: v[None].repeat(400, *[1] * v.dim()) for k, v in encode(FLOOR).items()}
    kept = keep_some(b["valid"], b["room_idx"], 0.7, torch.Generator().manual_seed(0)).view(400, -1, MAX_CORNERS)
    real = b["valid"].view(400, -1, MAX_CORNERS)
    rooms = kept.any(-1)
    assert ((kept == real) | ~rooms[..., None]).all() and not (kept & ~real).any()  # whole rooms, and only real corners
    n = rooms.sum(1)
    assert n.max() == len(SHAPES) - 1 and 0.6 < (n > 0).float().mean() < 0.8
    assert set(n.tolist()) == set(range(len(SHAPES)))
    one = {"rooms": FLOOR["rooms"][:1], "area_m2": 9.0}
    assert not keep_some(encode(one)["valid"][None], encode(one)["room_idx"][None], 1.0).any()  # nothing would be left to draw


def test_only_the_other_rooms_are_learned():
    b = {k: torch.stack([v, v]) for k, v in encode(FLOOR).items()}
    m, seen = tiny(), {}
    forward = m.forward
    m.forward = lambda x, t, c, drop=None: seen.update(x=x, kept=c["kept"]) or forward(x, t, c, drop)
    loss = diffusion_loss(m, make_scheduler(), b, "cpu", 0.0, torch.Generator().manual_seed(3), keep=1.0)
    assert seen["kept"].any() and torch.equal(seen["x"][seen["kept"]], b["corners"][seen["kept"]])  # shown without noise
    assert not torch.isclose(seen["x"], b["corners"]).all(-1)[b["valid"] & ~seen["kept"]].any() and torch.isfinite(loss)


def test_kept_rooms_come_back_unchanged():
    program = FLOOR | {"rooms": [r | ({"keep": r["corners"]} if i in (0, 2) else {}) for i, r in enumerate(FLOOR["rooms"])]}
    drawn = generate(tiny(), [program], steps=4, seed=1)[0]
    for i, r in enumerate(FLOOR["rooms"]):
        assert (np.abs(drawn[i] - np.array(r["corners"])).max() < 1e-5) == (i in (0, 2))
    with pytest.raises(ValueError, match="not trained"):
        generate(tiny(keep=False), [program], steps=2)


def test_older_weights_draw_the_same_with_the_new_input():
    old, new = tiny(keep=False), tiny()
    new.load_state_dict(old.state_dict(), strict=False)
    a, b = (generate(m, [FLOOR], steps=4, seed=2)[0] for m in (old, new))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_a_finished_plan_becomes_the_start_of_a_new_one():
    plan = build_plan(SHAPES, G, 51.0)
    done = {"plan": plan, "groups": plan["groups"], "types": [""] * len(G), "drawn": [ccw(s) for s in SHAPES]}
    p = around(done, [1])
    x0, y0, x1, y1 = (f([Polygon(r["corners"]).bounds[k] for r in p["rooms"]]) for k, f in enumerate((min, min, max, max)))
    assert "keep" in p["rooms"][1] and sum("keep" in r for r in p["rooms"]) == 1 and max(abs(x0 + x1), abs(y0 + y1)) < 1.0
    assert Polygon(p["rooms"][1]["corners"]).area == pytest.approx(plan["rooms"][1].area, abs=0.01)
    before = [np.array(r["corners"]) for r in around(done, list(range(len(G))))["rooms"]]
    again = finish(p, before, p["area_m2"])
    cell = Polygon(p["rooms"][1]["keep"])  # the old rooms are one valid answer, and the kept one may not have moved at all
    assert again["plan"]["cells"][1].symmetric_difference(cell).area < 0.01 * cell.area and again["groups"][1] == done["groups"][1]
    moved = [r + ([3.0, 0.0] if i == 1 else [0.0, 0.0]) for i, r in enumerate(before)]
    assert finish(p, moved, p["area_m2"]) is None


def test_stretched_homes_keep_straight_walls_and_stay_on_the_canvas():
    f = stretched(FLOOR | {"outline": [[-4, -3], [4, -3], [4, 3], [-4, 3]]}, np.array([1.1, 0.9]))
    assert f["area_m2"] == pytest.approx(FLOOR["area_m2"] * 0.99) and f["outline"][1] == pytest.approx([4.4, -2.7])
    for a, b in zip(FLOOR["rooms"], f["rooms"]):
        assert b["area_m2"] == pytest.approx(Polygon(b["corners"]).area, rel=0.01) and len(a["corners"]) == len(b["corners"])
        c = np.array(b["corners"])
        assert (np.isclose(c, np.roll(c, -1, 0)).any(1)).all()
    huge = stretched(FLOOR, np.array([50.0, 50.0]))
    assert max(np.abs(r["corners"]).max() for r in huge["rooms"]) == pytest.approx(COORD_SCALE)
