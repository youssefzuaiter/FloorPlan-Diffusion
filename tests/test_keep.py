"""Rooms that stay while the others are drawn again."""

import numpy as np
import pytest
import torch
from shapely.affinity import translate
from shapely.geometry import MultiPolygon, Polygon, box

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
    p, outer = around(done, [1])
    x0, y0, x1, y1 = (f([Polygon(r["corners"]).bounds[k] for r in p["rooms"]]) for k, f in enumerate((min, min, max, max)))
    assert "keep" in p["rooms"][1] and sum("keep" in r for r in p["rooms"]) == 1 and max(abs(x0 + x1), abs(y0 + y1)) < 1.0
    assert Polygon(p["rooms"][1]["corners"]).area == pytest.approx(plan["rooms"][1].area, abs=0.01)
    before = [np.array(r["corners"]) for r in around(done, list(range(len(G))))[0]["rooms"]]
    assert outer.area == pytest.approx(plan["outer"].area) and "outline" in p and max(abs(outer.bounds[0] + outer.bounds[2]), abs(outer.bounds[1] + outer.bounds[3])) < 0.01
    again = finish(p, before, p["area_m2"], outer)
    assert again["plan"]["outer"].symmetric_difference(outer).area < 0.001 * outer.area  # the building stays as it was
    cell = Polygon(p["rooms"][1]["keep"])  # the old rooms are one valid answer, and the kept one may not have moved at all
    assert again["plan"]["cells"][1].symmetric_difference(cell).area < 0.01 * cell.area and again["groups"][1] == done["groups"][1]
    moved = [r + ([3.0, 0.0] if i == 1 else [0.0, 0.0]) for i, r in enumerate(before)]
    assert finish(p, moved, p["area_m2"], outer) is None
    given = translate(plan["outer"], 5, 0)  # a home that filled a given outline is not moved
    assert around(done | {"outer": given}, [1])[1] is given
    two = done | {"plan": plan | {"outer": MultiPolygon([box(0, 0, 4, 4), box(9, 0, 12, 4)])}}
    program, none = around(two, [1])  # the model can't be given a building in two blocks: only the rooms stay
    assert none is None and "outline" not in program and "keep" in program["rooms"][1]


def test_the_model_is_asked_for_larger_rooms_only_around_kept_ones():
    from src.v2.request import KEEP_ASK, asked
    room = lambda area, **more: {"group": 1, "area_m2": area, "corners": [[0, 0]] * 4} | more
    kept, plain = {"area_m2": 30, "rooms": [room(10, keep=[[0, 0]]), room(20)]}, {"area_m2": 30, "rooms": [room(10), room(20)]}
    got = asked(kept)
    assert [r["area_m2"] for r in got["rooms"]] == [10, 20 * KEEP_ASK] and abs(got["area_m2"] - (10 + 20 * KEEP_ASK)) < 1e-9
    assert kept["area_m2"] == 30 and kept["rooms"][1]["area_m2"] == 20  # the plan is still checked against what the person wants
    assert asked(plain) is plain and asked(kept | {"outline": [[0, 0]]})["area_m2"] == 30


def test_stretched_homes_keep_straight_walls_and_stay_on_the_canvas():
    f = stretched(FLOOR | {"outline": [[-4, -3], [4, -3], [4, 3], [-4, 3]]}, np.array([1.1, 0.9]))
    assert f["area_m2"] == pytest.approx(FLOOR["area_m2"] * 0.99) and f["outline"][1] == pytest.approx([4.4, -2.7])
    for a, b in zip(FLOOR["rooms"], f["rooms"]):
        assert b["area_m2"] == pytest.approx(Polygon(b["corners"]).area, rel=0.01) and len(a["corners"]) == len(b["corners"])
        c = np.array(b["corners"])
        assert (np.isclose(c, np.roll(c, -1, 0)).any(1)).all()
    huge = stretched(FLOOR, np.array([50.0, 50.0]))
    assert max(np.abs(r["corners"]).max() for r in huge["rooms"]) == pytest.approx(COORD_SCALE)


def test_the_page_draws_the_rest_again_and_keeps_the_old_plan_to_compare(tmp_path, monkeypatch):
    import app_v2
    from src.v2 import page
    monkeypatch.setattr(app_v2, "OUTPUT_DIR", tmp_path / "runs")
    monkeypatch.setattr(app_v2, "SAVED_DIR", tmp_path / "saved")
    plan = build_plan(SHAPES, G, 51.0)
    asked = []

    class Fake:
        device, area_range, filler, keeper, found = "cpu", (25, 190), None, "weights", 2
        usual_area = lambda self, rooms: (30, 60)
        result = lambda self, k: {"area": 51, "rooms": 5, "tries": k + 1, "plan": plan, "groups": plan["groups"], "types": [""] * 5, "drawn": [ccw(s) for s in SHAPES]}
        plans = lambda self, *a, **k: [self.result(0)]

        def redraw(self, done, keep, seed, on_try):
            asked.append((keep, done["outer"], len(done["drawn"])))
            return [self.result(k) for k in range(self.found)]

    building = plan["outer"]
    old = app_v2.make(Fake(), 51, 5, 7, outer=building)["plans"][0]
    assert "data-redraw" in page.plan_sheet(old, 0, 1, can_keep=True) and "data-redraw" not in page.plan_sheet(old, 0, 1)
    assert page.plan_sheet(old, 0, 1, can_keep=True, keep=[1, 4]).count('class="kept"') == 4  # in the list and in the drawing
    calls = {f.fn.__name__: f.fn for f in app_v2.build_demo(Fake()).fns.values() if f.fn}
    event = type("E", (), {"keep": [4, 1]})()
    found, _, sheet, *_ = calls["draw_rest"]([old], 0, True, event, progress=lambda *a, **k: None)
    assert asked == [([1, 4], building, 5)] and len(found) == 3 and "before" in found[0] and "Before" in page.strip(found)
    assert ("The rooms you kept", "2, unchanged") in found[1]["checks"] and "Rooms kept" in sheet and "Seed" not in sheet
    Fake.found = 0
    made, *_, said, at = calls["draw_rest"]([old], 0, True, event, progress=lambda *a, **k: None)
    assert "plans" not in str(made) and "No other plan fits around these rooms in 64 tries" in said


def test_rooms_can_only_be_kept_in_a_building_that_was_given(tmp_path, monkeypatch):
    """Around rooms of a plan by area, too few homes got a new plan in the check (76.1 %, the target was 80 %): not offered."""
    import app_v2
    monkeypatch.setattr(app_v2, "OUTPUT_DIR", tmp_path / "runs")
    monkeypatch.setattr(app_v2, "SAVED_DIR", tmp_path / "saved")
    plan = build_plan(SHAPES, G, 51.0)

    class Fake:
        device, area_range, filler, keeper = "cpu", (25, 190), "weights", "weights"
        usual_area = lambda self, rooms: (30, 60)
        plans = lambda self, *a, **k: [{"area": 51, "rooms": 5, "tries": 1, "plan": plan, "groups": plan["groups"], "types": [""] * 5, "drawn": [ccw(s) for s in SHAPES]}]

    sheet = lambda planner, p: {f.fn.__name__: f.fn for f in app_v2.build_demo(planner).fns.values() if f.fn}["pick_plan"]([p], True, type("E", (), {"index": 0})())[0]
    by_area, in_building = (app_v2.make(Fake(), 51, 5, 7, outer=o)["plans"][0] for o in (None, plan["outer"]))
    assert "data-redraw" in sheet(Fake(), in_building) and "data-redraw" not in sheet(Fake(), by_area)
    monkeypatch.setattr(Fake, "keeper", None)
    assert "data-redraw" not in sheet(Fake(), in_building)  # no weights for it
