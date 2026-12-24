"""Outlines: from training homes and from uploaded CAD drawings."""

import ezdxf
import numpy as np
import pytest
import torch
from shapely.affinity import translate
from shapely.geometry import Polygon

from src.v2.build import build_plan
from src.v2.data import GROUPS, MAX_CORNERS
from src.v2.dataset import encode
from src.v2.export import save_dxf
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.outline import OutlineError, outline_of, read_outline

G = [GROUPS.index(n) for n in ("living", "bedroom", "bath", "entry")]
L = [(0, 0), (12, 0), (12, 5), (8, 5), (8, 9), (0, 9)]  # 92 m²


def drawing(tmp_path, pts, units=4, scale=1000.0, turn=0.0, layer="0", lines=False, extra=None):
    doc = ezdxf.new(units=units)
    doc.header["$INSUNITS"] = units
    a = np.radians(turn)
    q = np.array(pts, float) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * scale + 300
    msp = doc.modelspace()
    if lines:
        for p, r in zip(q, np.roll(q, -1, axis=0)):
            msp.add_line(p, r, dxfattribs={"layer": layer})
    else:
        msp.add_lwpolyline(q, close=True, dxfattribs={"layer": layer})
    if extra:
        extra(msp)
    doc.saveas(tmp_path / "in.dxf")
    return tmp_path / "in.dxf"


@pytest.mark.parametrize("units,scale", [(4, 1000), (5, 100), (6, 1), (1, 1 / 0.0254)])
def test_the_outline_comes_back_in_metres(tmp_path, units, scale):
    p, notes = read_outline(drawing(tmp_path, L, units, scale))
    assert p.area == pytest.approx(92, abs=0.05) and len(p.exterior.coords) == 7 and not notes
    x0, y0, x1, y1 = p.bounds
    assert x0 == pytest.approx(-x1, abs=0.002) and y0 == pytest.approx(-y1, abs=0.002)


def test_missing_units_are_guessed_and_said(tmp_path):
    p, notes = read_outline(drawing(tmp_path, L, units=0, scale=1000))
    assert p.area == pytest.approx(92, abs=0.05) and "millimetres" in notes[0]


def test_separate_lines_and_a_turned_drawing(tmp_path):
    p, notes = read_outline(drawing(tmp_path, L, lines=True, turn=20))
    assert p.area == pytest.approx(92, abs=0.1) and len(p.exterior.coords) == 7 and "turned" in notes[0]


def test_the_outline_layer_wins_over_the_sheet_frame(tmp_path):
    frame = lambda msp: msp.add_lwpolyline([(-9000, -9000), (30000, -9000), (30000, 20000), (-9000, 20000)], close=True)
    p, _ = read_outline(drawing(tmp_path, L, layer="Outline", extra=frame))
    assert p.area == pytest.approx(92, abs=0.05)


@pytest.mark.parametrize("pts,words", [([(0, 0), (10, 0), (13, 6), (0, 9)], "slanted"), ([(0, 0), (2, 0), (2, 3), (0, 3)], "6 m²"),
                                       ([(0, 0), (40, 0), (40, 5), (0, 5)], "40.0 m long")])
def test_what_the_model_cannot_draw_is_refused(tmp_path, pts, words):
    with pytest.raises(OutlineError, match=words):
        read_outline(drawing(tmp_path, pts))


def test_no_outline_and_no_drawing(tmp_path):
    with pytest.raises(OutlineError, match="closed"):
        read_outline(drawing(tmp_path, [(0, 0), (9, 0)], lines=True))
    (tmp_path / "x.dxf").write_text("hello")
    with pytest.raises(OutlineError, match="can't be read"):
        read_outline(tmp_path / "x.dxf")


def test_our_own_drawing_gives_the_outline_back(tmp_path):
    plan = build_plan([[(0, 0), (5, 0), (5, 4), (0, 4)], [(5, 0), (9, 0), (9, 4), (5, 4)], [(0, 4), (3, 4), (3, 6), (0, 6)],
                       [(3, 4), (7, 4), (7, 6), (3, 6)]], G, 50.0)
    p, _ = read_outline(save_dxf(plan, G, tmp_path / "plan.dxf"))
    real = Polygon(plan["outer"].exterior)
    x0, y0, x1, y1 = real.bounds
    assert p.symmetric_difference(translate(real, -(x0 + x1) / 2, -(y0 + y1) / 2)).area < 0.005 * real.area  # not mirrored


def test_outline_of_a_home_ignores_uneven_walls():
    rooms = [[(0, 0), (4, 0), (4, 5), (0, 5)], [(4.1, 0.1), (8, 0.1), (8, 5), (4.1, 5)]]
    o = outline_of(rooms)
    assert len(o) == 4 and Polygon(o).area == pytest.approx(40, rel=0.02)
    assert outline_of([rooms[0], [(9, 0), (12, 0), (12, 3), (9, 3)]]) is None  # two blocks


# ------------------------------------------------------------------------------------------------ the model's input
HOME = {"area_m2": 40.0, "rooms": [{"type": "", "group": g, "area_m2": a, "corners": c} for g, a, c in (
    (1, 20.0, [[-4, -2.5], [0, -2.5], [0, 2.5], [-4, 2.5]]), (2, 18.0, [[0.1, -2.5], [4, -2.5], [4, 2.5], [0.1, 2.5]]))]}
LONG = [[-4, -2.5], [4, -2.5], [4, 1], [2, 1], [2, 2.5], [-4, 2.5]]


def small_model(**kw):
    torch.manual_seed(0)
    m = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=2, **kw)).eval()
    for name, w in m.named_parameters():  # the parts that start at zero
        if name.startswith("out.") or any(x in name for x in ("to_corner", "to_time", "outline_in.o.")):
            torch.nn.init.normal_(w, std=0.1)
    return m


def batch(*homes, **kw):
    parts = [encode(h, **kw) for h in homes]
    return {k: torch.stack([p[k] for p in parts]) for k in parts[0]}


def test_without_an_outline_the_model_is_the_old_one():
    old, new = small_model(), small_model(outline=True)
    assert all(k.startswith("outline_in") for k in new.load_state_dict(old.state_dict(), strict=False).missing_keys)
    b, t = batch(HOME), torch.tensor([500])
    x = torch.randn(b["corners"].shape)
    assert torch.allclose(old(x, t, b), new(x, t, b), atol=1e-6)
    assert not torch.allclose(new(x, t, b), new(x, t, batch(HOME | {"outline": LONG})), atol=1e-4)


def test_a_home_is_drawn_the_same_next_to_a_home_with_a_longer_outline():
    m, t = small_model(outline=True), torch.tensor([500, 500, 500])
    b = batch(HOME | {"outline": LONG[:2] + [[4, 2.5], [-4, 2.5]]}, HOME | {"outline": LONG}, HOME)
    x = torch.randn(1, *b["corners"].shape[1:]).expand(3, -1, -1)
    together = m(x, t, b)
    for i in range(3):
        alone = m(x[i:i + 1], t[:1], {k: v[i:i + 1] for k, v in b.items()})
        assert torch.allclose(together[i], alone[0], atol=1e-5)


@pytest.mark.parametrize("sym", range(8))
def test_the_outline_turns_with_the_rooms(sym):
    d = encode(HOME | {"outline": LONG}, sym)
    p = Polygon(d["outline"][d["outline_valid"]].numpy())
    rooms = [Polygon(d["corners"][s:s + 4].numpy()) for s in (0, MAX_CORNERS)]
    assert p.exterior.is_ccw and all(r.exterior.is_ccw for r in rooms)
    assert p.buffer(1e-4).contains(rooms[0]) and rooms[1].difference(p).area * 12.8**2 == pytest.approx(3, abs=0.01)


def test_a_new_outline_model_starts_exactly_like_the_old_weights():
    torch.manual_seed(1)
    new, b, t = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=2, outline=True)), batch(HOME | {"outline": LONG}), torch.tensor([500])
    torch.nn.init.normal_(new.out.weight)
    x = torch.randn(b["corners"].shape)
    assert torch.allclose(new(x, t, b), new(x, t, batch(HOME)), atol=1e-6)


def test_half_precision_gives_numbers_also_for_homes_without_an_outline():
    m, b = small_model(outline=True), batch(HOME | {"outline": LONG}, HOME)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(m(torch.randn(b["corners"].shape), torch.tensor([10, 990]), b)).all()
