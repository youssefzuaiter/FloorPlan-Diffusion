"""Outlines: from training homes, from uploaded CAD drawings and drawn on the page."""

import json
import shutil
import subprocess
from pathlib import Path

import ezdxf
import numpy as np
import pytest
import torch
from shapely.affinity import translate
from shapely.geometry import Polygon

from src.v2.build import build_plan, frame_of
from src.v2.data import GROUPS, MAX_CORNERS
from src.v2.dataset import encode
from src.v2.export import save_dxf
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.outline import OutlineError, drawn_outline, outline_of, read_outline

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


# ------------------------------------------------------------------------------------------------ drawn on the page
def test_a_drawn_building_is_centred_and_a_wrong_one_is_refused():
    shape = drawn_outline([[-6, -4], [7.3, -4], [7.3, 1.45], [3, 1.45], [3, 4], [-6, 4]])
    x0, y0, x1, y1 = shape.bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((13.3, 8.0)) and (x0 + x1, y0 + y1) == pytest.approx((0, 0), abs=0.002)
    assert shape.area == pytest.approx(13.3 * 8 - 4.3 * 2.55, abs=0.01)
    for corners, why in (([[0, 0], [8, 0], [8, 8]], "at least 4"), ("nonsense", "at least 4"), ([[0, 0], [8, 0], [8, float("nan")], [0, 8]], "at least 4"),
                         ([[0, 0], [9, 0], [9, 9], [4, 9], [4, -3], [0, -3]], "crosses itself"), ([[0, 0], [9, 0], [12, 9], [0, 9]], "slanted"),
                         ([[0, 0], [2, 0], [2, 2], [0, 2]], "between 15 and 400"), ([[0, 0], [30, 0], [30, 5], [0, 5]], "longest side")):
        with pytest.raises(OutlineError, match=why):
            drawn_outline(corners)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_board_only_makes_buildings_with_straight_walls_that_do_not_cross():
    """The rules of src/v2/board.js, without a browser."""
    code = (Path(__file__).parent.parent / "src/v2/board.js").read_text()
    check = """
    const element = {querySelector: () => null, addEventListener: () => {}};
    globalThis.MutationObserver = class { observe() {} };
    const run = new Function('element', 'trigger', CODE + `; return {set: p => { pts = p; }, added, finished, moved, resized, crosses};`)(element, () => {});
    const draw = clicks => { run.set([]); let p = []; for (const c of clicks) { p = run.added(c) ?? p; run.set(p); } return p; };
    const out = {};
    out.snapped = draw([[-6.1, -4.2], [6.2, -3.1], [5.8, 1.1], [2.1, 0.6], [2.2, 3.9]]);
    out.closed = run.finished();                                  // the last corner is added
    out.longer = draw([[0, 0], [5, 0], [8, 0.2]]);                 // on along the same wall: no corner between
    out.crossing = draw([[0, 0], [8, 0], [8, 6], [4, 6], [4, -3]]); // the last click would cross the first wall
    const L = [[-6, -4], [6, -4], [6, 1], [2, 1], [2, 4], [-6, 4]];
    run.set(L);
    out.moved = run.moved(5, -7.3); out.through = run.moved(5, 2.5); out.typed = run.resized(1, 5.45); out.long = run.resized(1, 30);
    out.unchanged = JSON.stringify(L) === '[[-6,-4],[6,-4],[6,1],[2,1],[2,4],[-6,4]]';
    console.log(JSON.stringify(out));
    """.replace("CODE", json.dumps(code))
    out = json.loads(subprocess.run(["node", "-e", check], capture_output=True, text=True, check=True).stdout)
    assert out["snapped"] == [[-6, -4], [6, -4], [6, 1], [2, 1], [2, 4]] and out["closed"] == [[-6, -4], [6, -4], [6, 1], [2, 1], [2, 4], [-6, 4]]
    assert out["longer"] == [[0, 0], [8, 0]] and out["crossing"] == [[0, 0], [8, 0], [8, 6], [4, 6]]
    assert out["moved"][0] == [-7.3, -4] and out["moved"][5] == [-7.3, 4] and out["typed"][2:4] == [[6, 1.45], [2, 1.45]]
    assert out["through"] is None and out["long"] is None and out["unchanged"]


def test_a_building_with_no_way_through_is_refused_with_a_reason():
    corners = lambda neck: [(0, 0), (6, 0), (6, 4), (8, 4), (8, 0), (14, 0), (14, 8), (8, 8), (8, 4 + neck), (6, 4 + neck), (6, 8), (0, 8)]
    with pytest.raises(OutlineError, match="too narrow"):  # two walls of 25 cm leave no room in between
        drawn_outline(corners(0.45))
    assert frame_of(Polygon(corners(0.45))) is None and frame_of(Polygon(corners(0.9))) is not None
    assert drawn_outline(corners(0.9)).area == pytest.approx(97.8)
