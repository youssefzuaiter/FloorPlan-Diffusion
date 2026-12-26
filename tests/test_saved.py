"""Saved plans: a copy that stays when the app cleans up, and the button that shows them."""

from pathlib import Path

import pytest

import app_v2
from src.v2 import page, saved
from src.v2.build import build_plan
from tests.test_furniture import G, SHAPES


class Fake:
    device, area_range, filler = "cpu", (25, 190), None

    def usual_area(self, rooms):
        return 30, 60

    def plans(self, area, rooms, seed, on_try, outer=None):
        plan = build_plan(SHAPES, G, 51.0)
        return [{"area": area, "rooms": 5, "tries": k + 1, "plan": plan, "groups": plan["groups"]} for k in range(2)]


@pytest.fixture
def plans(tmp_path, monkeypatch):
    monkeypatch.setattr(app_v2, "OUTPUT_DIR", tmp_path / "runs")
    monkeypatch.setattr(app_v2, "SAVED_DIR", tmp_path / "saved")
    return app_v2.make(Fake(), 51, 5, 7)["plans"]


def test_a_saved_plan_is_a_copy_that_says_the_same(plans, tmp_path):
    folder = tmp_path / "saved"
    assert saved.load(folder) == []
    assert "<b>Plan 1" in page.strip(plans)
    saved.save(plans[1], folder)
    saved.save(plans[1], folder)
    for f in (tmp_path / "runs").rglob("*.*"):  # the app deletes old plans
        f.unlink()
    (back,) = saved.load(folder)
    assert all(Path(back["files"][full][kind]).stat().st_size for full in (True, False) for kind in ("image", "glb", "dxf", "pdf"))
    old, new = (page.checks(p) for p in (plans[1], back))
    assert old == new and back["fits"] == {k: list(v) for k, v in plans[1]["fits"].items()}
    assert "Saved" in page.plan_sheet(back, 0, 1) and "Saved" in page.strip([back])
    old, new = plans[1]["make"], saved.parts(back)
    assert new["groups"] == old["groups"] and len(new["items"]) == len(old["items"]) and new["plan"]["outer"].equals(old["plan"]["outer"])


def test_removed_and_unreadable_plans_are_not_shown_but_not_lost(plans, tmp_path):
    folder = tmp_path / "saved"
    for p in plans:
        saved.save(p, folder)
    assert len(saved.load(folder)) == 2
    saved.remove(plans[0], folder)
    assert [p["id"] for p in saved.load(folder)] == [plans[1]["id"]] and (folder / plans[0]["id"] / "plan.png").exists()
    saved.save(plans[0], folder)
    assert len(saved.load(folder)) == 2
    saved.remove(plans[0], folder)
    (folder / plans[1]["id"] / "plan.json").write_text("{")
    assert saved.load(folder) == [] and (folder / plans[1]["id"] / "plan.png").exists()


def test_the_buttons_go_to_the_saved_plans_and_back(plans, monkeypatch):
    calls = {f.fn.__name__: f.fn for f in app_v2.build_demo(Fake()).fns.values() if f.fn}
    turn, look, rest = calls["turn_saved"], calls["look_at_saved"], (app_v2.BY_AREA, 80, None, True)
    assert calls["saved_button"]()["visible"] is False
    before, button, _, _, *shown = turn(plans, 1, None, *rest)
    assert button["value"] == "Saved plans (1)" and any(isinstance(s, str) and s.startswith("Saved.") for s in shown)
    before, button, made, _, sheet, *_ = look(plans, 1, None, *rest)
    assert before == (plans, 1) and button["value"] == "Back to new plans" and [p["id"] for p in made] == [plans[1]["id"]] and "<b>Saved" not in sheet
    after = look(made, 0, before, *rest)
    assert after[0] is None and after[2] is plans and after[-1] == 1
    gone = turn(made, 0, before, *rest)  # the last saved plan is removed while it is shown: back to the new ones
    assert gone[2] is plans and gone[1]["visible"] is False
    hidden = {f.fn.__name__: f.fn for f in app_v2.build_demo(Fake(), local=False).fns.values() if f.fn}
    turn(plans, 0, None, *rest)
    assert hidden["saved_button"]()["visible"] is False  # with a public link, nobody sees what others saved
