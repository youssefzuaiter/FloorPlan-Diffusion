"""Add walls, doors and entrances to saved v2 layouts (or to real validation floors) and score the finished plans.

Usage: PYTHONPATH=. python scripts/v2_finish_eval.py <eval folder | real> [--limit 40] [--part 0/3] [--gallery out.png]
Writes finished.json (or finished_part0.json) next to layouts.jsonl; real floors go to outputs/v2/finished_real/.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from src.utils.validator import DesignValidator
from src.v2.build import build_plan
from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.sample import evaluate_layout

HEX = ["#c9c9c9", "#f4c26b", "#7fb3e6", "#f08a6c", "#f7de8b", "#6fd0c5", "#d9c7ee", "#b59ddb", "#b8a38a", "#93a86b", "#8d99a6"]
COLOR = {g: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for g, h in zip(GROUPS, HEX)}


def to_mask(plan: dict, cm: float = 10.0) -> np.ndarray:
    """v1's 3-channel mask (walls, rooms, openings), sampled at pixel centres."""
    x0, y0, x1, y1 = plan["outer"].bounds
    m = cm / 100
    w, h = int((x1 - x0) / m) + 5, int((y1 - y0) / m) + 5
    xs, ys = np.meshgrid(x0 + (np.arange(w) - 1.5) * m, y0 + (np.arange(h) - 1.5) * m)
    fill = lambda g: shapely.contains_xy(g, xs, ys)
    rooms = [r for r in plan["rooms"] if r is not None]
    room = fill(unary_union(rooms))
    boxes = [d["box"] for d in plan["doors"] + plan["entrances"]]
    openings = fill(unary_union(boxes)) & ~room if boxes else np.zeros_like(room)
    return np.stack([fill(plan["outer"]) & ~room, room, openings]).astype(np.uint8)


def score(plan: dict) -> dict:
    """Independent checks: is the free space (rooms + doors) one piece per entrance, and v1's validator."""
    if "outer" not in plan:
        return {"one_space": False, "v1_valid": False, "v1_valid_doors": False, "v1_rooms": 0}
    free = unary_union([r for r in plan["rooms"] if r is not None] + [d["box"].buffer(0.002, join_style="mitre")
                                                                     for d in plan["doors"] + plan["entrances"]])
    pieces = len(free.geoms) if isinstance(free, MultiPolygon) else 1
    mask = to_mask(plan)
    strict = DesignValidator(mask, require_door_access=True)
    return {"one_space": pieces == len(plan["entrances"]), "v1_rooms": len(strict.rooms),
            "v1_valid": DesignValidator(mask).validate_all() == "VALID", "v1_valid_doors": strict.validate_all() == "VALID"}


def draw(img, cx, cy, size, plan, groups, title, color):
    if "outer" in plan:
        x0, y0, x1, y1 = plan["outer"].bounds
        s = size / max(x1 - x0, y1 - y0)
        px = lambda c: np.round(((np.array(c) - [(x0 + x1) / 2, (y0 + y1) / 2]) * s + [cx, cy]) * 16).astype(np.int32)
        for g in getattr(plan["outer"], "geoms", [plan["outer"]]):
            cv2.fillPoly(img, [px(g.exterior.coords)], (45, 45, 45), cv2.LINE_AA, 4)
        for r, g in zip(plan["rooms"], groups):
            if r is not None:
                cv2.fillPoly(img, [px(r.exterior.coords)], COLOR[GROUPS[g]], cv2.LINE_AA, 4)
        for d in plan["doors"]:
            cv2.fillPoly(img, [px(d["box"].exterior.coords)], (255, 255, 255), cv2.LINE_AA, 4)
        for d in plan["windows"]:
            cv2.fillPoly(img, [px(d["box"].exterior.coords)], (250, 215, 150), cv2.LINE_AA, 4)
        for d in plan["entrances"]:
            cv2.fillPoly(img, [px(d["box"].exterior.coords)], (60, 60, 230), cv2.LINE_AA, 4)
    cv2.putText(img, title, (cx - size // 2 - 10, cy - size // 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def gallery(items, path):
    cols, S = 4, 420
    rows = -(-len(items) // cols)
    img = np.full((rows * S + 40, cols * S, 3), 255, np.uint8)
    for k, (plan, groups, title, ok) in enumerate(items):
        y, x = divmod(k, cols)
        draw(img, x * S + S // 2, y * S + S // 2 + 12, S - 70, plan, groups, title, (55, 127, 26) if ok else (24, 35, 180))
    for k, g in enumerate(GROUPS):
        cv2.rectangle(img, (10 + k * 150, rows * S + 12), (26 + k * 150, rows * S + 28), COLOR[g], -1)
        cv2.putText(img, g, (31 + k * 150, rows * S + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--gallery", type=Path)
    a = ap.parse_args()
    if a.source == "real":
        out, rows = Path("outputs/v2/finished_real"), []
        for f in load_floors(split="val"):
            m = evaluate_layout([np.array(r["corners"]) for r in f["rooms"]], f["area_m2"], len(f["rooms"]))
            rows.append(m | {"target_area": f["area_m2"], "n_target": len(f["rooms"]), "groups": [GROUPS[r["group"]] for r in f["rooms"]]})
    else:
        out = Path(a.source)
        rows = [json.loads(line) for line in (out / "layouts.jsonl").open()]
    out.mkdir(parents=True, exist_ok=True)
    i, n = map(int, a.part.split("/"))
    idx = list(range(len(rows)))[i::n][:a.limit]
    res, items = [], []
    rng = np.random.default_rng(0)
    show = set(rng.choice(idx, min(12, len(idx)), replace=False).tolist()) if a.gallery else set()
    for k in idx:
        r = rows[k]
        groups = [GROUPS.index(g) for g in r["groups"]]
        plan = build_plan(r["polygons_m"], groups, r["target_area"])
        s = score(plan)
        targets = [Polygon(p).area if len(p) > 2 else 0 for p in r["polygons_m"]]
        shift = sum(abs((q.area if q is not None else 0) - t) for q, t in zip(plan.get("rooms", []), targets)) / r["target_area"]
        res.append({"k": k, "n": r["n_target"], "accepted": r["accepted"], "ok": plan["ok"], "why": plan["why"],
                    "finished": bool(r["accepted"] and plan["ok"]), "sensible": bool(r["accepted"] and plan["sensible"]), "complete": bool(r["accepted"] and plan["complete"]),
                    "dark": [GROUPS[groups[v]] for v in plan.get("dark", [])], "tight": [GROUPS[groups[v]] for v in plan.get("tight", [])], "windows": len(plan.get("windows", [])), "room_area_shift": shift,
                    "through_private": [GROUPS[groups[v]] for v in plan.get("through_private", [])],
                    "narrow": [GROUPS[groups[v]] for v in plan.get("narrow", [])], **s})
        if k in show:
            f = res[-1]
            title = f"{r['target_area']:.0f} m2, {r['n_target']} rooms: " + ("FINISHED" if f["finished"] else "rejected: " + (plan["why"] or "shape rule"))
            items.append((plan, groups, title, f["finished"]))
    (out / ("finished.json" if n == 1 and not a.limit else f"finished_part{i}.json")).write_text(json.dumps(res))
    if a.gallery:
        gallery(items, a.gallery)
    report(res)


def report(res):
    p = lambda k, R=res: f"{100 * np.mean([x[k] for x in R]):.1f} %"
    acc = [x for x in res if x["accepted"]]
    print(f"plans {len(res)}: accepted {p('accepted')}, FINISHED {p('finished')}, AND SENSIBLE {p('sensible')}, AND COMPLETE {p('complete')}")
    print(f"  of accepted ({len(acc)}): built ok {p('ok', acc)}, one connected space {p('one_space', acc)}, "
          f"v1 VALID {p('v1_valid', acc)}, v1 VALID with doors {p('v1_valid_doors', acc)}, "
          f"median room-area change {100 * np.median([x['room_area_shift'] for x in acc]):.1f} %")
    print("  why accepted plans fail:", dict(Counter(x["why"] for x in acc if x["why"])))
    print("  disagreement ok vs one_space:", sum(x["ok"] != x["one_space"] for x in acc))


if __name__ == "__main__":
    main()
