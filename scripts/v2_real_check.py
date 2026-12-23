"""Real floors of one split through the same builder and rules, for comparison. Usage: python scripts/v2_real_check.py test"""

import sys

import numpy as np

from src.v2.build import build_plan
from src.v2.dataset import load_floors
from src.v2.sample import evaluate_layout

floors = load_floors(split=sys.argv[1])
hits = {"accepted": 0, "ok": 0, "sensible": 0, "complete": 0}
for f in floors:
    rooms = [np.array(r["corners"]) for r in f["rooms"]]
    if not evaluate_layout(rooms, f["area_m2"], len(rooms))["accepted"]:
        continue
    plan = build_plan([r["corners"] for r in f["rooms"]], [r["group"] for r in f["rooms"]], f["area_m2"])
    hits["accepted"] += 1
    for k in ("ok", "sensible", "complete"):
        hits[k] += plan[k]
print(f"real {sys.argv[1]} floors ({len(floors)}):", ", ".join(f"{k} {100 * v / len(floors):.1f} %" for k, v in hits.items()))
