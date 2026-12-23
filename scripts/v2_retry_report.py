"""Summarize scripts/v2_retry_eval.py output, with an independent check of every delivered plan.

Usage: PYTHONPATH=. python scripts/v2_retry_report.py DIR
"""

import json
import sys
from pathlib import Path

import numpy as np

from scripts.v2_finish_eval import score
from src.v2.build import build_plan
from src.v2.data import GROUPS

rows = sorted((json.loads(line) for f in sorted(Path(sys.argv[1]).glob("requests_part*.jsonl")) for line in f.open()), key=lambda r: r["k"])
n = np.array([r["n_target"] for r in rows])
t = np.array([r["tries"] or 99 for r in rows])


def share(mask, k, z=1.96):
    m = int(mask.sum())
    p = (t[mask] <= k).mean()
    d = 1 + z * z / m
    c, h = (p + z * z / 2 / m) / d, z * np.sqrt(p * (1 - p) / m + z * z / 4 / m / m) / d
    return f"{100 * p:.1f} % [{100 * (c - h):.1f}, {100 * (c + h):.1f}] ({int((t[mask] <= k).sum())} of {m})"


print("complete plan within k tries, all requests:")
for k in range(1, 9):
    print(f"  {k}: {share(n > 0, k)}")
print("up to 18 rooms: first try", share(n <= 18, 1), "| within 8", share(n <= 18, 8))
for a, b in ((1, 3), (4, 5), (6, 8), (9, 11), (12, 14), (15, 18), (19, 99)):
    m = (n >= a) & (n <= b)
    if m.any():
        print(f"  {a}-{b} rooms: first try {share(m, 1)} | within 8 {share(m, 8)}")
print(f"tries on average {np.minimum(t, 8).mean():.2f}; failed (rooms, m2): {[(r['n_target'], round(r['target_area'])) for r in rows if not r['tries']]}")
good, valid, err = [], [], []
for r in rows:
    if r["tries"]:
        plan = build_plan(r["polygons_m"], [GROUPS.index(g) for g in r["groups"]], r["target_area"])
        s = score(plan)
        good.append(plan["complete"] and s["one_space"] and s["v1_rooms"] == r["n_target"])
        valid.append(s["v1_valid_doors"])
        err.append(abs(plan["area_m2"] / r["target_area"] - 1))
print(f"delivered {len(good)}: independent check passed {100 * np.mean(good):.1f} %, v1 VALID with doors {100 * np.mean(valid):.1f} %, largest area error {100 * max(err):.2f} %")
