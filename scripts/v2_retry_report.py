"""Summarize scripts/v2_retry_eval.py output, with an independent check of every delivered plan.

Usage: PYTHONPATH=. python scripts/v2_retry_report.py DIR [TRIES]      (TRIES: how many were allowed, default 16)
"""

import json
import sys
from pathlib import Path

import numpy as np

from scripts.v2_finish_eval import score
from src.v2.build import build_plan
from src.v2.data import GROUPS

LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 16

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
for k in sorted({*range(1, 9), 12, LIMIT}):
    if k <= LIMIT:
        print(f"  {k}: all {share(n > 0, k)} | up to 18 rooms {share(n <= 18, k)}")
for a, b in ((1, 3), (4, 5), (6, 8), (9, 11), (12, 14), (15, 18), (19, 99)):
    m = (n >= a) & (n <= b)
    if m.any():
        print(f"  {a}-{b} rooms: first try {share(m, 1)} | within 8 {share(m, 8)} | within {LIMIT} {share(m, LIMIT)}")
print(f"tries on average {np.minimum(t, LIMIT).mean():.2f}; failed (rooms, m2): {[(r['n_target'], round(r['target_area'])) for r in rows if not r['tries']]}")


def walks(plan, names):
    """The two layouts the owner complained about, counted from the drawn doors only (not with the rules in src/v2/routes.py)."""
    near = {i: set() for i in range(len(names))}
    for d in plan["doors"]:
        a, b = d["rooms"]
        near[a].add(b)
        near[b].add(a)
    wrong = {"bedroom through a living room, kitchen or dining room": 0, "bathroom only through a closet, storage or utility room": 0}
    halls = {i for i, x in enumerate(names) if x == "entry"}
    for i, x in enumerate(names):
        if len(names) >= 5 and x == "bedroom" and not near[i] & halls:
            wrong["bedroom through a living room, kitchen or dining room"] = 1
        if x == "bath" and near[i] and all(names[j] in ("closet", "storage", "utility", "garage") for j in near[i]):
            wrong["bathroom only through a closet, storage or utility room"] = 1
    return wrong


good, valid, err, bad = [], [], [], []
for r in rows:
    if r["tries"]:
        plan = build_plan(r["polygons_m"], [GROUPS.index(g) for g in r["asked"]], r["target_area"])
        s = score(plan)
        bad.append(walks(plan, [GROUPS[g] for g in plan["groups"]]))
        good.append(plan["complete"] and s["one_space"] and s["v1_rooms"] == r["n_target"])
        valid.append(s["v1_valid_doors"])
        err.append(abs(plan["area_m2"] / r["target_area"] - 1))
print(f"delivered {len(good)}: independent check passed {100 * np.mean(good):.1f} %, v1 VALID with doors {100 * np.mean(valid):.1f} %, largest area error {100 * max(err):.2f} %")
print("delivered homes with a", {k: f"{sum(b[k] for b in bad)} of {len(bad)}" for k in bad[0]})
print("delivered homes with a room called only \"Room\":", sum("other" in r["groups"] for r in rows if r["tries"]))
