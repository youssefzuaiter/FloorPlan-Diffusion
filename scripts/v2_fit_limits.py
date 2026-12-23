"""Recompute FIT_LIMITS of src/v2/sample.py: 5th percentiles of real training floors by room count (about 1 minute).

Usage: PYTHONPATH=. python scripts/v2_fit_limits.py
"""

import numpy as np
from shapely.geometry import Polygon

from src.v2.dataset import load_floors
from src.v2.sample import FIT_LIMITS, fit_metrics

floors = load_floors(split="train")
lo = 2
for hi, shared, fill in FIT_LIMITS:
    ms = [fit_metrics([Polygon(r["corners"]) for r in f["rooms"]]) for f in floors if lo <= len(f["rooms"]) <= hi]
    a = np.array([(m["shared_outline"], m["box_fill"]) for m in ms])
    p = np.percentile(a, 5, axis=0)
    ok = np.mean((a[:, 0] >= shared) & (a[:, 1] >= fill))
    print(f"{lo}-{hi} rooms, n={len(a)}: 5th percentiles {p[0]:.3f} {p[1]:.3f} | limits {shared} {fill} | pass {100 * ok:.0f} %")
    lo = hi + 1
