"""What is wrong with the plans that two versions of the code show for the same drawings (scripts/v2_choose.py). Both are judged by this version.

Usage: PYTHONPATH=. python scripts/v2_choose_report.py FOLDER/old.pickle FOLDER/new.pickle"""

import pickle
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from src.v2.data import GROUPS
from src.v2.furnish import faults, furnish


def judge(p: dict) -> dict:
    f, kinds = furnish(p["plan"], p["groups"]), [GROUPS[g] for g in p["groups"]]
    missing = [(kinds[i], what) for i, gone in f["missing"].items() for what in gone]
    garage = sum(k == "garage" for k, _ in missing)
    return {"valid": p["plan"]["complete"], "all": faults(f), "before": faults(f) - garage - f["dark_kitchen"] - f["shower_behind"], "behind": f["shower_behind"], "missing": missing, "kinds": kinds, "doors": f["doors_hit"], "bed": f["small_living"],
            "dark": f["dark_kitchen"], "adjusted": p.get("adjusted") or 0, "size": p["plan"]["area_m2"]}


if __name__ == "__main__":
    warnings.filterwarnings("ignore")  # shapely, about shapes of no size
    share = lambda n, of: f"{n} of {of} ({100 * n / max(of, 1):.1f} %)"
    for name, path in zip(("Older code", "This code"), sys.argv[1:3]):
        rows = pickle.loads(Path(path).read_bytes())
        picks = [[judge(p) for p in r["plans"]] for r in rows]
        shown, lead, n = [p for ps in picks for p in ps if p["valid"]], [ps[0] for ps in picks if ps and ps[0]["valid"]], Counter(sum(p["valid"] for p in ps) for ps in picks)
        kinds, gone = Counter(k for p in shown for k in p["kinds"]), Counter(m for p in shown for m in p["missing"])
        print(f"{name}: {len(rows)} requests; valid plans shown: {len(shown)}; requests with 0, 1, 2, 3, 4: {[n[k] for k in range(5)]}; not valid but shown as such: {sum(not p['valid'] for ps in picks for p in ps)}")
        print(f"  nothing wrong: {share(sum(p['all'] == 0 for p in shown), len(shown))} of plans, {share(sum(p['all'] == 0 for p in lead), len(lead))} of first plans")
        print(f"  the same without garages, daylight in kitchens and the way to the shower, as counted on 28 December: {share(sum(p['before'] == 0 for p in shown), len(shown))}, {share(sum(p['before'] == 0 for p in lead), len(lead))}")
        print(f"  doors that hit: {share(sum(p['doors'] > 0 for p in shown), len(shown))}; bedroom larger than the living room: {share(sum(p['bed'] for p in shown), len(shown))}; kitchen without daylight: {sum(p['dark'] for p in shown)}; every shower behind a bedroom: {sum(p['behind'] for p in shown)}; "
              f"plans with a moved wall or door: {sum(p['adjusted'] > 0 for p in shown)}")
        print("  " + "; ".join(f"{kind} without {what}: {k} of {kinds[kind]}" for (kind, what), k in gone.most_common()))
        wait = [r["draw_s"] + r["finish_s"] for r in rows]
        print(f"  drawings: {np.mean([r['drawings'] for r in rows]):.1f} on average; seconds to draw, finish and repair: {np.median(wait):.1f} in the middle, {np.percentile(wait, 90):.1f} for the slowest tenth, {max(wait):.1f} at most")
