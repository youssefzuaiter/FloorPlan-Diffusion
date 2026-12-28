"""What is wrong with the plans that scripts/v2_flaws.py finished with older and with this code, and which four of them to show.

Usage: PYTHONPATH=. python scripts/v2_flaws_report.py FOLDER/old FOLDER/new"""

import pickle
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from src.v2.data import GROUPS
from src.v2.doors import Doors
from src.v2.furnish import faults, furnish
from src.v2.request import MAX_TRIES

WANT, AHEAD = 4, 8


def look(r: dict, before: bool) -> dict:
    """before: every door opens its own best way, whatever the others do, as until 28 December 2026."""
    plan, kinds = r["plan"], [GROUPS[g] for g in r["groups"]]
    f = furnish(plan | ({"hung": tuple(Doors(plan).bad.argmin(1).tolist())} if before else {}), r["groups"])
    size = [room.area for room in plan["rooms"]]
    living, lit = max((s for s, k in zip(size, kinds) if k == "living"), default=0), {w["room"] for w in plan["windows"]}
    old = Counter(re.sub(r" \d+$", "", n) for n in plan.get("names") or [])
    return {"toilets": Counter(re.sub(r" \d+$", "", n) for n in f["names"])["Toilet"] - old["Toilet"], "tries": r["tries"], "wide": bool(plan["wide_hall"]), "kinds": kinds, "missing": [(kinds[i], what) for i, gone in f["missing"].items() for what in gone], "faults": faults(f),
            "doors": f["doors_hit"], "bed": any(k == "bedroom" and s > living for s, k in zip(size, kinds)), "dark": any(k == "kitchen" and i not in lit for i, k in enumerate(kinds))}


def choose(plans: list[dict], best: bool, more: int = 0) -> tuple[list[dict], int]:
    """(the plans shown, how many were drawn). best: of all found, those with the fewest faults. more: groups of 8 drawn on top while fewer than four have none."""
    drawn = extra = 0
    while drawn < MAX_TRIES:
        drawn += AHEAD
        found = [p for p in plans if not p["wide"] and p["tries"] <= drawn]
        if len(found) >= WANT:
            if sum(p["faults"] == 0 for p in found) >= WANT or extra >= more:
                break
            extra += 1
    found = [p for p in plans if not p["wide"] and p["tries"] <= drawn] or [p for p in plans if p["wide"]]
    return (sorted(found, key=lambda p: p["faults"]) if best else found)[:WANT], drawn


def tell(name: str, picks: list, detail: bool = False) -> None:
    shown, lead = [p for s, _ in picks for p in s], [s[0] for s, _ in picks if s]
    print(f"{name}\n  nothing wrong: {sum(p['faults'] == 0 for p in shown)} of {len(shown)} plans shown, {sum(p['faults'] == 0 for p in lead)} of {len(lead)} first plans; "
          f"no piece missing: {sum(not p['missing'] for p in shown)}; doors that hit: {sum(p['doors'] > 0 for p in shown)} plans; {np.mean([d for _, d in picks]):.1f} drawings on average")
    if detail:
        kinds, gone = Counter(k for p in shown for k in p["kinds"]), Counter(m for p in shown for m in p["missing"])
        print("   ", "; ".join(f"{kind} without {what}: {n} of {kinds[kind]}" for (kind, what), n in gone.most_common()))
        print(f"    a kitchen without a window: {sum(p['dark'] for p in shown)} plans; a bedroom larger than the living room: {sum(p['bed'] for p in shown)}; a wide hall: {sum(p['wide'] for p in shown)}; "
              f"second bathrooms now called toilets, in both counts: {sum(p['toilets'] for p in shown)}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # shapely, about shapes of no size
    old, new = ([pickle.loads(f.read_bytes()) for f in sorted(Path(folder).glob("*.pickle"))] for folder in sys.argv[1:3])
    for name, rows in (("Older code", old), ("This code", new)):
        print(f"{name}: {len(rows)} requests, {sum(len(r['plans']) for r in rows)} valid plans of {MAX_TRIES * len(rows)} drawings; requests with none: {sum(not r['plans'] for r in rows)}, "
              f"1 to 3: {sum(0 < len(r['plans']) < 4 for r in rows)}, 4 or more: {sum(len(r['plans']) >= 4 for r in rows)}")
    old, new = ([[look(p, before) for p in r["plans"]] for r in rows] for rows, before in ((old, True), (new, False)))
    tell("Older code: the first four, every door on its own", [choose(p, False) for p in old], True)
    tell("This code, the first four", [choose(p, False) for p in new], True)
    for more in (0, 1, 2):
        tell(f"This code, the best four{f', up to {8 * more} more drawings' if more else ' of all found'}", [choose(p, True, more) for p in new], True)
