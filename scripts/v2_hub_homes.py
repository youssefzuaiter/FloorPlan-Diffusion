"""Find the training homes that are built around a hall, and give their untyped rooms a real name.

Writes src/v2/hub_homes.json: {"plan|floor": [room group of every room]}, used by RoomProgramSampler in src/v2/sample.py.
Needs outputs/v2/door_stats/part*.json (scripts/v2_door_stats.py). A few seconds.
Usage: PYTHONPATH=. python scripts/v2_hub_homes.py
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from src.v2.data import GROUPS
from src.v2.dataset import load_floors
from src.v2.routes import HALL_ROOMS

PARTS = sorted(Path("outputs/v2/door_stats").glob("part*.json"))
NEED = {"kitchen", "bath", "living", "entry"}  # and a bedroom, except in small homes, where people sleep in the living room
STUDIO_MAX = 8.0  # m2 per room


def named(rooms: list[dict], doors: Counter) -> list[str]:
    """Untyped rooms get the name that suits their size and number of doors in the real home."""
    return [n if (n := GROUPS[r["group"]]) != "other" else "entry" if doors[i] >= 3 else
            "closet" if r["area_m2"] < 2.5 else "storage" if r["area_m2"] < 7 else "bedroom" for i, r in enumerate(rooms)]


by, out = defaultdict(list), {}
for fl in load_floors(split="train"):
    by[fl["plan"]].append(fl)
for p, part in enumerate(PARTS):  # the same order as scripts/v2_door_stats.py
    floors = [fl for plan in sorted(by)[p::len(PARTS)] for fl in by[plan]]
    for fl, graph in zip(floors, json.loads(part.read_text()), strict=True):
        near = defaultdict(set)
        for i, j in graph["link"]:
            near[i].add(j)
            near[j].add(i)
        name = named(fl["rooms"], Counter({i: len(v) for i, v in near.items()}))
        halls = {i for i, n in enumerate(name) if n == "entry"}
        if len(name) >= HALL_ROOMS and NEED <= set(name) \
                and ("bedroom" in name or fl["area_m2"] / len(name) < STUDIO_MAX) and any(r["type"] == "Bath" for r in fl["rooms"]) \
                and any(len(near[i]) >= 3 for i in halls) and all(near[i] & halls for i, n in enumerate(name) if n == "bedroom"):
            out[f"{fl['plan']}|{fl['floor']}"] = [GROUPS.index(n) for n in name]
Path("src/v2/hub_homes.json").write_text(json.dumps(out, separators=(",", ":")))
print(len(out), "homes:", sorted(Counter(map(len, out.values())).items()))
