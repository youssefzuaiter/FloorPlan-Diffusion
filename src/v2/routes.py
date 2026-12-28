"""Which room opens from which: routes from the front door, the hallway rules, and naming the rooms to suit them.

Works on a graph only (which rooms can have a door between them, which can have the front door), no geometry.
A home of HALL_ROOMS or more rooms is built around a hall: the front door leads into it and the other rooms open from it.
"""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

import numpy as np

from src.v2.data import GROUPS

P_LINK = np.array(json.loads((Path(__file__).parent / "door_stats.json").read_text())["p_link"])
PRIVATE = {"bedroom", "bath", "closet", "storage", "garage"}
SOCIAL = {"living", "kitchen", "dining"}
OPEN_ROUTE = SOCIAL | {"entry", "bedroom"}  # sensible: reached without crossing a private room
OWN_ENTRANCE = {"garage", "storage", "utility"}
ENTRANCE_ORDER = ("entry", "living", "kitchen", "dining", "utility", "other", "bedroom", "storage", "garage", "closet", "bath")
HALL_ROOMS = 5
# Extra cost of a door between two kinds of rooms, so that rooms open from the hall wherever they share a wall with it.
DETOUR = {frozenset(k): v for k, v in {
    ("bedroom", "living"): 5, ("bedroom", "kitchen"): 6, ("bedroom", "dining"): 5, ("bedroom",): 8, ("bedroom", "bath"): 3,
    ("bath", "living"): 5, ("bath", "kitchen"): 5, ("bath", "dining"): 5, ("bath",): 9, ("bath", "utility"): 3, ("bath", "closet"): 9,
    ("bath", "storage"): 9, ("bath", "garage"): 9, ("bedroom", "storage"): 4, ("bedroom", "garage"): 9, ("bedroom", "utility"): 6,
    ("closet",): 6, ("closet", "storage"): 5, ("living", "kitchen"): 1, ("living", "dining"): 1,
    ("entry", "living"): 0.5, ("entry", "kitchen"): 1, ("entry", "dining"): 1}.items()}
NOT_FROM_KITCHEN = {frozenset(("bath", "kitchen")), frozenset(("bedroom", "kitchen"))}  # also in homes without a hall
SECOND = {"living": (6, 35, 2.0), "bath": (1.2, 9, 0.85)}  # besides the main one: an office or library, a toilet
HALL_SHARE = 0.16  # all halls together should take no more than this share of the home
HALL_MOST = 0.25  # and never more than this: a plan in between is only used when there is no other (`wide_hall`)
HALL_ASK = 0.14  # the model is asked for halls up to this share: finished halls come out larger, to reach every room
# Smallest and largest usual inside area (m2) and smallest width (m): about the 5th to 95th percentile of training homes.
USUAL = {"living": (10, 35, 2.6), "bedroom": (7, 20, 2.2), "kitchen": (4.4, 22, 1.6), "dining": (3.9, 16, 1.5), "bath": (2.2, 9, 1.1),
         "entry": (1.3, 20, 0.9), "closet": (0.4, 7, 0.0), "storage": (1.0, 14, 0.9), "utility": (1.8, 13, 1.1), "garage": (12, 60, 2.5),
         "other": (0.0, 99, 0.0)}
# Homes with less than SMALL_HOME m2 per room have smaller rooms: smallest area and width there, about the 5th percentile of the
# 691 such training homes. Between SMALL_HOME and 8 m2 per room the limits move gradually from these to the usual ones.
SMALL_HOME = 6.5
TIGHT = {"living": (8.8, 2.3), "bedroom": (5.8, 2.0), "kitchen": (2.9, 1.4), "dining": (3.4, 1.5), "bath": (1.8, 1.0)}


CAR_ROOM = (11.5, 2.4)  # m2 and metres: the smallest garage that a car fits into (2.4 x 4.8 m)
SERVICE = {"bath", "closet", "storage", "utility"}  # never larger than the usual largest size: no 19 m2 closets


def hall_share(name: list[str], area: list[float]) -> float:
    """Share of the home taken by all halls together; 0 in homes too small to be built around a hall."""
    return sum(a for a, n in zip(area, name) if n == "entry") / sum(area) if len(name) >= HALL_ROOMS else 0.0


def odd_sizes(name: list[str], area: list[float], width: list[float], halls_up_to: float | None = None) -> list[int]:
    """Living rooms, bedrooms, kitchens, dining rooms and bathrooms that are unusually small, garages no car fits into, and halls and service rooms that are too large."""
    main = SOCIAL | {"bedroom", "bath"}
    largest = {k: max((i for i, n in enumerate(name) if n == k), key=lambda i: area[i], default=None) for k in SECOND}
    roomy = min(max((sum(area) / len(name) - SMALL_HOME) / (8 - SMALL_HOME), 0.0), 1.0)

    def least(i, n):
        if n in SECOND and i != largest[n]:
            return SECOND[n]
        return USUAL[n] if roomy == 1 else [t + roomy * (USUAL[n][k] - t) for k, t in ((0, TIGHT[n][0]), (1, 0), (2, TIGHT[n][1]))]

    hall = max((i for i, n in enumerate(name) if n == "entry"), key=lambda i: area[i], default=None)
    wide = hall_share(name, area) > (halls_up_to or HALL_SHARE)
    return [i for i, n in enumerate(name) if n in main and (area[i] < least(i, n)[0] or width[i] < least(i, n)[2])
            or wide and i == hall
            or n in SERVICE and area[i] > USUAL[n][1]
            or n == "garage" and (area[i] < CAR_ROOM[0] or width[i] < CAR_ROOM[1])]


def neighbours(ids, links, name: list[str]) -> dict[int, dict[int, float]]:
    """Cost of every possible door: unusual doors cost more, and in a home with a hall so do doors that bypass it."""
    nb = {i: {} for i in ids}
    central = len(name) >= HALL_ROOMS and "entry" in name
    for i, j in links:
        cost = -math.log(P_LINK[GROUPS.index(name[i]), GROUPS.index(name[j])])
        pair = frozenset((name[i], name[j]))
        nb[i][j] = nb[j][i] = cost + (DETOUR.get(pair, 0) if central or pair in NOT_FROM_KITCHEN else 0)
    return nb


def tree(nb: dict, root: int, name: list[str]) -> tuple[dict, dict, list[int]]:
    """Cheapest routes from the entrance; also the rooms whose route crosses a private room (or enters by one)."""
    best, prev, heap = {root: 0.0}, {}, [(0.0, root)]
    while heap:
        c, u = heapq.heappop(heap)
        if c > best[u]:
            continue
        for v, w in nb[u].items():
            total = c + w + (4.0 if name[u] in PRIVATE and u != root else 2.0 if name[u] in SOCIAL and name[v] not in SOCIAL else 0.0)
            if total < best.get(v, math.inf):
                best[v], prev[v] = total, u
                heapq.heappush(heap, (total, v))
    crossing = []
    for v in prev:
        u, private = prev[v], name[root] in PRIVATE
        while u != root:
            private |= name[u] in PRIVATE
            u = prev[u]
        if private:
            crossing.append(v)
    return best, prev, crossing


def off_hall(name: list[str], root: int, parent: dict[int, int]) -> list[int]:
    """Rooms that do not open from where they should (`parent` = the room you come from).

    With HALL_ROOMS or more rooms: the front door leads into a hall, and all halls are joined. Every bedroom and the
    living room open from a hall. So does every bathroom, except that a further one may open from a bedroom (en suite) once
    one opens from a hall. Kitchen and dining room open from a hall, the living room or each other. In smaller homes, bedrooms
    and a bathroom open from the living room or a hall, not from the kitchen. In every home, no room is behind a
    closet, a storage room, a garage or a bathroom, and only a closet or bathroom is behind a bedroom."""
    came = {v: name[u] for v, u in parent.items()}
    behind = {v for v, u in came.items() if u in {"closet", "storage", "garage"} and name[v] not in {"closet", "storage", "garage", "utility"}
              or u in {"bath", "closet"} or u == "bedroom" and name[v] not in {"closet", "bath"}}
    if len(name) < HALL_ROOMS:
        core = {"entry", "living"}
        bath = {v for v, u in came.items() if name[v] == "bath"}
        return sorted(behind | {v for v, u in came.items() if name[v] == "bedroom" and u not in core}
                      | (bath if not any(came[v] in core for v in bath) else set()))
    main_bath = any(name[v] == "bath" and u == "entry" for v, u in came.items())
    good = {"entry": {"entry"}, "bedroom": {"entry"}, "bath": {"entry", "bedroom"} if main_bath else {"entry"}, "living": {"entry", "living"},
            "kitchen": {"entry"} | SOCIAL, "dining": {"entry"} | SOCIAL}
    out = behind | {v for v, u in came.items() if name[v] in good and u not in good[name[v]]}
    return sorted(out | ({root} if name[root] != "entry" else set()))


def front_door(comp, nb: dict, outside, name: list[str]):
    """The room for the front door and the routes from it: fewest awkward rooms, then fewest off the hall, then the usual order."""
    cand = [i for i in comp if i in outside]
    if len(name) >= HALL_ROOMS and any(name[i] == "entry" for i in cand):
        cand = [i for i in cand if name[i] == "entry"]
    best = None
    for i in cand:
        t = tree(nb, i, name)
        key = (sum(name[v] in OPEN_ROUTE for v in t[2]), len(off_hall(name, i, t[1])), ENTRANCE_ORDER.index(name[i]),
               sum(nb[i].values()) / max(len(nb[i]), 1), i)
        if best is None or key < best[0]:
            best = key, i, t
    return None if best is None else (best[1], *best[2])


def components(ids, links) -> list[set[int]]:
    todo, comps = set(ids), []
    while todo:
        comp = {min(todo)}
        while more := {b for i, j in links for a, b in ((i, j), (j, i)) if a in comp} - comp:
            comp |= more
        comps.append(comp)
        todo -= comp
    return comps


def small_living(name: list[str], area: list[float]) -> bool:
    """Is a bedroom larger than the living room? In real homes that happens in 2 of 100 (validation homes)."""
    size = lambda kind: max((a for n, a in zip(name, area) if n == kind), default=None)
    return size("living") is not None and size("bedroom") is not None and size("bedroom") > size("living")


def name_rooms(name: list[str], links, outside, lit, area: list[float], width: list[float], keep=()) -> list[int]:
    """Swap the names of rooms until the routes make sense. Returns `take`: room i gets the name (role) of room take[i].

    The home keeps exactly the same mix of rooms, and the rooms in `keep` keep their name. `lit` = rooms that can have a window. Only swaps that remove a problem are
    made, the fewest possible, and sizes stay as usual as possible."""
    ids = range(len(name))
    comp = max(components(ids, links), key=len)

    def problems(take: list[int]) -> float:
        n = [name[t] for t in take]
        found = front_door(comp, neighbours(ids, links, n), outside, n)
        if found is None:
            return 99.0
        root, _, prev, crossing = found
        bad = len(off_hall(n, root, prev)) + sum(n[v] in OPEN_ROUTE for v in crossing)
        dark = sum(n[i] in {"living", "bedroom"} and i not in lit for i in comp)
        return bad + dark + 1.5 * len(odd_sizes(n, area, width)) + 0.4 * sum(not USUAL[n[i]][0] <= area[i] <= USUAL[n[i]][1] for i in ids) + 0.05 * sum(name[t] != name[i] for i, t in enumerate(take))

    take, now = list(ids), None
    now = problems(take)
    while now >= 1:
        best = None
        for i in comp:
            for j in comp:
                if i < j and i not in keep and j not in keep and name[take[i]] != name[take[j]]:
                    new = take.copy()
                    new[i], new[j] = take[j], take[i]
                    p = problems(new)
                    if p < now - 0.2 and (best is None or p < best[0]):
                        best = p, new
        if best is None:
            break
        now, take = best
    if small_living([name[t] for t in take], area):  # a larger room becomes the living room, if the routes stay as good
        living = max((i for i in ids if name[take[i]] == "living"), key=lambda i: area[i])
        others = [i for i in comp if area[i] > area[living]] if living in comp and living not in keep else []
        tries = []
        for i in (i for i in others if i not in keep):
            for j in comp:  # the old living room takes the name of the larger one, or of a third room that takes that name
                if j not in keep and j != i:
                    new = take.copy()
                    new[i], new[living] = take[living], take[i]
                    if j != living:
                        new[living], new[j] = take[j], take[i]
                    if not small_living([name[t] for t in new], area) and ((p := problems(new)) < 1 or p <= now):
                        tries.append((p, j != living, new))
        take = min(tries)[2] if tries else take
    return take
