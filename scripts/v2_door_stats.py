"""Learn from real TRAINING floors which rooms are joined by a door or an open boundary, and where the entrance is.

Writes src/v2/door_stats.json, used by src/v2/build.py. About 2 minutes on one core; --part i/n runs a share of it.
Usage: PYTHONPATH=. python scripts/v2_door_stats.py [--part 0/3] ; then --merge 3
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from src.data.svg_parser import _classes, _outline, _parse_floor
from src.v2.data import GROUPS, RAW
from src.v2.dataset import load_floors

TMP = Path("outputs/v2/door_stats")
NEAR, MIN_SHARED = 0.25, 0.9  # metres


def floor_graph(fl: dict, doors: list[np.ndarray], offset: np.ndarray) -> dict:
    P = [Polygon(r["corners"]).buffer(0) for r in fl["rooms"]]
    P = [max(p.geoms, key=lambda q: q.area) if p.geom_type == "MultiPolygon" else p for p in P]
    near = [p.buffer(NEAR, join_style="mitre") for p in P]
    tree = STRtree(P)
    adj, link, ext = [], set(), []
    for i in range(len(P)):
        for j in tree.query(near[i]):
            j = int(j)
            if j > i:
                shared = P[j].exterior.intersection(near[i]).length
                if shared >= MIN_SHARED + 2 * NEAR:
                    adj.append((i, j))
                if P[i].buffer(0.02).intersection(P[j].exterior).length >= MIN_SHARED:
                    link.add((i, j))  # rooms that touch: an open boundary, no wall
    for d in doors:
        q = Polygon(d / 100 - offset).buffer(0.05)
        hit = sorted((-(p.buffer(0.12).intersection(q).area), k) for k, p in enumerate(P) if p.distance(q) < 0.12)
        if len(hit) >= 2:
            link.add(tuple(sorted((hit[0][1], hit[1][1]))))
        elif len(hit) == 1:
            ext.append(hit[0][1])
    return {"g": [r["group"] for r in fl["rooms"]], "adj": adj, "link": sorted(link), "ext": sorted(set(ext))}


def run(part: int, of: int) -> None:
    by = defaultdict(list)
    for fl in load_floors(split="train"):
        by[fl["plan"]].append(fl)
    out = []
    for plan in sorted(by)[part::of]:
        soup = BeautifulSoup((RAW / plan / "model.svg").read_bytes(), "lxml-xml")
        groups = [g for g in soup.find_all("g") if _classes(g)[:1] == ["Floorplan"]]
        roots = {_classes(g)[-1]: g for g in groups} or {"Floor-1": soup.svg}
        for fl in by[plan]:
            root = roots[fl["floor"]]
            pts = np.concatenate([r.polygon for r in _parse_floor(fl["floor"], root).rooms])
            doors = [o for g in root.find_all("g") if g.get("id") == "Door" and (o := _outline(g)) is not None]
            out.append(floor_graph(fl, doors, (pts.min(0) + pts.max(0)) / 200))
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / f"part{part}.json").write_text(json.dumps(out))


def merge(of: int) -> None:
    fl = [f for i in range(of) for f in json.loads((TMP / f"part{i}.json").read_text())]
    G = len(GROUPS)
    adj, link, rooms, ext = np.zeros((G, G)), np.zeros((G, G)), Counter(), Counter()
    for f in fl:
        pairs = {tuple(p) for p in f["adj"]} | {tuple(p) for p in f["link"]}
        linked = {tuple(p) for p in f["link"]}
        for i, j in pairs:
            a, b = f["g"][i], f["g"][j]
            for x, y in {(a, b), (b, a)}:
                adj[x, y] += 1
                link[x, y] += (i, j) in linked
        rooms.update(f["g"])
        ext.update(f["g"][i] for i in f["ext"])
    prob = (link + 1) / (adj + 4)  # smoothed: pairs that are rarely neighbours start at 25 %
    json.dump({"groups": GROUPS, "floors": len(fl), "p_link": prob.round(3).tolist(), "n_adjacent": adj.astype(int).tolist(),
               "p_outside_door": [round(ext[g] / max(rooms[g], 1), 3) for g in range(G)]},
              open("src/v2/door_stats.json", "w"))
    (TMP / "all.json").write_text(json.dumps(fl))


ap = argparse.ArgumentParser()
ap.add_argument("--part", default="0/1")
ap.add_argument("--merge", type=int)
a = ap.parse_args()
merge(a.merge) if a.merge else run(*map(int, a.part.split("/")))
