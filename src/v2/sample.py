"""v2 sampling, room-program sampler, repair and polygon-level metrics.

Pipeline for a request (area A, room count N):
  1. room program (C7): the training floor with the same N and the closest log area gives the room-type groups
     and area fractions; room target areas = fractions x A;
  2. the denoiser generates the corners (DDIM, classifier-free guidance on the area conditions);
  3. raw polygons are measured as generated; repair = snap edges to the axes, fix invalid polygons, clip overlaps;
  4. area adjustment (C6): uniform scaling of the room geometry so the room areas sum to A;
  5. polygon-level metrics, raw and repaired (C8, C10).

Usage (checkpoint evaluation on validation floors, conditions taken from each real floor):
  python -m src.v2.sample --ckpt runs/v2_pilot/step_020000.pt --floors 200 --out outputs/v2/eval_pilot
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from src.v2.data import GROUPS, MAX_CORNERS, MAX_ROOMS, MIN_ROOM_M2
from src.v2.dataset import COORD_SCALE, encode, load_floors
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.routes import HALL_ASK, HALL_ROOMS, SMALL_HOME, odd_sizes


# ----------------------------------------------------------------------------------------- room program
# Names for homes too small for a hall, largest room first. One room is a studio.
SMALL_HOMES = {1: ("living",), 2: ("living", "bath"), 3: ("living", "kitchen", "bath"), 4: ("living", "bedroom", "kitchen", "bath")}
STUDIO_4 = ("living", "kitchen", "bath", "closet")  # four rooms, but too small for a separate bedroom


class RoomProgramSampler:
    """P(types, area fractions, corner counts | A, N) from real training floors (nearest log area, same N).

    `hall=True`: homes of HALL_ROOMS or more rooms only borrow from training homes built around a hall, in which every room
    has a name (src/v2/hub_homes.json); smaller homes get the names of SMALL_HOMES by size. Lists in which a room would be
    too small, or a hall too large, are passed over. Homes with four or more rooms get a bedroom, unless they have less than
    SMALL_HOME m2 per room. `hall=False` borrows from every floor and keeps untyped rooms.
    """

    def __init__(self, train_floors: list[dict], seed: int = 0, hall: bool = True):
        self.by_n: dict[int, list[dict]] = {}
        self.hall = hall
        hubs = json.loads((Path(__file__).parent / "hub_homes.json").read_text()) if hall else {}
        for fl in train_floors:
            n = len(fl["rooms"])
            if hall and n >= HALL_ROOMS:
                if (groups := hubs.get(f"{fl['plan']}|{fl['floor']}")) is None:
                    continue
                fl = fl | {"rooms": [r | {"group": g} for r, g in zip(fl["rooms"], groups, strict=True)]}
            elif hall:
                big = sorted(fl["rooms"], key=lambda r: -r["area_m2"])
                called = lambda names: fl | {"rooms": [r | {"group": GROUPS.index(g), "type": "Undefined"} for r, g in zip(big, names, strict=True)]}
                if n == 4:
                    self.by_n.setdefault(n, []).append(called(STUDIO_4))
                fl = called(SMALL_HOMES[n])
            self.by_n.setdefault(n, []).append(fl)
        self.rng = np.random.default_rng(seed)

    def sample(self, area: float, n: int, k: int = 5) -> dict:
        # a few large room counts (such as 23) have no training floor: take the next larger one, drop its smallest rooms
        size = min((m for m in self.by_n if m >= n), default=None)
        if size is None or n < 1:
            raise ValueError(f"cannot plan {n} rooms: training floors have 1 to {max(self.by_n)}")
        pool = self.by_n[size]
        if self.hall and n >= 4 and area / n >= SMALL_HOME:
            pool = [f for f in pool if any(GROUPS[r["group"]] == "bedroom" for r in f["rooms"])]
        near = np.argsort(np.abs(np.log([f["area_m2"] for f in pool]) - math.log(area)))
        lists = []
        for i in near:
            rooms = sorted(pool[i]["rooms"], key=lambda r: -r["area_m2"])[:n] if size > n else pool[i]["rooms"]
            scale = area / sum(r["area_m2"] for r in rooms)
            sizes = [r["area_m2"] * scale for r in rooms]
            if not self.hall or not odd_sizes([GROUPS[r["group"]] for r in rooms], sizes, [math.inf] * n, HALL_ASK):
                lists.append((pool[i], rooms, sizes))
            if len(lists) == k:
                break
        if not lists:  # no list fits this request well: use the nearest one, and let the checks decide
            rooms = pool[near[0]]["rooms"][:n]
            lists = [(pool[near[0]], rooms, [r["area_m2"] * area / sum(q["area_m2"] for q in rooms) for r in rooms])]
        donor, rooms, sizes = lists[int(self.rng.integers(len(lists)))]
        return {"area_m2": area, "donor": donor["plan"] + "/" + donor["floor"],
                "rooms": [{"group": r["group"], "type": r["type"], "area_m2": a, "corners": [[0.0, 0.0]] * len(r["corners"])} for r, a in zip(rooms, sizes)]}


class ChosenRoomsSampler:
    """A room list with exactly the rooms someone asked for, plus one or two halls.

    Starts from the training home (built around a hall) whose rooms and area are closest to the wish. Surplus rooms are
    dropped, smallest first; a missing room is borrowed from another training home of about the same area. Every home has one
    living room and one kitchen. `wish` = {"bedroom": 2, "bath": 1, ...}, the kinds and limits are in CHOICES."""

    CHOICES = {"bedroom": (0, 5), "bath": (1, 3), "closet": (0, 3), "storage": (0, 2), "dining": (0, 1), "utility": (0, 1), "garage": (0, 1)}
    ALWAYS = {"living": 1, "kitchen": 1}

    def __init__(self, lists: RoomProgramSampler, seed: int = 0):
        self.homes = [f for n, floors in lists.by_n.items() if n >= HALL_ROOMS for f in floors]
        self.kinds = [*self.ALWAYS, *self.CHOICES]
        self.area = np.array([sum(r["area_m2"] for r in f["rooms"]) for f in self.homes])
        self.have = np.array([[sum(GROUPS[r["group"]] == k for r in f["rooms"]) for k in self.kinds] for f in self.homes])
        self.halls = np.array([min(sum(GROUPS[r["group"]] == "entry" for r in f["rooms"]), 2) for f in self.homes])
        self.rng = np.random.default_rng(seed)

    def full_wish(self, wish: dict[str, int]) -> dict[str, int]:
        for k, v in wish.items():
            low, high = self.CHOICES.get(k, (0, -1))
            if not low <= v <= high:
                raise ValueError(f"{k}: {v} is not possible" + (f", choose {low} to {high}" if high >= 0 else ""))
        out = self.ALWAYS | {k: wish.get(k, low) for k, (low, _) in self.CHOICES.items()}
        if sum(out.values()) + 1 < HALL_ROOMS:
            raise ValueError(f"choose at least {HALL_ROOMS - 1 - sum(self.ALWAYS.values())} rooms besides the living room and kitchen")
        return out

    def usual_area(self, wish: dict[str, int]) -> tuple[int, int]:
        """The area most homes with about these rooms have: 10th to 90th percentile of the 40 most similar ones."""
        want = self.full_wish(wish)
        near = np.argsort(np.abs(self.have - np.array([want[x] for x in self.kinds])).sum(1), kind="stable")[:40]
        return tuple(np.percentile(self.area[near], [10, 90]).round().astype(int))

    def _borrow(self, kind: str, area: float) -> dict:
        """A room of this kind from one of the 40 homes closest in area that have one, at the size it would have here."""
        has = np.flatnonzero(self.have[:, self.kinds.index(kind)] > 0)
        i = int(self.rng.choice(has[np.argsort(np.abs(np.log(self.area[has] / area)))[:40]]))
        rooms = [r for r in self.homes[i]["rooms"] if GROUPS[r["group"]] == kind]
        r = rooms[int(self.rng.integers(len(rooms)))]
        return r | {"area_m2": r["area_m2"] * area / self.area[i]}

    def sample(self, area: float, wish: dict[str, int], k: int = 5, look: int = 60) -> dict:
        want = self.full_wish(wish)
        far = np.abs(self.have - np.array([want[x] for x in self.kinds])).sum(1) + 2.0 * np.abs(np.log(self.area / area)) + (self.halls - 1)  # one hall rather than two
        lists, spare = [], None
        for i in np.argsort(far, kind="stable")[:look]:
            home, rooms = self.homes[i], []
            for kind, n in {**want, "entry": 2}.items():
                mine = sorted((r for r in home["rooms"] if GROUPS[r["group"]] == kind), key=lambda r: -r["area_m2"])[:n]
                rooms += [r | {"area_m2": r["area_m2"] * area / self.area[i]} for r in mine]
                rooms += [self._borrow(kind, area) for _ in range(n - len(mine))] if kind != "entry" else []
            scale = area / sum(r["area_m2"] for r in rooms)
            made = {"area_m2": area, "donor": home["plan"] + "/" + home["floor"],
                    "rooms": [{"group": r["group"], "type": r["type"], "area_m2": r["area_m2"] * scale, "corners": [[0.0, 0.0]] * len(r["corners"])} for r in rooms]}
            spare = spare or made
            if not odd_sizes([GROUPS[r["group"]] for r in made["rooms"]], [r["area_m2"] for r in made["rooms"]], [math.inf] * len(rooms), HALL_ASK):
                lists.append(made)
            if len(lists) == k:
                break
        return lists[int(self.rng.integers(len(lists)))] if lists else spare  # none fits well: let the checks decide


# ----------------------------------------------------------------------------------------- sampling
def load_model(ckpt: Path, device: str) -> CornerDenoiser:
    st = torch.load(ckpt, map_location=device, weights_only=False)
    model = CornerDenoiser(ModelConfig(**st["config"])).to(device).eval()
    model.load_state_dict(st["ema"])
    return model


# The predicted clean corners are limited to the canvas at every step. Without it the first step (t = 999) multiplies
# any error by about 20,000 and rooms end up kilometres away. The largest real coordinate is 0.979 (all 5,233 floors).
X0_RANGE = 1.0


@torch.no_grad()
def generate(model, programs: list[dict], steps: int = 100, guidance: float = 1.0, seed: int = 0,
             device: str = "cpu", eta: float = 1.0, again: int = 3) -> list[list[np.ndarray]]:
    """One layout per program: a list of (n_i, 2) corner arrays in metres.

    eta = 1 adds fresh noise at every step (as in DDPM); eta = 0 is plain DDIM. With the complete room programs, eta = 1
    raised first-try acceptance from 67.5 % to 82.9 % on validation (two seeds, docs/v2_long80k_results.md).

    Rooms with "keep" in their program stay at their "corners", and the others are drawn around them: after every step the
    kept rooms are put back, with the noise that belongs to that step. Every step is then done `again` times, with noise
    added back in between, so that the other rooms get used to them (RePaint, Lugmayr et al., 2022).
    """
    batch = [encode(p) for p in programs]
    b = {k: torch.stack([x[k] for x in batch]).to(device) for k in batch[0]}
    valid = b["valid"]
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon",
                          clip_sample=True, clip_sample_range=X0_RANGE, timestep_spacing="trailing")
    sched.set_timesteps(steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = lambda: torch.randn(b["corners"].shape, generator=g).to(device)
    x = noise() * valid[..., None]
    B = x.shape[0]
    kept = torch.tensor([[s < len(p["rooms"]) and "keep" in p["rooms"][s] for s in range(MAX_ROOMS) for _ in range(MAX_CORNERS)] for p in programs], device=device)
    kept = (kept & valid)[..., None] if kept.any() else None
    clean = [float(sched.alphas_cumprod[int(t)]) for t in sched.timesteps] + [1.0]  # share of the drawing (not noise) before every step
    put_back = lambda x, a: torch.where(kept, a ** 0.5 * b["corners"] + (1 - a) ** 0.5 * noise(), x)
    if kept is not None:
        x = put_back(x, clean[0])
    for k, t in enumerate(sched.timesteps):
        tt = torch.full((B,), int(t), device=device, dtype=torch.long)
        for left in reversed(range(again if kept is not None and k + 1 < len(sched.timesteps) else 1)):
            eps = model(x, tt, b, torch.zeros(B, dtype=torch.bool, device=device))
            if guidance != 1.0:
                eps_u = model(x, tt, b, torch.ones(B, dtype=torch.bool, device=device))
                eps = eps_u + guidance * (eps - eps_u)
            x = sched.step(eps, t, x, eta=eta, generator=g if eta else None).prev_sample * valid[..., None]
            if kept is not None:
                x = put_back(x, clean[k + 1])
            if left:
                q = clean[k] / clean[k + 1]
                x = (q ** 0.5 * x + (1 - q) ** 0.5 * noise()) * valid[..., None]
    out = []
    xs = x.cpu().numpy() * COORD_SCALE
    for i, p in enumerate(programs):
        rooms = []
        for slot, r in enumerate(p["rooms"]):
            n = len(r["corners"])
            rooms.append(xs[i, slot * MAX_CORNERS: slot * MAX_CORNERS + n].astype(np.float64))
        out.append(rooms)
    return out


# ----------------------------------------------------------------------------------------- repair and metrics
# A layout is accepted only if the corrections were small: scaling within about +-20 % in area, gaps <= 5 % and
# overlaps between rooms <= 5 % of the target area, and straightening/fixing moved <= 10 % of the target area.
ACCEPT_SCALE = (0.9, 1.1)
WALL_BRIDGE_M = 0.4  # spaces up to this width between rooms count as walls
ACCEPT_GAP_SHARE = 0.05
ACCEPT_OVERLAP_SHARE = 0.05
# Rooms must also fit together like in real homes (added 23 Dec 2026, before the 80k run: the pilot's accepted plans
# included rooms floating metres apart). (max rooms, min share of room outline within a wall of another room, min share
# of the bounding box filled) = 5th percentiles of real TRAINING floors with that many rooms, rounded down;
# scripts/v2_fit_limits.py recomputes them. About 91 % of real floors pass in every group.
FIT_LIMITS = ((2, 0.12, 0.72), (3, 0.23, 0.63), (5, 0.44, 0.68), (8, 0.52, 0.63), (11, 0.60, 0.57), (99, 0.64, 0.54))
G3_MIN_IOU, G3_MAX_INVALID_PCT = 0.9, 5.0  # gate G3 of docs/v1_review_and_v2_plan.md, C11
ACCEPT_REPAIR_SHARE = 0.10


def _snap(pts: np.ndarray) -> np.ndarray:
    """Make every edge axis-aligned: alternate shared x / shared y between neighbours (even corner count)."""
    n = len(pts)
    if n < 4 or n % 2:
        return pts
    best = None
    for start in (0, 1):  # edge 0 horizontal or vertical
        p = pts.copy()
        for i in range(n):
            j = (i + 1) % n
            horiz = (i + start) % 2 == 0
            if horiz:
                y = (p[i, 1] + p[j, 1]) / 2 if i < n - 1 else p[i, 1]
                p[i, 1] = p[j, 1] = y
            else:
                x = (p[i, 0] + p[j, 0]) / 2 if i < n - 1 else p[i, 0]
                p[i, 0] = p[j, 0] = x
        cost = np.abs(p - pts).sum()
        if best is None or cost < best[0]:
            best = (cost, p)
    return best[1]


def _poly(pts: np.ndarray) -> Polygon | None:
    if len(pts) < 3:
        return None
    return Polygon(pts)


def fit_metrics(polys: list[Polygon]) -> dict:
    """How well rooms fit together: outline shared with other rooms, bounding box filled, rooms touching nothing."""
    if len(polys) < 2:
        return {"shared_outline": 1.0, "box_fill": 1.0, "detached_rooms": 0}
    near = [p.buffer(WALL_BRIDGE_M, join_style="mitre") for p in polys]
    shared = [p.exterior.intersection(unary_union(near[:i] + near[i + 1:])).length for i, p in enumerate(polys)]
    box = unary_union(polys).minimum_rotated_rectangle.area
    return {
        "shared_outline": sum(shared) / sum(p.exterior.length for p in polys),
        "box_fill": sum(p.area for p in polys) / box if box > 0 else 0.0,
        "detached_rooms": sum(x < 0.5 for x in shared),
    }


def fits_like_real(m: dict, n: int) -> bool:
    _, shared, fill = next(lim for lim in FIT_LIMITS if n <= lim[0])
    return n < 2 or (m["shared_outline"] >= shared and m["box_fill"] >= fill)


def reproduction_iou(rooms: list[np.ndarray], real: list[np.ndarray]) -> float:
    """Raw output vs the real floor, room by room: summed intersection / summed union (metres, no repair)."""
    inter = union = 0.0
    for g, r in zip(rooms, real, strict=True):
        a, b = make_valid(Polygon(g)), Polygon(r)
        inter += a.intersection(b).area
        union += a.union(b).area
    return inter / union


def evaluate_layout(rooms: list[np.ndarray], target_area: float, n_target: int) -> dict:
    """Raw and repaired polygon metrics for one generated layout (metres)."""
    raw = [_poly(r) for r in rooms]
    raw_valid = [p is not None and p.is_valid and p.area >= MIN_ROOM_M2 for p in raw]
    raw_ok = [p for p, v in zip(raw, raw_valid) if v]
    raw_union = unary_union(raw_ok) if raw_ok else Polygon()
    raw_sum = sum(p.area for p in raw_ok)
    raw_shape = [make_valid(p) if p is not None else Polygon() for p in raw]  # self-crossing rooms still have a region
    m = {
        "raw_valid_rooms": int(sum(raw_valid)),
        "raw_all_valid": bool(all(raw_valid)),
        "raw_area_m2": raw_sum,
        "raw_overlap_m2": raw_sum - raw_union.area,
    }
    # repair: snap to axes, fix invalid polygons (largest part), clip overlaps (smaller room keeps the shared part)
    fixed = []
    for r in rooms:
        p = _poly(_snap(r))
        if p is None:
            fixed.append(None)
            continue
        p = p.buffer(0)
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda g: g.area)
        fixed.append(p if not p.is_empty else None)
    # overlap that clipping will remove, over all rooms (also the ones that were invalid before the fix)
    present = [p for p in fixed if p is not None]
    overlap = sum(p.area for p in present) - unary_union(present).area if present else 0.0
    order = sorted([i for i, p in enumerate(fixed) if p is not None], key=lambda i: fixed[i].area)
    taken, clipped = None, {}
    for i in order:
        p = fixed[i] if taken is None else fixed[i].difference(taken)
        if isinstance(p, MultiPolygon):
            p = max(p.geoms, key=lambda g: g.area)
        if p.is_empty:
            continue
        clipped[i] = p
        taken = p if taken is None else unary_union([taken, p])
    rep = [clipped.get(i) for i in range(len(rooms))]
    rep_valid = [p is not None and p.is_valid and p.area >= MIN_ROOM_M2 for p in rep]
    area_before = sum(p.area for p, v in zip(rep, rep_valid) if v)
    s = math.sqrt(target_area / area_before) if area_before > 0 else 1.0
    area_after = area_before * s * s
    # gaps: holes inside the outer boundary of the repaired layout
    gap = 0.0
    if taken is not None and not taken.is_empty:
        # rooms are separated by walls: close wall-sized spaces first, then look for holes and separate blocks
        closed = taken.buffer(WALL_BRIDGE_M / 2, join_style="mitre").buffer(-WALL_BRIDGE_M / 2, join_style="mitre")
        geoms = closed.geoms if isinstance(closed, MultiPolygon) else [closed]
        gap = sum(Polygon(h).area for g in geoms for h in g.interiors) * s * s
        m["rep_disconnected"] = len(geoms) > 1
    changed = sum((f if f is not None else Polygon()).symmetric_difference(r).area for f, r in zip(fixed, raw_shape))
    m.update({
        "rep_valid_rooms": int(sum(rep_valid)),
        "rooms_exact": int(sum(rep_valid)) == n_target,
        "area_before_scaling_m2": area_before,
        "scale": s,
        "area_m2": area_after,
        "area_err_pct": abs(area_after - target_area) / target_area * 100,
        "area_err_before_scaling_pct": abs(area_before - target_area) / target_area * 100,
        "gap_m2": gap,
        "overlap_m2": overlap,
        "repair_change_m2": changed,
        "polygons_m": [np.asarray(p.exterior.coords)[:-1].tolist() * 1 if p is not None else [] for p in rep],
    })
    m["polygons_m"] = [[[x * s, y * s] for x, y in poly] for poly in m["polygons_m"]]
    m["raw_polygons_m"] = [np.round(r, 3).tolist() for r in rooms]
    m |= fit_metrics([Polygon(p) for p, v in zip(m["polygons_m"], rep_valid) if v])
    m["fits_like_real"] = fits_like_real(m, n_target)
    # acceptance: repair and scaling may only make small corrections
    m["small_corrections"] = bool(  # the pilot's acceptance rule of 23 Dec 2026, kept for comparison
        m["rooms_exact"]
        and ACCEPT_SCALE[0] <= s <= ACCEPT_SCALE[1]
        and gap <= ACCEPT_GAP_SHARE * target_area
        and overlap <= ACCEPT_OVERLAP_SHARE * target_area
        and changed <= ACCEPT_REPAIR_SHARE * target_area
    )
    m["accepted"] = m["small_corrections"] and m["fits_like_real"]
    return m


# Separate blocks are reported, not rejected: 9.0 % of real validation floors have them (22 Dec 2026).
REAL_DISCONNECTED_PCT = 9.0


# ----------------------------------------------------------------------------------------- evaluation run
def summarize(rows: list[dict]) -> dict:
    f = lambda k: [r[k] for r in rows]
    pct = lambda xs: round(100 * float(np.mean(xs)), 2)
    return {
        "layouts": len(rows),
        "accepted_pct": pct(f("accepted")),
        "small_corrections_pct": pct(f("small_corrections")),
        "fits_like_real_pct": pct(f("fits_like_real")),
        "shared_outline_median_pct": round(100 * float(np.median(f("shared_outline"))), 1),
        "box_fill_median_pct": round(100 * float(np.median(f("box_fill"))), 1),
        "plans_with_detached_room_pct": pct([d > 0 for d in f("detached_rooms")]),
        "rooms_exact_pct": pct(f("rooms_exact")),
        "raw_rooms_exact_pct": pct([r["raw_valid_rooms"] == r["n_target"] for r in rows]),
        "raw_all_polygons_valid_pct": pct(f("raw_all_valid")),
        "raw_invalid_polygons_pct": round(100 * (1 - sum(f("raw_valid_rooms")) / sum(f("n_target"))), 2),
        "area_within_2pct_pct": pct([e <= 2 for e in f("area_err_pct")]),
        "area_err_before_scaling_median_pct": round(float(np.median(f("area_err_before_scaling_pct"))), 2),
        "scale_median": round(float(np.median(f("scale"))), 3),
        "overlap_share_median_pct": round(100 * float(np.median([r["overlap_m2"] / r["target_area"] for r in rows])), 2),
        "overlap_over_5pct_pct": pct([r["overlap_m2"] > ACCEPT_OVERLAP_SHARE * r["target_area"] for r in rows]),
        "gap_share_median_pct": round(100 * float(np.median([r["gap_m2"] / r["target_area"] for r in rows])), 2),
        "disconnected_pct": pct([r.get("rep_disconnected", True) for r in rows]),
        "repair_change_share_median_pct": round(100 * float(np.median(
            [r["repair_change_m2"] / r["target_area"] for r in rows])), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/processed/v2/floors.jsonl"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--floors", type=int, default=200)
    ap.add_argument("--program", choices=["real", "sampled"], default="real",
                    help="real: types/areas of each validation floor; sampled: room-program sampler from (A, N)")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=1.0, help="1: fresh noise at every step; 0: plain DDIM")
    ap.add_argument("--any-program", action="store_true", help="also borrow room lists without kitchen, bath or bedroom")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    floors = load_floors(args.data, args.split)[: args.floors]
    sampler = RoomProgramSampler(load_floors(args.data, "train"), seed=args.seed, hall=not args.any_program)
    programs = [fl if args.program == "real" else sampler.sample(fl["area_m2"], len(fl["rooms"])) for fl in floors]
    rows = []
    for i in range(0, len(programs), args.batch):
        chunk = programs[i:i + args.batch]
        for fl, p, layout in zip(floors[i:i + args.batch], chunk,
                                 generate(model, chunk, args.steps, args.guidance, args.seed + i, device, args.eta)):
            m = evaluate_layout(layout, fl["area_m2"], len(fl["rooms"]))
            m.update({"plan": fl["plan"], "floor": fl["floor"], "target_area": fl["area_m2"],
                      "n_target": len(fl["rooms"]), "groups": [GROUPS[r["group"]] for r in p["rooms"]]})
            if args.program == "real":
                m["reproduction_iou"] = reproduction_iou(layout, [np.array(r["corners"]) for r in fl["rooms"]])
            rows.append(m)
        print(f"{len(rows)}/{len(programs)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "layouts.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    s = summarize(rows)
    if args.program == "real":
        s["reproduction_iou_mean"] = round(float(np.mean([r["reproduction_iou"] for r in rows])), 4)
    if args.program == "real" and args.split == "train":  # gate G3 (plan C11): only for floors it had to memorize
        s["g3_pass"] = bool(s["reproduction_iou_mean"] >= G3_MIN_IOU and s["raw_invalid_polygons_pct"] < G3_MAX_INVALID_PCT)
    s |= {"ckpt": str(args.ckpt), "program": args.program, "steps": args.steps,
                           "guidance": args.guidance, "eta": args.eta, "hall_programs": not args.any_program, "split": args.split}
    (args.out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
