"""Leakage audit: how close is every validation and test floor to a training floor?

    python scripts/leakage_audit.py                  # all 493 validation and 504 test floors (CPU, one core, minutes)
    python scripts/leakage_audit.py --limit 40       # quick check on the first 40 floors of each split

For each query floor the nearest training floor is the one with the highest intersection-over-union (IoU) of the
three binary channels (walls, rooms, doors/windows), taken over the 8 symmetries of the square. The symmetries are
those the training augmentation uses, so a rotated or mirrored copy of a training plan counts as a duplicate.

Reference: each training floor is also matched against the other training floors (leave-one-out, same metric),
so the validation and test distributions can be compared with how close the training set is to itself. If a
held-out split is no closer to the training set than the training set is to itself, the split adds no leakage
beyond what the dataset already contains.

Also reported: exact duplicate masks (byte-identical after loading), and whether any plan (the drawing, not the
floor) appears in more than one split. The split is plan-level, so the second count should be zero.

Writes outputs/diagnose/leakage_audit.json. Uses only the processed masks; no model and no GPU.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.data.dataset import PROCESSED_DIR
from src.data.svg_parser import load_mask

THRESHOLDS = (0.90, 0.95, 0.98)
BANK_CHUNK = 512  # training floors converted to float32 at a time (about 400 MB)
QUERY_BATCH = 64  # floors per batch, times 8 symmetries (about 400 MB as float32)


def symmetries(mask: np.ndarray) -> np.ndarray:
    """(3, H, W) -> (8, 3, H, W): the four rotations, each with and without a mirror."""
    out = []
    for k in range(4):
        r = np.rot90(mask, k, axes=(1, 2))
        out.append(r)
        out.append(r[:, :, ::-1])
    return np.stack(out)


def iou_matrix(q: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every row of q (n, D) and every row of b (m, D), both 0/1 float32. Empty-vs-empty is 0."""
    inter = q @ b.T
    union = q.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nearest(queries: np.ndarray, bank: np.ndarray, exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each query floor (its 8 symmetries are rows of queries, grouped by 8) return the best IoU over the bank,
    the bank row, and which symmetry gave it.

    queries: (n_floors * 8, D) uint8. bank: (m, D) uint8. exclude: (n_floors,) bank row to ignore, or -1.
    """
    n = queries.shape[0] // 8
    best = np.full(queries.shape[0], -1.0, np.float32)
    arg = np.zeros(queries.shape[0], np.int64)
    for start in range(0, bank.shape[0], BANK_CHUNK):
        chunk = bank[start:start + BANK_CHUNK].astype(np.float32)
        ious = iou_matrix(queries.astype(np.float32), chunk)  # (n*8, chunk)
        if exclude is not None:
            for f, row in enumerate(exclude):
                if start <= row < start + chunk.shape[0]:
                    ious[8 * f:8 * f + 8, row - start] = -1.0
        local = ious.argmax(1)
        local_best = ious[np.arange(ious.shape[0]), local]
        better = local_best > best
        best[better] = local_best[better]
        arg[better] = start + local[better]
    best = best.reshape(n, 8)
    arg = arg.reshape(n, 8)
    pick = best.argmax(1)
    rows = np.arange(n)
    return best[rows, pick], arg[rows, pick], pick


def summarize(values: np.ndarray) -> dict:
    v = np.asarray(values, float)
    out = {"n": int(v.size), "median": round(float(np.median(v)), 4), "p90": round(float(np.percentile(v, 90)), 4),
           "max": round(float(v.max()), 4)}
    for t in THRESHOLDS:
        out[f"share_ge_{t:.2f}_pct"] = round(float((v >= t).mean()) * 100, 2)
    return out


def load_index(processed: Path) -> list[dict]:
    with open(processed / "index.csv") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--out", type=Path, default=Path("outputs/diagnose/leakage_audit.json"))
    p.add_argument("--limit", type=int, default=0, help="first N floors of each split (0 = all)")
    p.add_argument("--train-reference", type=int, default=0,
                   help="training floors used as leave-one-out reference (0 = as many as the validation split)")
    args = p.parse_args(argv)

    rows = load_index(args.processed_dir)
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    train = by_split["train"]
    val, test = by_split["val"], by_split["test"]
    if args.limit:
        val, test = val[:args.limit], test[:args.limit]
    n_ref = args.train_reference or len(by_split["val"])
    ref_rows = list(np.random.default_rng(0).choice(len(train), min(n_ref, len(train)), replace=False))

    t0 = time.monotonic()
    print(f"loading {len(train)} training, {len(val)} validation and {len(test)} test masks ...", flush=True)
    bank = np.stack([load_mask(args.processed_dir / r["mask"]).reshape(-1) for r in train])
    print(f"  bank {bank.shape} in {time.monotonic() - t0:.0f} s", flush=True)

    result = {"thresholds": list(THRESHOLDS), "floors": {}, "summary": {}}

    def run(name, floor_rows, exclude=None):
        t = time.monotonic()
        iou, arg, pick = [], [], []
        for s in range(0, len(floor_rows), QUERY_BATCH):
            batch = floor_rows[s:s + QUERY_BATCH]
            q = np.stack([symmetries(load_mask(args.processed_dir / r["mask"])).reshape(8, -1) for r in batch]).reshape(-1, bank.shape[1])
            ex = None if exclude is None else np.asarray(exclude[s:s + QUERY_BATCH])
            i_, a_, p_ = nearest(q, bank, ex)
            iou.append(i_); arg.append(a_); pick.append(p_)
        iou, arg, pick = np.concatenate(iou), np.concatenate(arg), np.concatenate(pick)
        print(f"  {name}: {len(iou)} floors in {time.monotonic() - t:.0f} s", flush=True)
        return iou, arg, pick

    # training floors against the other training floors
    ref_iou, ref_arg, _ = run("train reference", [train[i] for i in ref_rows], exclude=ref_rows)
    result["summary"]["train_leave_one_out"] = summarize(ref_iou)

    for name, floor_rows in (("val", val), ("test", test)):
        iou, arg, pick = run(name, floor_rows)
        result["summary"][name] = summarize(iou)
        for r, v, a, pk in zip(floor_rows, iou, arg, pick):
            key = f"{r['split']}/{r['plan']}/{r['floor']}"
            result["floors"][key] = {"nn_iou": round(float(v), 4), "nn_train_index": int(a), "nn_train_key":
                                     f"{train[a]['plan']}/{train[a]['floor']}", "symmetry": int(pk)}

    # exact duplicates (byte-identical masks) and plan overlap across splits
    digest = {}
    groups = defaultdict(list)
    for r in rows:
        h = hashlib.sha1(load_mask(args.processed_dir / r["mask"]).tobytes()).hexdigest()
        groups[h].append(f"{r['split']}/{r['plan']}/{r['floor']}")
    dup_groups = [g for g in groups.values() if len(g) > 1]
    plan_splits = defaultdict(set)
    for r in rows:
        plan_splits[r["plan"]].add(r["split"])
    cross_plan = sum(1 for s in plan_splits.values() if len(s) > 1)
    cross_exact = sum(1 for g in dup_groups if len({x.split("/")[0] for x in g}) > 1)
    result["checks"] = {
        "exact_duplicate_groups": len(dup_groups),
        "exact_duplicate_groups_across_splits": cross_exact,
        "plans_in_more_than_one_split": cross_plan,
        "example_exact_duplicate_groups": dup_groups[:5],
    }

    # which subsets the close matches come from
    subset_hits = Counter()
    subset_total = Counter()
    for key, v in result["floors"].items():
        sub = key.split("/")[1].split("/")[0]
        subset_total[sub] += 1
        if v["nn_iou"] >= 0.95:
            subset_hits[sub] += 1
    result["summary"]["val_test_ge_0.95_by_subset"] = {k: f"{subset_hits[k]} of {subset_total[k]}" for k in subset_total}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print("\nnearest-training-floor IoU (8 symmetries)")
    for name in ("train_leave_one_out", "val", "test"):
        s = result["summary"][name]
        print(f"  {name:<20} n={s['n']:<4} median {s['median']:.3f}  p90 {s['p90']:.3f}  max {s['max']:.3f}  "
              f">=0.90 {s['share_ge_0.90_pct']:5.1f}%  >=0.95 {s['share_ge_0.95_pct']:5.1f}%  >=0.98 {s['share_ge_0.98_pct']:5.1f}%")
    print(f"\nexact duplicate groups: {len(dup_groups)} (across splits: {cross_exact})")
    print(f"plans present in more than one split: {cross_plan}")
    print(f"val/test floors with IoU >= 0.95, by subset: {result['summary']['val_test_ge_0.95_by_subset']}")
    print(f"\nwrote {args.out} ({time.monotonic() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
