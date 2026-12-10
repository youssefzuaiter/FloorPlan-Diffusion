# Colab: final evaluation on the 504 test floors (baseline and final fine-tune)

Run once, after the fine-tune has finished (finetune/final/model_ema.pt on Drive). New output folders only:
eval_baseline_test504, eval_finetune_test504, compare_test504.log. The validation results are not touched.
Same requests and seeds for both models, so the comparison is paired. About 3 hours on a T4.

Cell 1: mount Drive.

```
from google.colab import drive
drive.mount("/content/drive")
```

Cell 2: start (run once).

```
%%bash
set -eo pipefail
D=/content/drive/MyDrive/floorplan-run
test -d /content/drive/MyDrive || { echo "Drive is not mounted: run Cell 1 first"; exit 1; }
nvidia-smi -L || { echo "No GPU: Runtime > Change runtime type > T4 GPU"; exit 1; }
for f in floorplan-bundle.tar.gz unet_ft.py generate_ft.py baseline/model_config.json baseline/final/model_ema.pt finetune/model_config.json finetune/final/model_ema.pt; do
  test -e /content/drive/MyDrive/$f -o -e $D/$f || { echo "$f not found"; exit 1; }
done
pkill -f eval_checkpoint.py || true; pkill -f compare_paired.py || true
pip uninstall -y -q torchao || true
pip install -q diffusers==0.41.0 accelerate==1.15.0 beautifulsoup4 lxml safetensors
# two clean copies of the code: the baseline uses the original model code, the fine-tune its own
for d in eval_base eval_ft; do
  rm -rf /content/$d && mkdir -p /content/$d && tar -xf /content/drive/MyDrive/floorplan-bundle.tar.gz -C /content/$d
  mkdir -p /content/$d/floorplan-diffusion/scripts
  cat > /content/$d/floorplan-diffusion/scripts/eval_checkpoint.py <<'EOF'
"""Evaluate one checkpoint on ALL validation floors, with the leakage flags and a memorization check.

    python scripts/eval_checkpoint.py <run-dir> <weights> <out-dir>        # env FT_EVAL_N (default 493), FT_EVAL_STEPS (100)

One draw per validation floor, each floor's own area and room count as the request, seeds i (batch index) as in
scripts/sweep_sampler.py, DDPM sampler, guidance 1, trailing grid (the settings chosen on the 16-floor sweep).

Reports, for all floors and for the floors that are not flagged as near-duplicates of a training floor:
  area error (median), area within 10 %, rooms exact, rooms within 1, VALID, collapsed, isolated pixels,
  correlations, each with a 95 % interval.
Memorization check: for every generated plan, the nearest training floor by IoU (8 symmetries), compared with
the same statistic for the real validation floors (reference from scripts/leakage_audit.py).
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.data.constraints import AreaBounds
from src.data.dataset import CubiCasaDataset
from src.data.svg_parser import load_mask
from src.models.generate import load_model, measure, pick_device, sample_cfg, save_grid, to_masks
from src.utils.validator import DesignValidator

# validation floors whose nearest training floor has IoU >= 0.90 (from scripts/leakage_audit.py, 12 Nov 2026)
FLAGGED_VAL = {
    "val/high_quality_architectural/642/Floor-1",
    "val/high_quality_architectural/1186/Floor-1",
    "val/high_quality_architectural/575/Floor-1",
    "val/high_quality/3750/Floor-1",
    "val/colorful/14888/Floor-1",
    "val/high_quality_architectural/1848/Floor-1",
    "val/high_quality_architectural/6602/Floor-1",
    "val/high_quality_architectural/6302/Floor-1",
}


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def symmetries(mask):
    out = []
    for k in range(4):
        r = np.rot90(mask, k, axes=(1, 2))
        out += [r, r[:, :, ::-1]]
    return np.stack(out)


def best_iou(query8, bank, bank_sums, chunk=1024):
    """best IoU of 8 symmetries of one plan against the training bank.

    bank is a torch uint8 tensor, on the GPU when there is one; chunks are cast to float32 there (exact counts)."""
    q = torch.from_numpy(np.ascontiguousarray(query8)).to(bank.device, torch.float32)
    qs = q.sum(1)
    best = -1.0
    for s in range(0, bank.shape[0], chunk):
        b = bank[s:s + chunk].to(torch.float32)
        inter = q @ b.T
        union = qs[:, None] + bank_sums[s:s + chunk][None, :] - inter
        iou = torch.where(union > 0, inter / union.clamp_min(1), torch.zeros_like(inter))
        best = max(best, float(iou.max()))
    return best


def valid(mask, cm):
    v = DesignValidator(mask, cm)
    return not (v.check_topology() or v.check_code_compliance() or v.check_structural_feasibility())


def isolated(mask):
    out = []
    for ch in mask.astype(bool):
        nb = np.zeros_like(ch)
        nb[1:] |= ch[:-1]
        nb[:-1] |= ch[1:]
        nb[:, 1:] |= ch[:, :-1]
        nb[:, :-1] |= ch[:, 1:]
        out.append(float((ch & ~nb).sum() / max(ch.sum(), 1)))
    return out


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def block(name, idx, area, rooms, asked_area, asked_rooms, masks, cm, vflags):
    a, r, m = area[idx], rooms[idx], masks[idx]
    err = np.abs(a - asked_area[idx]) / asked_area[idx]
    n = int(idx.sum()) if idx.dtype == bool else len(idx)
    k_area, k_eq, k_pm1 = int((err <= 0.10).sum()), int((r == asked_rooms[idx]).sum()), int((np.abs(r - asked_rooms[idx]) <= 1).sum())
    k_valid = int(vflags[idx].sum())
    k_col = int((a < 0.2 * asked_area[idx]).sum())
    iso = np.mean([isolated(x) for x in m], axis=0) * 100
    rows = [
        ("median area error", f"{np.median(err) * 100:.1f} %", ""),
        ("area within 10 %", f"{100 * k_area / n:.1f} %", "%.1f–%.1f" % wilson(k_area, n)),
        ("rooms exact", f"{100 * k_eq / n:.1f} %", "%.1f–%.1f" % wilson(k_eq, n)),
        ("rooms within 1", f"{100 * k_pm1 / n:.1f} %", "%.1f–%.1f" % wilson(k_pm1, n)),
        ("VALID", f"{100 * k_valid / n:.1f} %", "%.1f–%.1f" % wilson(k_valid, n)),
        ("collapsed (under 20 % of request)", f"{k_col} / {n}", ""),
        ("isolated pixels % (walls / rooms / doors)", f"{iso[0]:.1f} / {iso[1]:.1f} / {iso[2]:.1f}", ""),
        ("corr(asked, got) area / rooms", f"{corr(asked_area[idx], a):.2f} / {corr(asked_rooms[idx], r):.2f}", ""),
    ]
    print(f"\n{name}: {n} floors")
    for label, value, ci in rows:
        print(f"  {label:<42}{value:>22}   {('95 % ' + ci) if ci else ''}")


def main():
    run, weights, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    N = int(os.environ.get("FT_EVAL_N", 493))
    STEPS = int(os.environ.get("FT_EVAL_STEPS", 100))
    cfg = json.loads((run / "model_config.json").read_text())
    print("model_config:", cfg, flush=True)
    device = pick_device()
    model = load_model(Path(weights), cfg).to(device)
    bounds, cm, size = AreaBounds(*cfg["area_bounds_m2"]), cfg["cm_per_px"], cfg["image_size"]

    split = os.environ.get("FT_EVAL_SPLIT", "val")
    val = CubiCasaDataset(split, augment=False, area_bounds=bounds)
    items = [val[int(i)] for i in np.linspace(0, len(val) - 1, N).astype(int)]
    keys = [f"{split}/{val.rows.iloc[int(i)]['plan']}/{val.rows.iloc[int(i)]['floor']}" for i in np.linspace(0, len(val) - 1, N).astype(int)]
    constraints = torch.stack([it["constraints"] for it in items])
    asked_area = np.array([float(it["area_m2"]) for it in items])
    asked_rooms = np.array([int(it["room_count"]) for it in items])

    t0 = time.monotonic()
    masks = np.concatenate([
        to_masks(sample_cfg(model, constraints[i:i + 8], 1.0, STEPS, "ddpm", seed=i, image_size=size, timestep_spacing="trailing"))
        for i in range(0, N, 8)
    ])
    sample_s = time.monotonic() - t0
    got = [measure(m, cm) for m in masks]
    area = np.array([g[0] for g in got])
    rooms = np.array([g[1] for g in got])
    vflags = np.array([valid(m, cm) for m in masks])
    flagged = np.array([k in FLAGGED_VAL for k in keys])
    print(f"sampled {N} plans in {sample_s:.0f} s on {device}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "generated_masks.npz", masks=masks, keys=np.array(keys))  # kept even if a later step fails

    # memorization: nearest training floor of each generated plan, and of each real validation floor (reference)
    t1 = time.monotonic()
    train = CubiCasaDataset("train", augment=False, area_bounds=bounds)
    bank = torch.from_numpy(np.stack([load_mask(train.processed_dir / m).reshape(-1) for m in train.rows["mask"]])).to(device)
    bank_sums = bank.sum(1, dtype=torch.float32)
    gen_nn = np.array([best_iou(symmetries(m).reshape(8, -1), bank, bank_sums) for m in masks])
    real_nn = np.array([best_iou(symmetries(it["mask"].numpy().astype(np.uint8)).reshape(8, -1), bank, bank_sums) for it in items])
    print(f"memorization check done in {time.monotonic() - t1:.0f} s", flush=True)

    everything = np.ones(N, bool)
    block("ALL validation floors", everything, area, rooms, asked_area, asked_rooms, masks, cm, vflags)
    block("validation floors not flagged as near-duplicates", ~flagged, area, rooms, asked_area, asked_rooms, masks, cm, vflags)

    print("\nnearest training floor, IoU (8 symmetries):")
    print(f"  generated plans   median {np.median(gen_nn):.3f}  p90 {np.percentile(gen_nn, 90):.3f}  max {gen_nn.max():.3f}  >=0.90 {(gen_nn >= 0.9).mean() * 100:.1f} %")
    print(f"  real val floors   median {np.median(real_nn):.3f}  p90 {np.percentile(real_nn, 90):.3f}  max {real_nn.max():.3f}  >=0.90 {(real_nn >= 0.9).mean() * 100:.1f} %")
    print("  (real val floors are the reference: a generator that copies its training set would score above it)")

    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "eval_arrays.npz", area=area, rooms=rooms, asked_area=asked_area, asked_rooms=asked_rooms,
             gen_nn=gen_nn, real_nn=real_nn, valid=vflags, flagged=flagged)
    caps = [f"asked {a:.0f} m2, {r} rooms\ngot   {g:.0f} m2, {n} rooms" for a, r, g, n in zip(asked_area[:8], asked_rooms[:8], area[:8], rooms[:8])]
    print("grid:", save_grid(masks[:8], caps, out / "first8.png", cols=4, scale=1))


if __name__ == "__main__":
    main()
EOF
  cat > /content/$d/floorplan-diffusion/scripts/compare_paired.py <<'EOF'
"""Floor-by-floor comparison of two evaluations made by scripts/eval_checkpoint.py on the same floors and seeds.

    python scripts/compare_paired.py <baseline eval_arrays.npz> <candidate eval_arrays.npz>

For each criterion (room count exact, within one room, area within 10 %, VALID) it counts the floors where only the
candidate succeeds (b) and where only the baseline succeeds (c), and gives the exact two-sided McNemar p-value
(binomial test on the b + c discordant floors). Also prints the pre-registered decision: the candidate is adopted only
if its 95 % Wilson interval for rooms exact or rooms within 1 lies above the baseline's interval, and the median
nearest-training IoU of its plans is at most the real validation reference + 0.05.
"""

import math
import sys

import numpy as np


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def successes(d):
    err = np.abs(d["area"] - d["asked_area"]) / d["asked_area"]
    return {
        "rooms exact": d["rooms"] == d["asked_rooms"],
        "rooms within 1": np.abs(d["rooms"] - d["asked_rooms"]) <= 1,
        "area within 10 %": err <= 0.10,
        "VALID": d["valid"].astype(bool),
    }


def main(argv):
    base, cand = np.load(argv[0]), np.load(argv[1])
    if not (np.array_equal(base["asked_rooms"], cand["asked_rooms"]) and np.allclose(base["asked_area"], cand["asked_area"])):
        raise SystemExit("the two runs did not use the same requests: the paired comparison is not valid")
    n = len(base["asked_rooms"])
    sb, sc = successes(base), successes(cand)
    print(f"\npaired comparison on {n} floors (same requests, same seeds)")
    print(f"  {'criterion':<18}{'baseline':>18}{'candidate':>18}{'only cand.':>12}{'only base':>11}{'McNemar p':>11}")
    for key in sb:
        kb, kc = int(sb[key].sum()), int(sc[key].sum())
        b, c = int((sc[key] & ~sb[key]).sum()), int((sb[key] & ~sc[key]).sum())
        print(f"  {key:<18}{f'{kb} ({100 * kb / n:.1f} %)':>18}{f'{kc} ({100 * kc / n:.1f} %)':>18}{b:>12}{c:>11}{mcnemar_exact(b, c):>11.4f}")

    print("\npre-registered rule")
    better = []
    for key in ("rooms exact", "rooms within 1"):
        lo_c, hi_c = wilson(int(sc[key].sum()), n)
        lo_b, hi_b = wilson(int(sb[key].sum()), n)
        ok = lo_c > hi_b
        better.append(ok)
        print(f"  {key:<16} candidate {lo_c:.1f}–{hi_c:.1f} %  vs baseline {lo_b:.1f}–{hi_b:.1f} %  -> {'above' if ok else 'not above'}")
    gen, real = float(np.median(cand["gen_nn"])), float(np.median(cand["real_nn"]))
    mem_ok = gen <= real + 0.05
    print(f"  memorization     generated median {gen:.3f} vs real {real:.3f} + 0.05 -> {'clean' if mem_ok else 'FAILS'}")
    print(f"\nVERDICT: {'ADOPT the candidate' if any(better) and mem_ok else 'do NOT adopt: no registered improvement'}")


if __name__ == "__main__":
    main(sys.argv[1:])
EOF
done
cp $D/unet_ft.py /content/eval_ft/floorplan-diffusion/src/models/unet.py
cp $D/generate_ft.py /content/eval_ft/floorplan-diffusion/src/models/generate.py
B=$D/eval_baseline_test504; F=$D/eval_finetune_test504
mkdir -p $B $F
cat > /content/run_test.sh <<EOF
set -e
export FT_EVAL_SPLIT=test FT_EVAL_N=504 PYTHONPATH=.
cd /content/eval_base/floorplan-diffusion
python -u scripts/eval_checkpoint.py $D/baseline $D/baseline/final/model_ema.pt $B > $B/eval.log 2>&1
cd /content/eval_ft/floorplan-diffusion
python -u scripts/eval_checkpoint.py $D/finetune $D/finetune/final/model_ema.pt $F > $F/eval.log 2>&1
python -u scripts/compare_paired.py $B/eval_arrays.npz $F/eval_arrays.npz > $D/compare_test504.log 2>&1
echo ALL DONE >> $D/compare_test504.log
EOF
nohup bash /content/run_test.sh > $D/run_test504.log 2>&1 < /dev/null &
echo "started: baseline, then fine-tune, on all 504 test floors (about 3 hours)"
```

Cell 3: check (any time). Finished when the comparison ends with ALL DONE.

```
%%bash
D=/content/drive/MyDrive/floorplan-run
pgrep -f "run_test.sh" > /dev/null && echo "still running" || echo "NOT running"
for x in eval_baseline_test504 eval_finetune_test504; do echo "== $x"; tail -n 3 $D/$x/eval.log 2>/dev/null; done
echo "== run log"; tail -n 5 $D/run_test504.log 2>/dev/null
echo "== comparison"; cat $D/compare_test504.log 2>/dev/null || echo "(not yet)"
```

If Colab disconnects: reconnect (T4), run Cell 1 and Cell 2 again. It starts over (each run is about 80 minutes).
