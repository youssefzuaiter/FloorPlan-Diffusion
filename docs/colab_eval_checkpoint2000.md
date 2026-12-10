# Colab cells: evaluate finetune/checkpoint-2000 (12 Nov 2026)

Same 16 validation floors, seeds and sampler as the 29 Oct sweep (ddpm, 100 steps, guidance 1). Writes only to My Drive/floorplan-run/eval_ckpt2000. The script inside cell 1 is also saved as scripts/eval_checkpoint.py.

Cell 1 (about 4 minutes, then starts best-of-8 in the background):

```
%%bash
set -eo pipefail
D=/content/drive/MyDrive/floorplan-run
test -d /content/drive/MyDrive || { echo "Drive is not mounted: run the mount cell first"; exit 1; }
nvidia-smi -L || { echo "No GPU: Runtime > Change runtime type > T4 GPU"; exit 1; }
test -d $D/finetune/checkpoint-2000 || { echo "checkpoint-2000 not found in $D/finetune"; exit 1; }
test -f $D/finetune/model_config.json || { echo "model_config.json missing in $D/finetune"; exit 1; }
if [ ! -d /content/floorplan-diffusion/src ]; then
  cd /content
  tar -xf /content/drive/MyDrive/floorplan-bundle.tar.gz
  pip uninstall -y -q torchao
  pip install -q diffusers==0.41.0 accelerate==1.15.0 beautifulsoup4 lxml safetensors
fi
cd /content/floorplan-diffusion
cp $D/unet_ft.py src/models/unet.py
cp $D/train_ft.py src/models/train.py
cp $D/generate_ft.py src/models/generate.py
mkdir -p scripts
cp $D/best_of_n_v2.py scripts/best_of_n.py
cat > /content/ft_eval.py <<'EOF'
"""One draw per validation floor, same 16 floors / seeds / sampler as the sweep that gave the baseline row (ddpm, 100 steps, guidance 1)."""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
from src.data.constraints import AreaBounds
from src.data.dataset import CubiCasaDataset
from src.models.generate import load_model, measure, pick_device, sample_cfg, save_grid, to_masks
from src.utils.validator import DesignValidator

run, ckpt, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
N, STEPS = int(os.environ.get("FT_EVAL_N", 16)), int(os.environ.get("FT_EVAL_STEPS", 100))
cfg = json.loads((run / "model_config.json").read_text())
print("model_config:", cfg, flush=True)
if not cfg.get("time_conditioning"):
    print("WARNING: model_config.json has no time_conditioning=true: this is not the fine-tune's config")
device = pick_device()
if ckpt == "untrained":  # smoke test only
    from src.models.unet import FloorPlanUNet
    model = FloorPlanUNet(tuple(cfg["block_out_channels"]), cfg.get("time_conditioning", False)).eval().to(device)
else:
    model = load_model(Path(ckpt), cfg).to(device)
bounds, cm, size = AreaBounds(*cfg["area_bounds_m2"]), cfg["cm_per_px"], cfg["image_size"]
val = CubiCasaDataset("val", augment=False, area_bounds=bounds)
items = [val[int(i)] for i in np.linspace(0, len(val) - 1, N).astype(int)]
constraints = torch.stack([it["constraints"] for it in items])
asked_area = np.array([float(it["area_m2"]) for it in items])
asked_rooms = np.array([int(it["room_count"]) for it in items])
t0 = time.monotonic()
masks = np.concatenate([to_masks(sample_cfg(model, constraints[i:i + 8], 1.0, STEPS, "ddpm", seed=i, image_size=size, timestep_spacing="trailing"))
                        for i in range(0, N, 8)])
sec = time.monotonic() - t0
got = [measure(m, cm) for m in masks]
area, rooms = np.array([g[0] for g in got]), np.array([g[1] for g in got])
err = np.abs(area - asked_area) / asked_area


def valid(m):
    v = DesignValidator(m, cm)
    return not (v.check_topology() or v.check_code_compliance() or v.check_structural_feasibility())


def isolated(m):  # share of set pixels with no set 4-neighbour, per channel
    res = []
    for ch in m.astype(bool):
        nb = np.zeros_like(ch)
        nb[1:] |= ch[:-1]; nb[:-1] |= ch[1:]; nb[:, 1:] |= ch[:, :-1]; nb[:, :-1] |= ch[:, 1:]
        res.append((ch & ~nb).sum() / max(ch.sum(), 1))
    return res


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


iso = np.mean([isolated(m) for m in masks], axis=0) * 100
print(f"\n{'':<26}{'area err':>9}{'<=10%':>7}{'rooms==':>9}{'+-1':>7}{'collapsed':>10}{'isolated % w/r/d':>20}{'VALID':>8}{'corr A/N':>12}")
print(f"{'checkpoint (this run)':<26}{np.median(err)*100:>8.1f}%{(err<=0.10).mean()*100:>6.1f}%{(rooms==asked_rooms).mean()*100:>8.1f}%"
      f"{(np.abs(rooms-asked_rooms)<=1).mean()*100:>6.1f}%{int((area<0.2*asked_area).sum()):>7}/{len(masks)}"
      f"{iso[0]:>8.1f}{iso[1]:>6.1f}{iso[2]:>6.1f}{np.mean([valid(m) for m in masks])*100:>9.1f}%{corr(asked_area,area):>7.2f} /{corr(asked_rooms,rooms):>5.2f}")
print(f"{'baseline, step 50,000':<26}{'22.8%':>9}{'31.2%':>7}{'0.0%':>9}{'6.2%':>7}{'3/16':>10}{'0.3   0.0   2.9':>20}{'50.0%':>8}{'0.88 / 0.31':>12}   (from the 29 Oct sweep)")
print(f"\nasked area  {' '.join(f'{a:.0f}' for a in asked_area)}")
print(f"got area    {' '.join(f'{a:.0f}' for a in area)}")
print(f"asked rooms {' '.join(str(a) for a in asked_rooms)}")
print(f"got rooms   {' '.join(str(a) for a in rooms)}")
print(f"\n{len(masks)} plans in {sec:.0f} s on {device}")
out.mkdir(parents=True, exist_ok=True)
caps = [f"asked {a:.0f} m2, {r} rooms\ngot   {g:.0f} m2, {n} rooms" for a, r, g, n in zip(asked_area[:8], asked_rooms[:8], area[:8], rooms[:8])]
print("grid:", save_grid(masks[:8], caps, out / "ckpt_g1_first8.png", cols=4, scale=1))
EOF
OUT=$D/eval_ckpt2000
mkdir -p $OUT
echo "evaluating checkpoint-2000 (single draw, 16 validation floors; about 4 minutes)"
PYTHONPATH=. python -u /content/ft_eval.py $D/finetune $D/finetune/checkpoint-2000 /content/ft_eval 2>&1 | tee /content/ft_single.txt
cp /content/ft_single.txt $OUT/single_draw.txt
cp /content/ft_eval/ckpt_g1_first8.png $OUT/
nohup env PYTHONPATH=. python -u scripts/best_of_n.py --run-dir $D/finetune --weights $D/finetune/checkpoint-2000 \
  --n 16 --candidates 8 --out-dir /content/ft_eval > /content/ft_bon.log 2>&1 < /dev/null &
echo "best-of-8 started in the background (about 22 minutes); check it with the next cell"
```

Cell 2 (about 22 minutes later; copies the logs to Drive):

```
%%bash
pgrep -af "scripts/best_of_n.py" > /dev/null && echo "still running" || echo "finished"
tail -n 45 /content/ft_bon.log
D=/content/drive/MyDrive/floorplan-run/eval_ckpt2000
cp /content/ft_bon.log $D/best_of_8.log
cp /content/ft_eval/best_of_n.png $D/ 2>/dev/null || true
```
