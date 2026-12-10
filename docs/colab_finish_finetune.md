# Colab: finish the fine-tune (steps ~2,000 -> 10,000), then evaluate final weights

Settings are those of the original run (finetune/config.json on Drive): init from baseline EMA, time conditioning,
lr 5e-5 cosine, 200 warmup, new-layer LR x20, batch 16, fp16, gradient checkpointing, 10,000 steps. --resume continues
from the newest checkpoint. checkpoint-2000 (already evaluated) is copied to finetune_ckpt2000_evaluated first,
because the run keeps only 3 checkpoints. About 6 hours on a T4.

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
test -d /content/drive/MyDrive || { echo "Drive is not mounted: run the mount cell first"; exit 1; }
nvidia-smi -L || { echo "No GPU: Runtime > Change runtime type > T4 GPU"; exit 1; }
for f in unet_ft.py train_ft.py generate_ft.py baseline/final/model_ema.pt finetune/config.json; do test -e $D/$f || { echo "$D/$f not found"; exit 1; }; done
if [ ! -d $D/finetune_ckpt2000_evaluated ]; then
  cp -r $D/finetune/checkpoint-2000 $D/finetune_ckpt2000_evaluated
  echo "backed up checkpoint-2000 to finetune_ckpt2000_evaluated"
fi
pkill -f "src.models.train" || true; pkill -f eval_checkpoint.py || true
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
rm -f $D/finetune/STOP
nohup env PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u -m src.models.train \
  --output-dir $D/finetune --init-from $D/baseline/final/model_ema.pt --time-conditioning \
  --lr 5e-5 --lr-schedule cosine --warmup-steps 200 --new-lr-mult 20 --max-steps 10000 \
  --batch-size 16 --mixed-precision fp16 --gradient-checkpointing --resume \
  > $D/finetune/train_resume.log 2>&1 < /dev/null &
echo "fine-tune resumed in the background (about 6 hours). Log: $D/finetune/train_resume.log"
```

Cell 3: check (any time).

```
%%bash
D=/content/drive/MyDrive/floorplan-run/finetune
pgrep -f "src.models.train" > /dev/null && echo "still training" || echo "NOT running"
grep -E "resumed|training on|done|Error|error" $D/train_resume.log | tail -n 5
tail -n 3 $D/train_log.csv
ls -d $D/checkpoint-* $D/final 2>/dev/null
```

If Colab disconnects: reconnect (T4), run Cell 1 and Cell 2 again; it resumes from the newest checkpoint.
When Cell 3 shows "NOT running", a "done:" line and a final folder: run the evaluation cells of
colab_eval_finetune_493.md again (they pick final/model_ema.pt). Use a new output folder so the checkpoint-2000
results are kept: change OUT=$D/eval_finetune_493 to OUT=$D/eval_finetune_final_493 in its Cell B and Cell C.
