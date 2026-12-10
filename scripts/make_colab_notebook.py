"""Write notebooks/colab_train.ipynb: the training run for Google Colab, with checkpoints on Google Drive.

    python scripts/make_colab_notebook.py

Colab doesn't need the Kaggle dataset mounts: the bundle is one file on Google Drive, and checkpoints are written
straight to Drive, so a disconnect loses at most the steps since the last checkpoint (1,000 steps).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_kaggle_bundle as kaggle  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = PROJECT_ROOT / "notebooks" / "colab_train.ipynb"

# The probe's memory check and its code, shared with the Kaggle notebook.
PROBE_HEAD = kaggle.PROBE.split("def probe(")[0]

INTRO = r"""# Train the floor plan diffusion model on Google Colab

**Before you start**
1. Upload `floorplan-bundle.tar.gz` (from `outputs/kaggle/` on your Mac) to the top level of **My Drive**.
2. **Runtime → Change runtime type → T4 GPU**.
3. **Runtime → Run all**. Keep this tab open: Colab stops a session that is idle or closed.

Checkpoints are written to **My Drive/floorplan-run/baseline** every 1,000 steps.

**To stop at any time:** open the **Terminal** (bottom left of the Colab page) and run
`touch /content/drive/MyDrive/floorplan-run/baseline/STOP`. Training saves a checkpoint at its next step and stops.
**To continue:** reconnect and choose **Runtime → Run all**; training resumes from the newest checkpoint.
If Colab disconnects on its own, the same resume applies.
"""

SETUP = r"""import os, subprocess, sys, tarfile
from pathlib import Path

LOCAL = Path(os.environ.get("COLAB_LOCAL", "/content"))  # the bundle is unpacked on Colab's fast local disk
DRIVE = Path(os.environ.get("COLAB_DRIVE", "/content/drive/MyDrive"))
SMOKE = os.environ.get("FLOORPLAN_SMOKE") == "1"  # tiny CPU run, used to test this notebook

MAX_STEPS = 50_000
BATCH_CANDIDATES = [16, 12, 8, 4]  # the largest one that fits in GPU memory is used
GRADIENT_CHECKPOINTING = True  # the T4 (14.56 GiB) ran out of memory at batch 16 without it

PROJECT = LOCAL / "floorplan-diffusion"
RUN_DIR = DRIVE / "floorplan-run" / "baseline"  # on Drive, so checkpoints survive a disconnect
BUNDLE = DRIVE / "floorplan-bundle.tar.gz"

if "COLAB_DRIVE" not in os.environ and not SMOKE:
    from google.colab import drive
    drive.mount("/content/drive")

import torch
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
elif not SMOKE:
    raise RuntimeError("No GPU: Runtime > Change runtime type > T4 GPU")
"""

UNPACK = r"""import shutil
if PROJECT.exists():
    shutil.rmtree(PROJECT)  # always unpack the bundle from Drive, so code changes take effect; checkpoints are on Drive
if not BUNDLE.exists():
    raise FileNotFoundError(f"{BUNDLE} not found: upload floorplan-bundle.tar.gz to My Drive")
with tarfile.open(BUNDLE) as tf:
    tf.extractall(LOCAL, filter="data")
print("unpacked", BUNDLE)

# Every mask in the index must be present, or training would fail later.
import csv
CUBICASA = PROJECT / "data" / "processed" / "cubicasa5k"
with open(CUBICASA / "index.csv") as f:
    index_rows = list(csv.DictReader(f))
missing = [r["mask"] for r in index_rows if not (CUBICASA / r["mask"]).exists()]
if missing:
    raise RuntimeError(f"{len(missing)} of {len(index_rows)} masks are missing, e.g. {missing[:3]}. Re-upload the bundle.")
print(f"all {len(index_rows)} masks present")
"""

PACKAGES = r"""if not SMOKE:
    # Colab ships a torchao that doesn't match diffusers 0.41; this code doesn't use torchao, so remove it.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers==0.41.0", "accelerate==1.15.0",
                    "beautifulsoup4", "lxml", "safetensors"], check=True)
import diffusers, accelerate
print(f"diffusers {diffusers.__version__}, accelerate {accelerate.__version__}")
"""

PROBE = PROBE_HEAD + r"""
import json

resume = RUN_DIR.exists() and any(RUN_DIR.glob("checkpoint-*"))

def probe(batch):
    # A separate process per batch size, so an out-of-memory crash can't leave memory held.
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    result = subprocess.run([sys.executable, "-c", PROBE_CODE, str(batch)], cwd=PROJECT, env=env,
                            capture_output=True, text=True)
    if result.returncode == 0:
        return True, result.stdout.strip()
    lines = result.stderr.strip().splitlines()
    return False, lines[-1] if lines else "failed without a message"

if SMOKE:
    batch_size = 2  # the smoke run passes its own size to train.py
elif resume and (RUN_DIR / "config.json").exists():
    batch_size = json.loads((RUN_DIR / "config.json").read_text())["batch_size"]
    print(f"resuming with batch size {batch_size}, as in the previous session")
else:
    batch_size = None
    for candidate in BATCH_CANDIDATES:
        fits, detail = probe(candidate)
        print(("fits:     " if fits else "too big: ") + detail)
        if fits:
            batch_size = candidate
            break
    if batch_size is None:
        raise RuntimeError(f"no batch size in {BATCH_CANDIDATES} fits in GPU memory; the messages above say why")
print("training with batch size", batch_size)
"""

TRAIN = r"""args = [sys.executable, "-m", "src.models.train", "--output-dir", str(RUN_DIR)]
if SMOKE:
    args += ["--max-steps", "2", "--batch-size", "2", "--block-out-channels", "32", "32", "32", "32",
             "--checkpoint-every", "1", "--log-every", "1", "--cpu"]
else:
    args += ["--max-steps", str(MAX_STEPS), "--batch-size", str(batch_size), "--mixed-precision", "fp16"]
if GRADIENT_CHECKPOINTING:
    args.append("--gradient-checkpointing")
if resume:
    args.append("--resume")
print(" ".join(args[1:]), flush=True)
log_lines = []
env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
with subprocess.Popen(args, cwd=PROJECT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, bufsize=1) as proc:
    for line in proc.stdout:
        log_lines.append(line)
        if "Warning" not in line:
            print(line, end="", flush=True)
if proc.returncode:
    raise RuntimeError(f"training exited with code {proc.returncode}. Last lines of the log:\n" + "".join(log_lines[-60:]))
"""

SAMPLE = r"""if not (RUN_DIR / "final" / "model_ema.pt").exists():
    print("training has not reached the last step yet; sampling is skipped")
else:
    grid = RUN_DIR / "samples" / "grid_colab.png"
    generate = [sys.executable, "-m", "src.models.generate", "--run-dir", str(RUN_DIR), "--out", str(grid)]
    if SMOKE:
        generate += ["--steps", "2", "--cpu"]
    result = subprocess.run(generate, cwd=PROJECT, capture_output=True, text=True)
    print(result.stdout)
    if result.returncode:
        raise RuntimeError("sampling failed:\n" + result.stderr[-2000:])
    try:
        from IPython.display import Image, display
        display(Image(str(grid)))
    except ImportError:
        print("grid:", grid)
"""

DONE = r"""**When training has finished**, the files are in **My Drive/floorplan-run/baseline**: `final/model_ema.pt`,
`model_config.json` and `train_log.csv`. Copy `final/model_ema.pt` and `model_config.json` into
`outputs/baseline/final/` and `outputs/baseline/` on your Mac, then run `python -m src.models.export_onnx`.
"""

CELLS = [("markdown", INTRO), ("code", SETUP), ("code", UNPACK), ("code", PACKAGES), ("code", PROBE),
         ("code", TRAIN), ("code", SAMPLE), ("markdown", DONE)]


def notebook_json() -> dict:
    def cell(kind, text):
        lines = text.splitlines(keepends=True)
        if kind == "markdown":
            return {"cell_type": "markdown", "metadata": {}, "source": lines}
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}

    return {
        "cells": [cell(kind, text) for kind, text in CELLS],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> int:
    import json
    for kind, src in CELLS:
        if kind == "code":
            compile(src, "cell", "exec")
    DEFAULT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_NOTEBOOK.write_text(json.dumps(notebook_json(), indent=1) + "\n")
    print(f"wrote {DEFAULT_NOTEBOOK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
