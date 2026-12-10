"""Package the code and processed data for training on Kaggle, and write the notebook.

    python scripts/make_kaggle_bundle.py

    outputs/kaggle/floorplan-diffusion-kaggle.zip  upload as a *private* Kaggle Dataset
    notebooks/kaggle_train.ipynb                    import into a Kaggle notebook (File > Import Notebook)

Only the processed cache (index + 256 px masks, ~24 MB) goes to Kaggle, not the 5.5 GB raw
archive: training never reads the SVGs once the index exists. Rerun this script after
changing the code or rebuilding the cache, and upload a new dataset version.

The notebook runs src/models/train.py with fp16 mixed precision on one GPU, resumes from
the newest checkpoint when a previous version's output is attached, renders a sample
grid, and packs the EMA weights into trained_model.zip for local ONNX export.
Setting FLOORPLAN_SMOKE=1 runs it as a tiny CPU job (tests/test_kaggle_bundle.py).
"""

import json
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import PROCESSED_DIR  # noqa: E402

BUNDLE_ROOT = "floorplan-diffusion"
DEFAULT_ZIP = PROJECT_ROOT / "outputs" / "kaggle" / "floorplan-diffusion-kaggle.zip"
DEFAULT_TAR = PROJECT_ROOT / "outputs" / "kaggle" / "floorplan-bundle.tar.gz"
DEFAULT_NOTEBOOK = PROJECT_ROOT / "notebooks" / "kaggle_train.ipynb"

DATA_LICENSE = """\
data/processed/cubicasa5k is derived from CubiCasa5K (Kalervo et al., SCIA 2019),
https://zenodo.org/records/2613548, licensed CC BY-NC-SA 4.0: non-commercial use only,
derivatives under the same license. Keep the Kaggle dataset private, or publish it under
CC BY-NC-SA 4.0 with this attribution.
"""

INTRO = """\
# Train the floor plan diffusion model on Kaggle

This notebook trains the constraint-conditioned U-Net (`src/models/train.py`, 50,000 steps, batch 16, fp16
mixed precision) on one GPU, then packs the EMA weights for local ONNX export and the Gradio app.

**Setup (once)**
1. Kaggle → Datasets → New Dataset → upload `floorplan-diffusion-kaggle.zip`, and keep it **private**
   (CubiCasa5K-derived data, CC BY-NC-SA 4.0).
2. File → Import Notebook → this file. In the right panel: Add Input → your dataset;
   Settings → Accelerator → **GPU** (P100, or T4 x2: one GPU is used).
3. Internet is only needed if the package check below reports something missing (needs a phone-verified account).

**Run**
- Save Version → **Save & Run All (Commit)**. It runs in the background for up to 12 h and saves a checkpoint
  every 1,000 steps.
- If 50,000 steps don't fit in one session: Add Input → Notebook Output Files → this notebook's latest version, then
  Save & Run All again. It continues from the newest checkpoint.
- When it finishes, download `trained_model.zip` from the version's Output tab.
"""

CONFIG = """\
import importlib.util, os, shutil, subprocess, sys, zipfile
from pathlib import Path

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORKING = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
SMOKE = os.environ.get("FLOORPLAN_SMOKE") == "1"  # tiny CPU run, used to test this notebook

MAX_STEPS = 50_000
BATCH_CANDIDATES = [16, 12, 8, 4]  # largest one that fits in GPU memory is used; see the probe cell
GRADIENT_CHECKPOINTING = True  # the T4 (14.56 GiB) ran out of memory at batch 16 without it; costs ~30% more time per step

PROJECT = WORKING / "floorplan-diffusion"
RUN_DIR = PROJECT / "outputs" / "baseline"
"""

COPY_BUNDLE = """\
import tarfile
import tempfile

def find_bundle(root):
    # Either the dataset was unpacked by Kaggle (a floorplan-diffusion/ folder), or the zip came through as-is.
    for train_py in sorted(root.glob("**/src/models/train.py")):
        project = train_py.parents[2]
        if (project / "data" / "processed" / "cubicasa5k" / "index.csv").exists():
            return project
    for archive in sorted(root.glob("**/*.zip")):
        with zipfile.ZipFile(archive) as zf:
            if "floorplan-diffusion/src/models/train.py" in zf.namelist():
                unpacked = Path(tempfile.mkdtemp())
                zf.extractall(unpacked)
                print("unpacked", archive)
                return unpacked / "floorplan-diffusion"
    for archive in sorted(root.glob("**/*.tar.gz")):
        with tarfile.open(archive) as tf:
            if "floorplan-diffusion/src/models/train.py" in tf.getnames():
                unpacked = Path(tempfile.mkdtemp())
                tf.extractall(unpacked, filter="data")
                print("unpacked", archive)
                return unpacked / "floorplan-diffusion"
    found = sorted(str(p.relative_to(root)) for p in root.rglob("*"))[:40] if root.exists() else []
    raise FileNotFoundError(
        f"no floorplan-diffusion bundle under {root}. Add the dataset under Input, and make sure it was made from "
        f"floorplan-diffusion-kaggle.zip. Files found: {found or 'none (no dataset is attached)'}"
    )

if not PROJECT.exists():
    bundle = find_bundle(INPUT)
    shutil.copytree(bundle, PROJECT, ignore=shutil.ignore_patterns("outputs", "__pycache__"))
    print("copied", bundle, "->", PROJECT)

# Every mask in the index must be present: a partly mounted dataset would otherwise fail later, in training.
import csv
CUBICASA = PROJECT / "data" / "processed" / "cubicasa5k"
with open(CUBICASA / "index.csv") as f:
    index_rows = list(csv.DictReader(f))
missing = [r["mask"] for r in index_rows if not (CUBICASA / r["mask"]).exists()]
if missing:
    raise RuntimeError(f"{len(missing)} of {len(index_rows)} masks did not mount, e.g. {missing[:3]}. "
                       "The dataset is incomplete on Kaggle: attach the single-file archive instead.")
print(f"all {len(index_rows)} masks present")
"""

PACKAGES = """\
required = {"diffusers": "diffusers==0.41.0", "accelerate": "accelerate==1.15.0", "cv2": "opencv-python-headless",
            "bs4": "beautifulsoup4", "lxml": "lxml", "pandas": "pandas", "safetensors": "safetensors"}
missing = [spec for module, spec in required.items() if importlib.util.find_spec(module) is None]
if missing:
    print("installing", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

import torch, diffusers, accelerate
print(f"torch {torch.__version__}, diffusers {diffusers.__version__}, accelerate {accelerate.__version__}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.0f} GiB")
elif not SMOKE:
    raise RuntimeError("No GPU: Settings > Accelerator > GPU")
"""

RESUME = """\
def newest_previous_run(root):
    # outputs/baseline of an attached previous version, picked by its highest checkpoint step.
    best = None
    for checkpoint in root.glob("**/outputs/baseline/checkpoint-*"):
        step = int(checkpoint.name.split("-")[1])
        if best is None or step > best[0]:
            best = (step, checkpoint.parent)
    return best

if not RUN_DIR.exists():
    previous = newest_previous_run(INPUT)
    if previous:
        print(f"resuming from step {previous[0]} of {previous[1]}")
        shutil.copytree(previous[1], RUN_DIR)
resume = any(RUN_DIR.glob("checkpoint-*"))
"""

PROBE = """\
import json
PROBE_CODE = '''
import sys, torch, torch.nn.functional as F
from src.models.unet import FloorPlanUNet
from src.models.train import make_noise_scheduler

batch = int(sys.argv[1])
device = "cuda" if torch.cuda.is_available() else "cpu"
model = FloorPlanUNet().to(device).train()
model.unet.enable_gradient_checkpointing()  # same setting as train.py --gradient-checkpointing
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scheduler = make_noise_scheduler()
x0 = torch.rand(batch, 3, 256, 256, device=device) * 2 - 1
constraints = torch.tensor([[0.5, 8.0]] * batch, device=device)
for _ in range(3):  # a few full steps: the backward pass and optimizer state count toward memory
    noise = torch.randn_like(x0)
    t = torch.randint(0, 1000, (batch,), device=device)
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
        pred = model(scheduler.add_noise(x0, noise, t), t, constraints)
    F.mse_loss(pred.float(), noise).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
if device == "cuda":
    torch.cuda.synchronize()
    print(f"batch {batch}: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
else:
    print(f"batch {batch}: ran on cpu")
'''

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

TRAIN = """\
args = [sys.executable, "-m", "src.models.train", "--output-dir", str(RUN_DIR)]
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
env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}  # less memory fragmentation
with subprocess.Popen(args, cwd=PROJECT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
    for line in proc.stdout:
        log_lines.append(line)
        if "Warning" not in line:
            print(line, end="", flush=True)
if proc.returncode:
    tail = "".join(log_lines[-60:])  # the error is at the end of the log, and this cell shows it
    raise RuntimeError(f"training exited with code {proc.returncode}. Last lines of the log:\\n{tail}")
"""

SAMPLE = """\
grid = RUN_DIR / "samples" / "grid_kaggle.png"
generate = [sys.executable, "-m", "src.models.generate", "--run-dir", str(RUN_DIR), "--out", str(grid)]
if SMOKE:
    generate += ["--steps", "2", "--cpu"]
# Captured and printed: notebooks don't show output a child process writes directly.
result = subprocess.run(generate, cwd=PROJECT, capture_output=True, text=True)
print(result.stdout)
if result.returncode:
    raise RuntimeError(f"sampling failed:\\n{result.stderr[-2000:]}")
try:
    from IPython.display import Image, display
    display(Image(str(grid)))
except ImportError:
    print("grid:", grid)
"""

PACKAGE = """\
result = WORKING / "trained_model.zip"
with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as zf:
    for name in ("final/model_ema.pt", "model_config.json", "train_log.csv", "config.json", "samples/grid_kaggle.png"):
        zf.write(RUN_DIR / name, f"baseline/{name}")
print(f"{result} ({result.stat().st_size / 1e6:.0f} MB): download it from the Output tab")
"""

OUTRO = """\
**Back on your machine**

```bash
cd ~/floorplan-diffusion && unzip ~/Downloads/trained_model.zip -d outputs/
.venv/bin/python -m src.models.export_onnx --benchmark   # FP16 ONNX, ~14 s per plan on the M2 GPU
.venv/bin/python app.py
```
"""

CELLS = [("markdown", INTRO), ("code", CONFIG), ("code", COPY_BUNDLE), ("code", PACKAGES), ("code", RESUME), ("code", PROBE),
         ("code", TRAIN), ("code", SAMPLE), ("code", PACKAGE), ("markdown", OUTRO)]


def notebook_json() -> dict:
    def cell(kind, text):
        lines = text.splitlines(keepends=True)
        if kind == "markdown":
            return {"cell_type": "markdown", "metadata": {}, "source": lines}
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}

    return {
        "cells": [cell(kind, text) for kind, text in CELLS],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def make_bundle(out_zip: Path = DEFAULT_ZIP, processed_dir: Path = PROCESSED_DIR, project_root: Path = PROJECT_ROOT) -> Path:
    """Zip src/ (Python files), requirements.txt and the processed cache under floorplan-diffusion/."""
    if not (processed_dir / "index.csv").exists():
        raise FileNotFoundError(f"no index in {processed_dir}; build it with: python -m src.data.dataset")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((project_root / "src").rglob("*.py")):
            zf.write(path, f"{BUNDLE_ROOT}/{path.relative_to(project_root).as_posix()}")
        zf.write(project_root / "requirements.txt", f"{BUNDLE_ROOT}/requirements.txt")
        zf.writestr(f"{BUNDLE_ROOT}/DATA_LICENSE.txt", DATA_LICENSE)
        for path in sorted(p for p in processed_dir.rglob("*") if p.is_file() and not p.name.endswith(".tmp")):
            zf.write(path, f"{BUNDLE_ROOT}/data/processed/cubicasa5k/{path.relative_to(processed_dir).as_posix()}")
    return out_zip


def make_tar(zip_path: Path = DEFAULT_ZIP, out_tar: Path = DEFAULT_TAR) -> Path:
    """The same files as one .tar.gz: Kaggle mounts 6,114 small files unreliably, one archive is a single file."""
    import io
    import tarfile
    import time
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf, tarfile.open(out_tar, "w:gz") as tf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            data = zf.read(info)
            member = tarfile.TarInfo(info.filename)
            member.size = len(data)
            member.mtime = int(time.time())
            tf.addfile(member, io.BytesIO(data))
    return out_tar


def main() -> int:
    bundle = make_bundle()
    tar_bundle = make_tar(bundle)
    print(f"wrote {tar_bundle} ({tar_bundle.stat().st_size / 1e6:.1f} MB, one file)")
    DEFAULT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_NOTEBOOK.write_text(json.dumps(notebook_json(), indent=1) + "\n")
    with zipfile.ZipFile(bundle) as zf:
        n = len(zf.namelist())
    print(f"wrote {bundle} ({bundle.stat().st_size / 1e6:.0f} MB, {n} files)")
    print(f"wrote {DEFAULT_NOTEBOOK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
