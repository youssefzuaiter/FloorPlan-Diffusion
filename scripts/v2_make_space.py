"""Puts the public page together in outputs/space (nothing is uploaded): code, weights and room lists.

The training homes stay here. The app only needs how many rooms they have, of which kind and size, so the corners are replaced by zeros.
Usage: PYTHONPATH=. python scripts/v2_make_space.py
Try it: cd outputs/space && python app.py"""

import json
import shutil
from pathlib import Path

import torch

import app_v2
from src.v2.dataset import load_floors

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "space"
CODE = ("app_v2.py", "src/__init__.py", "src/data/__init__.py", "src/data/svg_parser.py", "src/utils/__init__.py", "src/utils/mesh_generator.py")


def lists_only(floor: dict) -> dict:
    """A training home without its drawing: no corners, no outline. The sizes stay exact: rounded, the same seed gives other plans."""
    rooms = [{"group": r["group"], "type": r["type"], "area_m2": r["area_m2"], "corners": [[0, 0]] * len(r["corners"])} for r in floor["rooms"]]
    return {"plan": floor["plan"], "floor": floor["floor"], "split": "train", "area_m2": floor["area_m2"], "rooms": rooms}


if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    for f in ROOT.glob("space/*"):
        (OUT / f.name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, OUT / f.name)
    for name in CODE:
        if (ROOT / name).exists():
            (OUT / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, OUT / name)
    shutil.copytree(ROOT / "src/v2", OUT / "src/v2", ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    data = OUT / app_v2.FLOORS.relative_to(ROOT)
    data.parent.mkdir(parents=True)
    data.write_text("".join(json.dumps(lists_only(f)) + "\n" for f in load_floors(split="train")))
    for ckpt in filter(Path.exists, (app_v2.DEFAULT_CKPT, app_v2.OUTLINE_CKPT, app_v2.KEEP_CKPT)):
        to = OUT / ckpt.relative_to(ROOT)
        to.parent.mkdir(parents=True)
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        torch.save({k: st[k] for k in ("ema", "config", "step")}, to)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"{OUT}: {size / 1e6:.0f} MB, {sum(f.is_file() for f in OUT.rglob('*'))} files")
