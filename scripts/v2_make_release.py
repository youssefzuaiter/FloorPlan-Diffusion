"""Packs what a new computer needs to run the app into outputs/release (nothing is uploaded), and writes src/v2/weights.json with the size and
SHA-256 of every file. The files then go into the GitHub release named in src/v2/weights.py.

The training homes stay here: the room lists say how many rooms they have, of which kind and size, with zeros for the corners.
Usage: PYTHONPATH=. python scripts/v2_make_release.py"""

import hashlib
import json
import shutil

import torch

import app_v2
from scripts.v2_make_space import ROOT, lists_only
from src.v2 import weights
from src.v2.dataset import load_floors

OUT = ROOT / "outputs" / "release"
ABOUT = """Weights and room lists for FloorPlan-Diffusion, version 2
https://github.com/youssefzuaiter/FloorPlan-Diffusion

rooms.pt         draws a home from an area and a list of rooms
outline.pt       the same, inside the outline of a building
keep.pt          the same, around rooms that stay
room_lists.jsonl how many rooms the training homes have, of which kind and size (no drawings)

Licence: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/ (not for commercial use; share changes under the same licence).
Trained on CubiCasa5K by Ahti Kalervo, Juha Ylioinas, Markus Haikio, Antti Karhu and Juho Kannala, https://zenodo.org/record/2613548,
CC BY-NC-SA 4.0. Changed: the room lists were made from its drawings, with simpler room kinds and sizes in square metres.
The plans are first ideas made by a computer. No architect has checked them, and they are not for building.
"""

if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for name, ckpt in (("rooms.pt", app_v2.DEFAULT_CKPT), ("outline.pt", app_v2.OUTLINE_CKPT), ("keep.pt", app_v2.KEEP_CKPT)):
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        torch.save({k: st[k] for k in ("ema", "config", "step")}, OUT / name)
    (OUT / "room_lists.jsonl").write_text("".join(json.dumps(lists_only(f)) + "\n" for f in load_floors(split="train")))
    files = {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OUT.iterdir())}
    weights.FILES.write_text(json.dumps(files, indent=2) + "\n")
    (OUT / "ABOUT.txt").write_text(ABOUT)
    print(f"{OUT}: {sum(f['bytes'] for f in files.values()) / 1e6:.0f} MB"), print(json.dumps(files, indent=2))
