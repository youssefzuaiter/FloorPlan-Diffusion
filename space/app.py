"""The floor plan generator as a free public page on Hugging Face ("ZeroGPU": a shared graphics card, only while plans are drawn).

scripts/v2_make_space.py puts this file together with the code, the weights and the room lists. Runs on any computer too: python app.py"""

try:
    import spaces  # must come before torch
except ImportError:  # not on Hugging Face
    class spaces:
        GPU = staticmethod(lambda **_: lambda f: f)

from pathlib import Path

import torch

import app_v2
from src.v2 import page, request
from src.v2.sample import generate

app_v2.KEEP_RUNS = 300  # many people at the same time: nobody's files may disappear while they look at them
app_v2.OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "app_v2"
app_v2.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

planner = app_v2.Planner(app_v2.DEFAULT_CKPT, "cpu")
if torch.cuda.is_available():
    planner.device = "cuda"
WEIGHTS = {k: m.to(planner.device) for k, m in (("rooms", planner.model), ("outline", planner.filler), ("keep", planner.keeper)) if m is not None}


@spaces.GPU(duration=20)
def draw(which: str, programs: list[dict], seed: int) -> list:
    """Only this needs the graphics card. The weights stay where they are: only their name is sent."""
    return generate(WEIGHTS[which], programs, seed=seed, device=planner.device)


request.SIDE_BY_SIDE = False  # drawings that may not be needed would cost graphics time
request.generate = lambda model, programs, seed=0, device="cpu": draw(next(k for k, m in WEIGHTS.items() if m is model), programs, seed)
NOTE = """These plans are first ideas drawn by a computer. No architect has checked them, and they are not for building. An outline you upload is only used to draw your plans.
Trained on <a href="https://zenodo.org/record/2613548" target="_blank" rel="noopener">CubiCasa5K</a> (CC BY-NC-SA 4.0), so not for commercial use.
<a href="https://github.com/youssefzuaiter/FloorPlan-Diffusion" target="_blank" rel="noopener">Code, measurements and limits</a>"""
demo = app_v2.build_demo(planner, local=False, note=NOTE)

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(app_v2.OUTPUT_DIR)], max_file_size="10mb", ssr_mode=False, theme=page.theme(), css=page.CSS, head=page.HEAD, footer_links=[])
