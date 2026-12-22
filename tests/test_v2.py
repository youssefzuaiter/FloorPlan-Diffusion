"""v2 checks that need no GPU: the data, the evaluator in both directions, and determinism."""

import numpy as np
import torch

from src.v2.dataset import FloorDataset, encode, load_floors, symmetry
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.sample import RoomProgramSampler, evaluate_layout, generate


def test_real_floors_are_accepted():
    for fl in load_floors(split="val")[:50]:
        m = evaluate_layout([np.array(r["corners"]) for r in fl["rooms"]], fl["area_m2"], len(fl["rooms"]))
        assert m["accepted"] and m["rooms_exact"] and m["area_err_pct"] < 0.1


def test_noise_is_rejected():
    rng = np.random.default_rng(0)
    for fl in load_floors(split="val")[:20]:
        rooms = [rng.normal(0, 5, (len(r["corners"]), 2)) for r in fl["rooms"]]
        assert not evaluate_layout(rooms, fl["area_m2"], len(fl["rooms"]))["accepted"]


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def test_symmetries_keep_area():
    p0 = np.array(load_floors(split="val")[0]["rooms"][0]["corners"])
    for k in range(8):
        assert np.isclose(_area(symmetry(p0, k)), _area(p0))


def test_same_seed_same_layout():
    torch.manual_seed(0)
    model = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=2)).eval()
    sampler = RoomProgramSampler(load_floors(split="train"), seed=1)
    prog = [sampler.sample(70.0, 6)]
    a = generate(model, prog, steps=5, seed=3)
    b = generate(model, prog, steps=5, seed=3)
    assert all(np.allclose(x, y) for x, y in zip(a[0], b[0]))


def test_dataset_shapes():
    item = FloorDataset("val")[0]
    assert item["corners"].shape == (512, 2) and item["valid"].sum() > 0
