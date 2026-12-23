"""v2 checks that need no GPU: the data, the evaluator in both directions, and determinism."""

import numpy as np
import torch

from src.v2.dataset import FloorDataset, encode, load_floors, symmetry
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.sample import RoomProgramSampler, evaluate_layout, generate, reproduction_iou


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


def _rect(x, w=4.0, h=4.0):
    return np.array([[x, 0], [x + w, 0], [x + w, h], [x, h]], float)


def test_overlap_counts_as_a_correction():
    assert evaluate_layout([_rect(0), _rect(4)], 32.0, 2)["accepted"]
    assert evaluate_layout([_rect(0), _rect(3.8)], 32.0, 2)["accepted"]       # 2.5 % overlap: small, allowed
    m = evaluate_layout([_rect(0), _rect(3.2)], 32.0, 2)                      # 10 % overlap
    assert np.isclose(m["overlap_m2"], 3.2) and not m["accepted"]


def test_self_crossing_room_counts_as_a_correction():
    bowtie = np.array([[4, 0], [8, 4], [8, 0], [4, 4]], float)
    m = evaluate_layout([_rect(0), bowtie], 32.0, 2)
    assert m["repair_change_m2"] > 0 and not m["accepted"]


def test_reproduction_iou():
    a = [_rect(0), _rect(4)]
    assert np.isclose(reproduction_iou(a, a), 1.0)
    assert np.isclose(reproduction_iou([_rect(2), _rect(6)], a), 1 / 3)       # shifted by half a room
    assert reproduction_iou([a[1], a[0]], a) < 0.01                           # right shapes, wrong rooms
