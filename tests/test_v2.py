"""v2 checks that need no GPU: the data, the evaluator in both directions, and determinism."""

import numpy as np
import torch

from src.v2.data import GROUPS
from src.v2.dataset import COORD_SCALE, FloorDataset, encode, load_floors, symmetry
from src.v2.model import CornerDenoiser, ModelConfig
from src.v2.train import diffusion_loss, make_scheduler
from src.v2.sample import X0_RANGE, RoomProgramSampler, evaluate_layout, generate, reproduction_iou


def test_real_floors_are_accepted():
    for fl in load_floors(split="val")[:50]:
        m = evaluate_layout([np.array(r["corners"]) for r in fl["rooms"]], fl["area_m2"], len(fl["rooms"]))
        assert m["small_corrections"] and m["rooms_exact"] and m["area_err_pct"] < 0.1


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


def test_all_real_corners_fit_the_sampler_range():
    assert max(np.abs(np.array(r["corners"])).max() for f in load_floors() for r in f["rooms"]) / COORD_SCALE <= X0_RANGE


def test_untrained_model_stays_on_the_canvas():
    torch.manual_seed(0)
    model = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=2)).eval()
    torch.nn.init.normal_(model.out.weight)
    out = generate(model, load_floors(split="val")[:3], steps=10, seed=0)
    assert max(np.abs(r).max() for fl in out for r in fl) <= X0_RANGE * COORD_SCALE + 1e-3


def test_padding_does_not_change_a_floor():
    """A floor gives the same prediction alone and in a batch with a much bigger floor."""
    torch.manual_seed(0)
    model = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=2)).eval()
    torch.nn.init.normal_(model.out.weight)
    floors = sorted(load_floors(split="val"), key=lambda f: len(f["rooms"]))
    items = [encode(floors[5]), encode(floors[-1])]
    b = {k: torch.stack([i[k] for i in items]) for k in items[0]}
    x, t = torch.randn_like(b["corners"]) * b["valid"][..., None], torch.tensor([500, 500])
    both, alone = model(x, t, b), model(x[:1], t[:1], {k: v[:1] for k, v in b.items()})
    assert torch.allclose(both[0], alone[0], atol=1e-5)


def test_validation_is_repeatable_and_leaves_training_noise_alone():
    model = CornerDenoiser(ModelConfig(dim=32, layers=2, heads=2)).eval()
    b = {k: v[None] for k, v in encode(load_floors(split="val")[0]).items()}
    val = lambda: diffusion_loss(model, make_scheduler(), b, "cpu", 0.0, torch.Generator().manual_seed(0)).item()
    torch.manual_seed(5)
    expected = [torch.rand(1).item() for _ in range(3)]
    torch.manual_seed(5)
    got, losses = [], []
    for _ in range(3):
        losses.append(val())
        got.append(torch.rand(1).item())
    assert got == expected and len(set(losses)) == 1


def test_floating_rooms_are_rejected():
    together, apart = [_rect(0), _rect(4)], [_rect(0), _rect(8)]              # 4 m of empty space between them
    assert evaluate_layout(together, 32.0, 2)["accepted"]
    m = evaluate_layout(apart, 32.0, 2)
    assert m["small_corrections"] and m["detached_rooms"] == 2 and not m["accepted"]


def test_most_real_floors_fit_in_every_size_group():
    for lo, hi in ((2, 5), (6, 8), (9, 11), (12, 32)):
        floors = [f for f in load_floors(split="val") if lo <= len(f["rooms"]) <= hi][:60]
        ok = [evaluate_layout([np.array(r["corners"]) for r in f["rooms"]], f["area_m2"], len(f["rooms"]))["accepted"]
              for f in floors]
        assert np.mean(ok) >= 0.8, (lo, hi, np.mean(ok))


def test_every_validation_request_gets_a_room_program():
    sampler = RoomProgramSampler(load_floors(split="train"), seed=0)
    for f in load_floors(split="val"):
        prog = sampler.sample(f["area_m2"], len(f["rooms"]))
        assert len(prog["rooms"]) == len(f["rooms"])
        assert np.isclose(sum(r["area_m2"] for r in prog["rooms"]), f["area_m2"])


def test_bigger_homes_get_a_kitchen_bath_and_bedroom():
    sampler = RoomProgramSampler(load_floors(split="train"), seed=0)
    need = {GROUPS.index(g) for g in ("kitchen", "bath", "bedroom")}
    for f in load_floors(split="val"):
        if len(f["rooms"]) >= 5 and f["area_m2"] / len(f["rooms"]) >= 6.5:  # smaller ones may be studios
            assert need <= {r["group"] for r in sampler.sample(f["area_m2"], len(f["rooms"]))["rooms"]}
