"""v2 training: DDPM on room corners (epsilon prediction, cosine schedule), EMA, CFG dropout.

Rules carried over from v1 (docs/v1_review_and_v2_plan.md, C12):
- the git commit is logged in run.json;
- checkpoints are never overwritten: step_XXXXXX.pt plus latest.pt (written to a temp file, then renamed);
- the log is JSON lines, flushed and fsynced; a torn last line is dropped on resume;
- a STOP file in the run directory stops training cleanly after the next checkpoint;
- validation loss and constraint metrics (polygon area and room count, see sample.py) are logged during training.

Usage:
  python -m src.v2.train --run runs/v2_pilot --steps 20000                # from scratch or resume
  python -m src.v2.train --run runs/overfit --overfit 100 --steps 3000   # gate G3: overfit 100 floors
  python -m src.v2.train --run runs/keep --init step.pt --outline --keep 0.7   # draw rooms around rooms that stay
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler
from torch.utils.data import DataLoader, Subset

from src.v2.dataset import FloorDataset
from src.v2.model import CornerDenoiser, ModelConfig, count_params


def git_commit() -> str:
    if os.environ.get("GIT_COMMIT"):  # set by the Colab notebook from the bundle's COMMIT file
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def make_scheduler() -> DDPMScheduler:
    return DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon",
                         clip_sample=False)


def append_log(path: Path, record: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def repair_log(path: Path) -> None:
    """Drop a torn or null-byte last line left by a crash."""
    if not path.exists():
        return
    good = []
    for line in path.read_bytes().split(b"\n"):
        line = line.replace(b"\x00", b"").strip()
        if not line:
            continue
        try:
            json.loads(line)
            good.append(line)
        except json.JSONDecodeError:
            pass
    path.write_bytes(b"\n".join(good) + (b"\n" if good else b""))


def save_ckpt(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def keep_some(valid: torch.Tensor, room_idx: torch.Tensor, share: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """Which corners belong to rooms that are given finished: in `share` of the homes, 1 to all but one of the rooms."""
    B, R = len(valid), int(room_idx.max()) + 1
    real = torch.zeros(B, R, dtype=torch.bool).scatter_reduce(1, room_idx, valid, "amax")
    n = real.sum(1)
    order = torch.rand(B, R, generator=gen).masked_fill(~real, 2.0).argsort(1).argsort(1)  # a random rank for every room
    k = 1 + (torch.rand(B, generator=gen) * (n - 1)).long().clamp(max=(n - 2).clamp(min=0))
    k = torch.where((n > 1) & (torch.rand(B, generator=gen) < share), k, 0)
    return (order < k[:, None]).gather(1, room_idx) & valid


def diffusion_loss(model, sched, batch, device, cond_drop: float, gen: torch.Generator | None = None,
                   outline_drop: float = 0.0, keep: float = 0.0) -> torch.Tensor:
    """gen: a CPU generator for repeatable validation noise. It leaves the global random state, which drives training,
    alone: reseeding that at every evaluation would make training replay the same noise and batches."""
    x0 = batch["corners"].to(device)
    valid = batch["valid"].to(device)
    b = {k: v.to(device) for k, v in batch.items()}
    if gen is None:
        noise = torch.randn_like(x0)
        t = torch.randint(0, sched.config.num_train_timesteps, (x0.shape[0],), device=device)
    else:
        noise = torch.randn(x0.shape, generator=gen).to(device)
        t = torch.randint(0, sched.config.num_train_timesteps, (x0.shape[0],), generator=gen).to(device)
    xt = sched.add_noise(x0, noise, t)
    xt = torch.where(valid[..., None], xt, torch.zeros_like(xt))
    drop = torch.rand(x0.shape[0], device=device) < cond_drop if cond_drop > 0 else None
    if outline_drop > 0:  # some homes are drawn without their outline, so the model can still do both
        b["outline_valid"] = b["outline_valid"] & (torch.rand(x0.shape[0], device=device) >= outline_drop)[:, None]
    if keep > 0:  # kept rooms are shown as they are, and only the other rooms count
        b["kept"] = keep_some(batch["valid"].cpu(), batch["room_idx"].cpu(), keep, gen).to(device)
        xt, valid = torch.where(b["kept"][..., None], x0, xt), valid & ~b["kept"]
    pred = model(xt, t, b, drop)
    err = ((pred - noise) ** 2).sum(-1)
    return (err * valid).sum() / valid.sum()


def ema_decay(step: int, target: float) -> float:
    """Averaging window that grows with training: a fixed 0.999 leaves early weights in the average of short runs."""
    return min(target, (1 + step) / (10 + step))


@torch.no_grad()
def ema_update(ema, model, decay: float) -> None:
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/processed/v2/floors.jsonl"))
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--until", type=int, help="pause at this step, to check the model; run again without it to go on to --steps")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--overfit", type=int, default=0, help="train on the first N training floors only (gate G3)")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outline", action="store_true", help="give the model the building's outline (src/v2/outline.py)")
    ap.add_argument("--outline_drop", type=float, default=0.2, help="share of homes drawn without their outline")
    ap.add_argument("--keep", type=float, default=0.0, help="share of homes in which some rooms are given finished")
    ap.add_argument("--stretch", type=float, default=0.0, help="make training homes up to this share longer or wider at random (against memorizing)")
    ap.add_argument("--rooms", type=int, default=0, help="only homes with an outline and up to this many rooms (quick trials)")
    ap.add_argument("--init", type=Path, help="start from the weights of this checkpoint; new parts start fresh")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    log = run / "log.jsonl"
    repair_log(log)

    train_ds = FloorDataset("train", args.data, augment=args.overfit == 0, seed=args.seed, outlines=args.outline, stretch=args.stretch)
    if args.rooms:
        train_ds.floors = [f for f in train_ds.floors if f.get("outline") and len(f["rooms"]) <= args.rooms]
    if args.overfit:
        train_ds = Subset(train_ds, list(range(args.overfit)) * max(1, args.batch // args.overfit))  # fill the batch
    val_ds = FloorDataset("val", args.data, outlines=args.outline) if not args.overfit else train_ds
    if args.rooms and not args.overfit:
        val_ds.floors = [f for f in val_ds.floors if f.get("outline") and len(f["rooms"]) <= args.rooms]
    val_fixed = Subset(val_ds, range(min(256, len(val_ds))))
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=len(train_ds) >= args.batch,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_fixed, batch_size=args.batch)

    cfg = ModelConfig(dim=args.dim, layers=args.layers, heads=max(1, args.dim // 32), outline=args.outline, keep=args.keep > 0)
    if args.overfit:
        cfg.cond_drop = 0.0
    model = CornerDenoiser(cfg).to(device)
    if args.init:
        start = model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["ema"], strict=False)
        if start.unexpected_keys or any(not k.startswith(("outline_in", "kept_emb")) for k in start.missing_keys):
            raise ValueError(f"{args.init} is a different model: {start}")
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    lr_at = lambda s: args.lr * min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps)))
    sched = make_scheduler()
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    latest = run / "latest.pt"
    if latest.exists():
        st = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"]); opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"]); step = st["step"]
        torch.manual_seed(args.seed + step)  # new noise and augmentation after a resume, not a replay of the start
        if not args.overfit:
            train_ds.rng = np.random.default_rng(args.seed + step)
        print(f"resumed at step {step}", flush=True)
    else:
        (run / "run.json").write_text(json.dumps({
            "args": {k: str(v) for k, v in vars(args).items()}, "model": cfg.to_dict(),
            "params": count_params(model), "git_commit": git_commit(), "device": device,
            "train_floors": len(train_ds), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))
    print(f"device {device}, params {count_params(model):,}, train floors {len(train_ds)}", flush=True)

    def checkpoint():
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "scaler": scaler.state_dict(), "step": step, "config": cfg.to_dict()}
        save_ckpt(run / f"step_{step:06d}.pt", {"ema": state["ema"], "config": state["config"], "step": step})
        save_ckpt(latest, state)

    t0, running, end = time.monotonic(), [], min(args.steps, args.until or args.steps)
    while step < end:
        for batch in loader:
            if step >= end:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            model.train()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = diffusion_loss(model, sched, batch, device, cfg.cond_drop, outline_drop=args.outline_drop if args.outline and not args.overfit else 0.0, keep=args.keep)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema_update(ema, model, ema_decay(step, args.ema))
            running.append(loss.item())
            step += 1

            if step % args.eval_every == 0 or step == end:
                ema.eval()
                val = {}
                with torch.no_grad():
                    for name, keep in (("val_loss", 0.0), ("val_loss_kept", 1.0))[: 2 if args.keep else 1]:
                        g = torch.Generator().manual_seed(0)
                        val[name] = float(np.mean([diffusion_loss(ema, sched, vb, device, 0.0, g, keep=keep).item() for vb in val_loader]))
                rec = {"step": step, "train_loss": float(np.mean(running)), **val, "lr": lr_at(step), "sec": round(time.monotonic() - t0, 1)}
                running = []
                append_log(log, rec)
                print(json.dumps(rec), flush=True)
            if step % args.ckpt_every == 0 or step == end:
                checkpoint()
                if (run / "STOP").exists():
                    print(f"STOP file found, stopped at step {step}", flush=True)
                    return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
