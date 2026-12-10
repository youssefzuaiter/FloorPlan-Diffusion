"""Train the constraint-conditioned floor plan diffusion model (DDPM, noise prediction).

    python -m src.models.train                      # 50,000 steps, batch 16, checkpoint every 1,000
    python -m src.models.train --resume             # continue from the latest checkpoint
    python -m src.models.train --max-steps 20 --checkpoint-every 10 --output-dir outputs/smoke
    python -m src.models.train --output-dir outputs/finetune --init-from outputs/baseline/final/model_ema.pt \
        --time-conditioning --lr-schedule cosine --max-steps 10000 --warmup-steps 200   # fine-tune an earlier run

Each step takes a batch of masks x0 in {-1, 1}, draws timesteps t ~ U{0, ..., 999} and
Gaussian noise eps, forms x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps with the DDPM
scheduler, predicts eps with the U-Net (conditioned on [area, room_count] through the
bottleneck cross-attention), and minimizes MSE(eps_hat, eps) with AdamW.

Written to --output-dir (default outputs/baseline):
    config.json          the run's arguments
    model_config.json    architecture, area normalization bounds and scale, read by generate.py
    train_log.csv        step, loss (mean since the last log line), lr, seconds per step
    checkpoint-<step>/   full training state (model, EMA, optimizer, LR schedule, RNG),
                         every --checkpoint-every steps; the newest --keep-checkpoints are kept
    final/               model.pt and model_ema.pt after the last step
"""

import argparse
import csv
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import DDPMScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import EMAModel
from torch.utils.data import DataLoader

from src.data.dataset import PROCESSED_DIR, CubiCasaDataset
from src.data.download_cubicasa import DATASET_DIR, PROJECT_ROOT
from src.data.svg_parser import CM_PER_PX, IMAGE_SIZE
from src.models.unet import BLOCK_OUT_CHANNELS, TIME_CONDITIONING_PREFIXES, FloorPlanUNet

NUM_TRAIN_TIMESTEPS = 1000


def make_noise_scheduler() -> DDPMScheduler:
    # Cosine schedule: the linear one destroys low-resolution images too early, leaving
    # many timesteps with almost nothing to learn (Nichol & Dhariwal, 2021).
    return DDPMScheduler(
        num_train_timesteps=NUM_TRAIN_TIMESTEPS, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon"
    )


def checkpoint_step(path: Path) -> int:
    return int(path.name.removeprefix("checkpoint-"))


def list_checkpoints(output_dir: Path) -> list[Path]:
    return sorted(output_dir.glob("checkpoint-[0-9]*"), key=checkpoint_step)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "baseline")
    p.add_argument("--max-steps", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--cond-drop-prob", type=float, default=0.1,
                   help="probability that a sample's whole constraint vector is replaced by the learned null "
                        "tokens, which trains the unconditional prediction CFG needs; 0 disables")
    p.add_argument("--ema-decay", type=float, default=0.9999)
    p.add_argument("--checkpoint-every", type=int, default=1000)
    p.add_argument("--keep-checkpoints", type=int, default=3)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mixed-precision", choices=("no", "fp16", "bf16"), default="no")
    p.add_argument("--gradient-checkpointing", action="store_true", help="trade compute for activation memory")
    p.add_argument("--block-out-channels", type=int, nargs="+", default=list(BLOCK_OUT_CHANNELS))
    p.add_argument("--time-conditioning", action="store_true",
                   help="also feed the constraint tokens into the timestep embedding (reaches every residual block)")
    p.add_argument("--init-from", type=Path,
                   help="start a new run from these weights (final/model_ema.pt of an earlier run) instead of random "
                        "initialization; layers the weights lack, such as the time-conditioning path, start at zero output")
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                   help="constant after warmup (default), or cosine decay to 0 at --max-steps")
    p.add_argument("--new-lr-mult", type=float, default=10.0,
                   help="learning-rate multiplier for the time-conditioning layers, which start from zero")
    p.add_argument("--cpu", action="store_true", help="force CPU even if a GPU / MPS is available")
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in --output-dir")
    return p.parse_args(argv)


def load_init_weights(model: FloorPlanUNet, path: Path) -> None:
    """Load final/model*.pt into a fresh model; only the time-conditioning layers may be missing."""
    missing, unexpected = model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
    if unexpected or any(not k.startswith(TIME_CONDITIONING_PREFIXES) for k in missing):
        raise SystemExit(f"{path} does not fit this model: missing {missing[:3]}, unexpected {unexpected[:3]}")
    model.zero_init_time_conditioning()


def save_checkpoint(accelerator: Accelerator, output_dir: Path, step: int, keep: int) -> Path:
    """Save the full training state, written to a temp dir first so a crash never leaves a half checkpoint."""
    final, tmp = output_dir / f"checkpoint-{step}", output_dir / f".checkpoint-{step}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    accelerator.save_state(str(tmp))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    for old in list_checkpoints(output_dir)[:-keep]:
        shutil.rmtree(old)
    return final


def train(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    accelerator = Accelerator(mixed_precision=args.mixed_precision, cpu=args.cpu)
    set_seed(args.seed)

    checkpoints = list_checkpoints(args.output_dir)
    if checkpoints and not args.resume:
        raise SystemExit(f"{args.output_dir} already has checkpoints; pass --resume or use another --output-dir")
    start_step = checkpoint_step(checkpoints[-1]) if args.resume and checkpoints else 0
    (args.output_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")

    dataset = CubiCasaDataset("train", args.processed_dir, args.dataset_dir)
    # What generate.py needs to rebuild the model and encode constraints exactly as in training.
    model_config = {
        "block_out_channels": list(args.block_out_channels),
        "area_bounds_m2": [dataset.area_bounds.low, dataset.area_bounds.high],
        "cm_per_px": CM_PER_PX,
        "image_size": IMAGE_SIZE,
        "time_conditioning": args.time_conditioning,
    }
    (args.output_dir / "model_config.json").write_text(json.dumps(model_config, indent=2) + "\n")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        # A different shuffle order after a resume instead of replaying the first epoch.
        generator=torch.Generator().manual_seed(args.seed + start_step),
    )

    model = FloorPlanUNet(tuple(args.block_out_channels), args.time_conditioning)
    if args.init_from and not start_step:  # a resumed run restores its own weights from the checkpoint
        load_init_weights(model, args.init_from)
        print(f"initialized from {args.init_from}", flush=True)
    if args.gradient_checkpointing:
        model.unet.enable_gradient_checkpointing()
    new_params = [p for n, p in model.named_parameters() if n.startswith(TIME_CONDITIONING_PREFIXES)]
    if new_params and args.new_lr_mult != 1:
        new_ids = {id(p) for p in new_params}
        groups = [{"params": [p for p in model.parameters() if id(p) not in new_ids]},
                  {"params": new_params, "lr": args.lr * args.new_lr_mult}]
    else:
        groups = model.parameters()
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    if args.lr_schedule == "cosine":
        lr_scheduler = get_scheduler("cosine", optimizer, num_warmup_steps=args.warmup_steps,
                                     num_training_steps=args.max_steps)
    else:
        lr_scheduler = get_scheduler("constant_with_warmup", optimizer, num_warmup_steps=args.warmup_steps)
    noise_scheduler = make_noise_scheduler()

    model, optimizer, loader, lr_scheduler = accelerator.prepare(model, optimizer, loader, lr_scheduler)
    ema = EMAModel(accelerator.unwrap_model(model).parameters(), decay=args.ema_decay, use_ema_warmup=True, power=0.75)
    ema.to(accelerator.device)
    accelerator.register_for_checkpointing(ema)
    if start_step:
        accelerator.load_state(str(args.output_dir / f"checkpoint-{start_step}"))
        ema.to(accelerator.device)  # load_state puts the EMA weights back on the CPU
        print(f"resumed from checkpoint-{start_step}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"training on {accelerator.device} | {len(dataset)} floors | {n_params / 1e6:.1f}M parameters | "
          f"steps {start_step} -> {args.max_steps}, batch {args.batch_size}")

    # On resume, drop log rows written after the checkpoint: those steps run again.
    log_path = args.output_dir / "train_log.csv"
    kept = []
    if start_step and log_path.exists():
        with open(log_path, newline="") as f:
            kept = [row for row in csv.reader(f)][1:]
        kept = [row for row in kept if int(row[0]) <= start_step]
    log_file = open(log_path, "w", newline="")
    log = csv.writer(log_file)
    log.writerows([["step", "loss", "lr", "sec_per_step"], *kept])

    batches = itertools.chain.from_iterable(itertools.repeat(loader))  # endless, reshuffled each epoch
    model.train()
    step, window_loss, window_steps, window_start = start_step, 0.0, 0, time.monotonic()
    stop_file = args.output_dir / "STOP"  # create this file to stop at the next step, with a checkpoint saved
    stopped = False
    while step < args.max_steps:
        batch = next(batches)
        x0 = batch["mask"] * 2 - 1  # {0, 1} -> {-1, 1}
        noise = torch.randn_like(x0)
        timesteps = torch.randint(0, NUM_TRAIN_TIMESTEPS, (x0.shape[0],), device=x0.device)
        noisy = noise_scheduler.add_noise(x0, noise, timesteps)
        # Classifier-free guidance dropout: for ~10% of samples both constraint tokens
        # become the learned null tokens, the same input generate.py uses for its
        # unconditional pass.
        drop = (torch.rand(x0.shape[0], 1, device=x0.device) < args.cond_drop_prob).expand(-1, 2)

        with accelerator.autocast():
            pred = model(noisy, timesteps, batch["constraints"], drop)
        loss = F.mse_loss(pred.float(), noise.float())
        loss_value = loss.item()
        if not torch.isfinite(loss):  # stop before a bad step reaches the weights
            raise FloatingPointError(f"loss is {loss_value} at step {step + 1}; resume from the last checkpoint")

        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        ema.step(accelerator.unwrap_model(model).parameters())
        step += 1

        window_loss += loss_value
        window_steps += 1
        if step % args.log_every == 0 or step == args.max_steps:
            sec = (time.monotonic() - window_start) / window_steps
            lr = lr_scheduler.get_last_lr()[0]
            log.writerow([step, f"{window_loss / window_steps:.6f}", f"{lr:.3g}", f"{sec:.3f}"])
            log_file.flush()
            eta_h = (args.max_steps - step) * sec / 3600
            print(f"step {step:>6}  loss {window_loss / window_steps:.4f}  lr {lr:.2e}  {sec:.2f} s/step  eta {eta_h:.1f} h", flush=True)
            window_loss, window_steps, window_start = 0.0, 0, time.monotonic()
        if step % args.checkpoint_every == 0 or step == args.max_steps:
            path = save_checkpoint(accelerator, args.output_dir, step, args.keep_checkpoints)
            print(f"saved {path.name}", flush=True)
            window_start = time.monotonic()  # keep checkpoint time out of the s/step figure
        if stop_file.exists():
            if not (args.output_dir / f"checkpoint-{step}").exists():
                path = save_checkpoint(accelerator, args.output_dir, step, args.keep_checkpoints)
                print(f"saved {path.name}", flush=True)
            stop_file.unlink()
            stopped = True
            print(f"stop requested: stopped at step {step}; resume by running again", flush=True)
            break
    log_file.close()
    if stopped:
        return args.output_dir  # a stopped run has no final model: it isn't finished

    final = args.output_dir / "final"
    final.mkdir(exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)
    torch.save(unwrapped.state_dict(), final / "model.pt")
    ema.store(unwrapped.parameters())
    ema.copy_to(unwrapped.parameters())
    torch.save(unwrapped.state_dict(), final / "model_ema.pt")
    ema.restore(unwrapped.parameters())
    print(f"done: {final}")
    return final


def main(argv=None) -> int:
    train(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
