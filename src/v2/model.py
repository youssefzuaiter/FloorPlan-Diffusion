"""v2 denoiser: a transformer over corner tokens (one token per room corner).

Input per token: noisy corner (x, y) + embeddings of room slot, corner index, number of corners of the room,
room-type group, the room's target area, the total area and the diffusion timestep. Output: the predicted noise
for (x, y). Padded tokens are masked out of attention and out of the loss.

Area conditions (room areas and total area) are replaced by learned null embeddings with probability
`cond_drop` during training, for classifier-free guidance.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from src.v2.data import GROUPS, MAX_CORNERS, MAX_ROOMS


@dataclass
class ModelConfig:
    dim: int = 256
    layers: int = 8
    heads: int = 8
    dropout: float = 0.0
    cond_drop: float = 0.1
    n_groups: int = len(GROUPS)
    max_rooms: int = MAX_ROOMS
    max_corners: int = MAX_CORNERS
    within_room_layers: str = "alternate"  # "alternate": every other layer attends only within its room
    outline: bool = False  # the model can be given the building's outline

    def to_dict(self) -> dict:
        return asdict(self)


def sinusoidal(x: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device, dtype=torch.float32) / half)
    args = x.float()[..., None] * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FourierScalar(nn.Module):
    """A real number (log area) -> dim-d embedding."""

    def __init__(self, dim: int, n_freq: int = 16):
        super().__init__()
        self.register_buffer("freqs", 2.0 ** torch.arange(n_freq, dtype=torch.float32) * 0.5)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq + 1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x[..., None] * self.freqs
        return self.mlp(torch.cat([x[..., None], torch.sin(a), torch.cos(a)], dim=-1))


WAVES = 6


def waves(x: torch.Tensor) -> torch.Tensor:
    """Coordinates in about [-1, 1] -> themselves and their sines and cosines, from the whole canvas down to 0.8 m."""
    a = x[..., None] * math.pi * 2.0 ** torch.arange(WAVES, device=x.device, dtype=torch.float32)
    return torch.cat([x[..., None], torch.sin(a), torch.cos(a)], dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1 = nn.LayerNorm(cfg.dim)
        self.attn = nn.MultiheadAttention(cfg.dim, cfg.heads, dropout=cfg.dropout, batch_first=True)
        self.n2 = nn.LayerNorm(cfg.dim)
        self.ff = nn.Sequential(nn.Linear(cfg.dim, 4 * cfg.dim), nn.GELU(), nn.Linear(4 * cfg.dim, cfg.dim))
        self.ada = nn.Linear(cfg.dim, 4 * cfg.dim)  # timestep-dependent scale/shift (adaLN)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, h: torch.Tensor, temb: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        s1, b1, s2, b2 = self.ada(temb)[:, None].chunk(4, dim=-1)
        x = self.n1(h) * (1 + s1) + b1
        h = h + self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)[0]
        x = self.n2(h) * (1 + s2) + b2
        return h + self.ff(x)


class CornerDenoiser(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        d = cfg.dim
        self.inp = nn.Linear(2, d)
        self.room_emb = nn.Embedding(cfg.max_rooms, d)
        self.corner_emb = nn.Embedding(cfg.max_corners, d)
        self.ncorner_emb = nn.Embedding(cfg.max_corners + 1, d)
        self.group_emb = nn.Embedding(cfg.n_groups, d)
        self.room_area = FourierScalar(d)
        self.total_area = FourierScalar(d)
        self.null_room_area = nn.Parameter(torch.zeros(d))
        self.null_total_area = nn.Parameter(torch.zeros(d))
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        if cfg.outline:  # one token per outline wall: where it starts and where it ends
            self.outline_in = nn.Sequential(nn.Linear(4 * (2 * WAVES + 1), d), nn.SiLU(), nn.Linear(d, d))
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _masks(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Float attention masks (B*heads, T, T): global (all real tokens) and within-room."""
        valid = b["valid"]
        heads = self.cfg.heads
        neg = torch.finfo(torch.float32).min
        key_ok = valid[:, None, :]                                       # (B, 1, T)
        same_room = b["room_idx"][:, :, None] == b["room_idx"][:, None, :]
        eye = torch.eye(valid.shape[1], dtype=torch.bool, device=valid.device)[None]
        glob = key_ok | eye                                              # padded queries attend to themselves
        within = (key_ok & same_room) | eye
        to_f = lambda m: torch.zeros(m.shape, device=valid.device).masked_fill(~m, neg).repeat_interleave(heads, 0)
        return to_f(glob), to_f(within)

    def forward(self, x: torch.Tensor, t: torch.Tensor, b: dict[str, torch.Tensor],
                drop_cond: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, 2) noisy corners; t: (B,) timesteps; drop_cond: (B,) bool, True = use null area conditions."""
        cfg = self.cfg
        outline, on = b.get("outline"), b.get("outline_valid")
        b = {k: v for k, v in b.items() if not k.startswith("outline")}
        # Most of the R*K slots are padding: move the real corners to the front and drop the rest. Room and corner
        # identity come from embeddings, not from the position, so the result is the same and much faster.
        full_shape, valid = x.shape, b["valid"]
        n = int(valid.sum(1).max())
        keep = torch.argsort((~valid).int(), dim=1, stable=True)[:, :n]
        x = x.gather(1, keep[..., None].expand(-1, -1, 2))
        b = {k: v.gather(1, keep) if v.dim() == 2 else v for k, v in b.items()}
        ra = self.room_area(b["room_area"])
        ta = self.total_area(b["total_area"])[:, None]
        if drop_cond is not None:
            m = drop_cond[:, None, None]
            ra = torch.where(m, self.null_room_area.expand_as(ra), ra)
            ta = torch.where(m, self.null_total_area.expand_as(ta), ta)
        h = (self.inp(x) + self.room_emb(b["room_idx"]) + self.corner_emb(b["corner_idx"])
             + self.ncorner_emb(b["n_corners"]) + self.group_emb(b["group"]) + ra + ta)
        temb = self.time(sinusoidal(t, cfg.dim))
        if cfg.outline and on is not None and bool(on.any()):
            m = int(on.sum(1).max())
            start, on = outline[:, :m], on[:, :m]
            last = on.sum(1, keepdim=True) - 1
            j = torch.arange(m, device=x.device)[None].expand(on.shape)
            end = start.gather(1, torch.where(j < last, j + 1, 0)[..., None].expand(-1, -1, 2))
            h = torch.cat([h, self.outline_in(waves(torch.cat([start, end], dim=-1))) * on[..., None]], dim=1)
            # in the within-room layers the outline counts as a room of its own
            b = {"valid": torch.cat([b["valid"], on], dim=1),
                 "room_idx": torch.cat([b["room_idx"], torch.full_like(j, -1)], dim=1)}
        glob, within = self._masks(b)
        for i, blk in enumerate(self.blocks):
            use_within = cfg.within_room_layers == "alternate" and i % 2 == 1
            h = blk(h, temb, within if use_within else glob)
        out = self.out(self.out_norm(h[:, :n])) * b["valid"][:, :n, None]
        return out.new_zeros(full_shape).scatter(1, keep[..., None].expand(-1, -1, 2), out)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
