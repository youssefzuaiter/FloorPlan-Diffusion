"""Constraint-conditioned U-Net for 256x256 floor plan masks.

    input      (B, 3, 256, 256): walls, rooms, doors/windows, scaled to [-1, 1]
    down       64 -> 128 -> 256 -> 512 channels at 256 -> 128 -> 64 -> 32 px
    bottleneck 512 channels at 32x32: ResNet block, transformer block
               (self-attention -> cross-attention to the constraint tokens -> MLP), ResNet block
    up         512 -> 256 -> 128 -> 64 channels back to 256 px, with skip connections
    output     (B, 3, 256, 256): predicted noise

The bottleneck is the only place with cross-attention. The Dataset's constraint vector
[area, room_count] is turned into two 512-d tokens, one per constraint, which serve as
that cross-attention's keys and values.
"""

import math

import torch
from diffusers import UNet2DConditionModel
from torch import nn

from src.data.constraints import NULL_INDEX
from src.models.constraint_embeddings import CategoricalEmbedding

IN_CHANNELS = 3
BLOCK_OUT_CHANNELS = (64, 128, 256, 512)
LAYERS_PER_BLOCK = 2
ATTENTION_HEADS = 8
MAX_ROOM_COUNT = 64  # larger counts are clamped; the dataset's largest floors stay well below this
# Parameters that exist only with time_conditioning; weights trained without it lack exactly these.
TIME_CONDITIONING_PREFIXES = ("unet.class_embedding.", "class_norm.")


class FourierFeatures(nn.Module):
    """x in [0, 1] -> [x, sin(2^k π x), cos(2^k π x)] for k = 0..num_freqs-1.

    A plain linear layer on a scalar can only shift tokens along one direction;
    sinusoids at several frequencies let the MLP tell nearby areas apart.
    """

    def __init__(self, num_freqs: int = 8):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(num_freqs), persistent=False)
        self.out_dim = 2 * num_freqs + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x[:, None] * self.freqs
        return torch.cat([x[:, None], angles.sin(), angles.cos()], dim=1)


class ConstraintEncoder(nn.Module):
    """Constraint vector [area, room_count] (B, 2) -> cross-attention tokens (B, 2, dim).

    token 0: area (log-normalized to [0, 1]) -> Fourier features -> MLP
    token 1: room count (integer, clamped to 1..max_room_count) -> learned embedding

    `drop` (B, 2) bool replaces a constraint's token with a learned null token. Training
    with random drops (classifier-free guidance dropout) teaches the model what to do
    when a constraint is unspecified, which is also how a user leaves one blank.
    """

    def __init__(self, dim: int = BLOCK_OUT_CHANNELS[-1], max_room_count: int = MAX_ROOM_COUNT, num_freqs: int = 8):
        super().__init__()
        self.max_room_count = max_room_count
        self.area_features = FourierFeatures(num_freqs)
        self.area_mlp = nn.Sequential(
            nn.Linear(self.area_features.out_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.null_area = nn.Parameter(torch.randn(dim) * 0.02)
        self.room_count = CategoricalEmbedding(max_room_count, dim)  # row NULL_INDEX is the null token

    def forward(self, constraints: torch.Tensor, drop: torch.Tensor | None = None) -> torch.Tensor:
        area, count = constraints[:, 0], constraints[:, 1]
        area_token = self.area_mlp(self.area_features(area))
        count_index = count.round().long().clamp(1, self.max_room_count)
        if drop is not None:
            area_token = torch.where(drop[:, :1], self.null_area.to(area_token.dtype), area_token)
            count_index = torch.where(drop[:, 1], NULL_INDEX, count_index)
        return torch.stack([area_token, self.room_count(count_index)], dim=1)


def build_unet(
    block_out_channels: tuple[int, ...] = BLOCK_OUT_CHANNELS, time_conditioning: bool = False
) -> UNet2DConditionModel:
    """Diffusers U-Net whose only cross-attention is in the bottleneck (mid) block.

    time_conditioning also projects the two constraint tokens into the timestep embedding, which
    every residual block adds to its features, so the constraints reach all resolutions and noise
    levels and not only the bottleneck.
    """
    n = len(block_out_channels)
    extra = {}
    if time_conditioning:
        extra = dict(class_embed_type="projection", projection_class_embeddings_input_dim=2 * block_out_channels[-1])
    return UNet2DConditionModel(
        sample_size=256,
        in_channels=IN_CHANNELS,
        out_channels=IN_CHANNELS,
        down_block_types=("DownBlock2D",) * n,
        up_block_types=("UpBlock2D",) * n,
        mid_block_type="UNetMidBlock2DCrossAttn",
        block_out_channels=tuple(block_out_channels),
        layers_per_block=LAYERS_PER_BLOCK,
        cross_attention_dim=block_out_channels[-1],
        # In UNet2DConditionModel `attention_head_dim` is passed on as the number of
        # heads (a known naming quirk), so this gives 8 heads of 512 / 8 = 64 dims.
        attention_head_dim=ATTENTION_HEADS,
        norm_num_groups=min(32, block_out_channels[0]),
        **extra,
    )


class FloorPlanUNet(nn.Module):
    """U-Net + constraint encoder: predicts the noise in x_t given t and the constraints."""

    def __init__(self, block_out_channels: tuple[int, ...] = BLOCK_OUT_CHANNELS, time_conditioning: bool = False):
        super().__init__()
        self.time_conditioning = time_conditioning
        self.unet = build_unet(block_out_channels, time_conditioning)
        self.constraint_encoder = ConstraintEncoder(dim=block_out_channels[-1])
        # The tokens are small numbers (embeddings start at std 0.02); normalizing gives the time-embedding
        # projection an input on a usable scale, whatever scale the tokens have learned.
        self.class_norm = nn.LayerNorm(2 * block_out_channels[-1]) if time_conditioning else None

    def zero_init_time_conditioning(self) -> None:
        """Make the time-embedding path add exactly 0, so weights trained without it still give the same output."""
        if self.time_conditioning:
            nn.init.zeros_(self.unet.class_embedding.linear_2.weight)
            nn.init.zeros_(self.unet.class_embedding.linear_2.bias)

    def forward(
        self,
        sample: torch.Tensor,
        timesteps: torch.Tensor,
        constraints: torch.Tensor,
        drop: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """sample (B, 3, H, W), timesteps (B,), constraints (B, 2) -> predicted noise (B, 3, H, W)."""
        context = self.constraint_encoder(constraints, drop)
        class_labels = self.class_norm(context.flatten(1)).to(sample.dtype) if self.time_conditioning else None
        return self.unet(
            sample, timesteps, encoder_hidden_states=context.to(sample.dtype), class_labels=class_labels
        ).sample
