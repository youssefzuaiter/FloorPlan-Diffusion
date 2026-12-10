"""Embeddings for categorical constraints.

These are randomly initialized placeholders: they produce correctly shaped
tokens now and are trained jointly with the UNet in Phase 3, where they feed the
cross-attention layers as `encoder_hidden_states`.
"""

import torch
from torch import nn

from src.data.constraints import NULL_INDEX


class CategoricalEmbedding(nn.Module):
    """Learned embedding for one categorical constraint.

    Row NULL_INDEX is the "unspecified" token used for classifier-free guidance,
    so `num_categories` excludes it and the table has num_categories + 1 rows.
    """

    def __init__(self, num_categories: int, dim: int):
        super().__init__()
        self.null_index = NULL_INDEX
        self.table = nn.Embedding(num_categories + 1, dim)
        nn.init.normal_(self.table.weight, std=0.02)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """(B,) long indices -> (B, dim) embeddings."""
        return self.table(indices)
