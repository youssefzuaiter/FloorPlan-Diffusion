"""Constraint encoding: area normalization and the null index for categorical tokens."""

import math
from dataclasses import dataclass

import numpy as np

# Index 0 of every categorical embedding is reserved for the "unspecified" token used
# by classifier-free guidance (the condition is dropped during training and at
# inference when the user leaves the field blank).
NULL_INDEX = 0


@dataclass(frozen=True)
class AreaBounds:
    """Area range that maps to [0, 1]. Any unit works if values use the same unit."""

    low: float
    high: float

    def __post_init__(self):
        if not 0 < self.low < self.high:
            raise ValueError(f"need 0 < low < high, got {self.low}, {self.high}")

    @classmethod
    def from_values(cls, areas) -> "AreaBounds":
        areas = np.asarray(areas, dtype=np.float64)
        return cls(low=float(areas.min()), high=float(areas.max()))


def normalize_area(area: float, bounds: AreaBounds, log: bool = True) -> float:
    """Map an area into [0, 1], clamping values outside the bounds.

    Log scaling is the default because floor areas are right-skewed: on a linear
    scale, a few large plans would squeeze most of the data into a small band
    near 0. With log scaling the result is also independent of the unit (px² or
    m²), as long as the bounds were computed in that same unit.
    """
    if area <= 0:
        raise ValueError(f"area must be positive, got {area}")
    if log:
        x = (math.log(area) - math.log(bounds.low)) / (math.log(bounds.high) - math.log(bounds.low))
    else:
        x = (area - bounds.low) / (bounds.high - bounds.low)
    return min(max(x, 0.0), 1.0)


def denormalize_area(x: float, bounds: AreaBounds, log: bool = True) -> float:
    """Inverse of normalize_area for x in [0, 1]."""
    if log:
        return math.exp(math.log(bounds.low) + x * (math.log(bounds.high) - math.log(bounds.low)))
    return bounds.low + x * (bounds.high - bounds.low)
