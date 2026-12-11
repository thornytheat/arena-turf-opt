"""Deterministic cross-arena shard reducer using fixed-point integer accumulation."""

from .contracts import (
    FIXED_SCALE,
    FixedMomentAccumulator,
    MomentSnapshot,
    ShardReductionSummary,
)
from .service import FeltReducerService, float_to_fixed_int

__all__ = [
    "FIXED_SCALE",
    "FixedMomentAccumulator",
    "MomentSnapshot",
    "ShardReductionSummary",
    "FeltReducerService",
    "float_to_fixed_int",
]
