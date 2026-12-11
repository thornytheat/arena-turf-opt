"""Epoch-locked footing mix ranker with micro-batch gradient accumulation and deterministic ordering."""

from .contracts import (
    EpochMismatchError,
    GradientBuffer,
    RankedMixCandidate,
    RankerStepResult,
    RuleEpochSpec,
)
from .service import BounceRankerService

__all__ = [
    "EpochMismatchError",
    "GradientBuffer",
    "RankedMixCandidate",
    "RankerStepResult",
    "RuleEpochSpec",
    "BounceRankerService",
]
