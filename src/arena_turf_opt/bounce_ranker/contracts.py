"""Contracts for epoch-locked regularized footing mix ranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from arena_turf_opt.paddock_feed.contracts import FEATURE_FIELDS


class EpochMismatchError(ValueError):
    """Raised when a micro-batch carries a rule_epoch different from the active accumulator."""


@dataclass(frozen=True)
class RuleEpochSpec:
    """Immutable hyperparameter and baseline weight definition for a ranking rule epoch."""

    epoch_id: str
    initial_weights: Mapping[str, float]
    l2_lambda: float = 0.015
    learning_rate: float = 0.08
    clip_norm: float = 2.5
    season_profile: str = "all_weather"

    def __post_init__(self) -> None:
        if not self.epoch_id or self.l2_lambda < 0.0 or self.learning_rate <= 0.0 or self.clip_norm <= 0.0:
            raise ValueError("Invalid RuleEpochSpec hyperparameters")
        for fname in FEATURE_FIELDS:
            if fname not in self.initial_weights:
                raise ValueError(f"RuleEpochSpec missing initial weight for {fname}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "initial_weights": {k: float(self.initial_weights[k]) for k in FEATURE_FIELDS},
            "l2_lambda": self.l2_lambda, "learning_rate": self.learning_rate,
            "clip_norm": self.clip_norm, "season_profile": self.season_profile,
        }


@dataclass(frozen=True)
class GradientBuffer:
    """Exact integer-scaled gradient buffer for batch-invariant micro-batch accumulation."""

    epoch_id: str
    micro_batch_count: int = 0
    sample_count: int = 0
    weight_int: int = 0
    grad_sum_int: Mapping[str, int] = field(
        default_factory=lambda: {fname: 0 for fname in FEATURE_FIELDS}
    )

    def is_empty(self) -> bool:
        return self.sample_count == 0 or self.weight_int <= 0


@dataclass(frozen=True)
class RankedMixCandidate:
    """Deterministic ranked footing mix candidate entry."""

    rank: int
    mix_id: str
    score: float
    support_count: int
    effective_weight: float
    mean_target_elasticity: float
    rule_epoch: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RankerStepResult:
    """Snapshot produced after flushing accumulated micro-batch gradients."""

    epoch_id: str
    step_index: int
    samples_applied: int
    total_effective_weight: float
    raw_grad_norm: float
    clipped: bool
    weights_before: Mapping[str, float]
    weights_after: Mapping[str, float]
    applied_gradient: Mapping[str, float]
