"""Contracts for versioned arena footing feature scaling."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class FeatureBaseline:
    """Frozen statistical baseline for a single footing feature."""

    field_name: str
    median: float
    scale: float
    min_valid: float
    max_valid: float
    zero_variance: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ScalerSpec:
    """Epoch-versioned specification for footing feature normalization."""

    rule_epoch: str
    schema_version: str
    baselines: Mapping[str, FeatureBaseline]
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 99999.0)
    extreme_threshold: float = 1e6
    tiny_threshold: float = 1e-12
    zero_var_eps: float = 1e-12
    clamp_limit: float = 12.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_epoch": self.rule_epoch, "schema_version": self.schema_version,
            "baselines": {k: v.to_dict() for k, v in self.baselines.items()},
            "sentinel_values": list(self.sentinel_values),
            "extreme_threshold": self.extreme_threshold,
            "tiny_threshold": self.tiny_threshold,
            "zero_var_eps": self.zero_var_eps, "clamp_limit": self.clamp_limit,
        }


@dataclass(frozen=True)
class RescaledSample:
    """Normalized footing observation with explicit sentinel/extreme/zero-var masks."""

    record_id: str
    canonical_key: tuple[str, str, str, int, str]
    arena_id: str
    shard_id: str
    mix_id: str
    event_tier: str
    rule_epoch: str
    features: Mapping[str, float]
    missing_mask: Mapping[str, bool] = field(default_factory=dict)
    extreme_mask: Mapping[str, bool] = field(default_factory=dict)
    zero_var_mask: Mapping[str, bool] = field(default_factory=dict)
    target_elasticity: float = 0.5
    sample_weight: float = 1.0

    def feature_vector(self, order: tuple[str, ...]) -> tuple[float, ...]:
        return tuple(float(self.features[name]) for name in order)


@dataclass(frozen=True)
class RescaleBatchSummary:
    """Audit metrics emitted for a rescaled micro-batch."""

    rule_epoch: str
    processed_count: int
    skipped_padding_count: int
    sentinel_imputations: int
    extreme_remappings: int
    zero_var_fields: tuple[str, ...]
