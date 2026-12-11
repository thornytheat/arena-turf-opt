"""Contracts for exact integer-scaled shard reduction and moment snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from typing import Any, Mapping

FIXED_SCALE: int = 10**15
_DECIMAL_SCALE = Decimal(FIXED_SCALE)


@dataclass(frozen=True)
class MomentSnapshot:
    """Finalized weighted first and second moment statistics."""

    count: int
    total_weight: float
    mean: float
    variance: float
    std: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FixedMomentAccumulator:
    """Exact integer-scaled anchor-shifted accumulator for weighted mean and variance."""

    count: int = 0
    weight_int: int = 0
    anchor_int: int = 0
    sum_w_dx_int: int = 0
    sum_w_dx2_int: int = 0

    def is_empty(self) -> bool:
        return self.count == 0 or self.weight_int <= 0

    def finalize(self) -> MomentSnapshot:
        if self.is_empty():
            return MomentSnapshot(0, 0.0, 0.0, 0.0, 0.0)
        with localcontext() as ctx:
            ctx.prec = 60
            w_dec = Decimal(self.weight_int)
            total_w = float(w_dec / _DECIMAL_SCALE)
            mean_dec = Decimal(self.weight_int * self.anchor_int + self.sum_w_dx_int) / (
                w_dec * _DECIMAL_SCALE
            )
            var_num = max(0, self.weight_int * self.sum_w_dx2_int - self.sum_w_dx_int ** 2)
            var_dec = Decimal(var_num) / (w_dec * w_dec * _DECIMAL_SCALE * _DECIMAL_SCALE)
            std_dec = var_dec.sqrt() if var_dec > 0 else Decimal(0)
            return MomentSnapshot(self.count, total_w, float(mean_dec), float(var_dec), float(std_dec))

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count, "weight_int": str(self.weight_int),
            "anchor_int": str(self.anchor_int), "sum_w_dx_int": str(self.sum_w_dx_int),
            "sum_w_dx2_int": str(self.sum_w_dx2_int),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FixedMomentAccumulator":
        return cls(
            int(payload["count"]), int(payload["weight_int"]), int(payload["anchor_int"]),
            int(payload["sum_w_dx_int"]), int(payload["sum_w_dx2_int"]),
        )


@dataclass(frozen=True)
class ShardReductionSummary:
    """Associative, commutative reduction state for one or more arena shards."""

    shard_ids: tuple[str, ...]
    active_count: int
    total_weight_int: int
    feature_moments: Mapping[str, FixedMomentAccumulator]
    target_moment: FixedMomentAccumulator
    mix_feature_moments: Mapping[str, Mapping[str, FixedMomentAccumulator]]
    mix_target_moments: Mapping[str, FixedMomentAccumulator]

    def feature_snapshots(self) -> dict[str, MomentSnapshot]:
        return {fname: acc.finalize() for fname, acc in self.feature_moments.items()}

    def mix_feature_means(self) -> dict[str, dict[str, float]]:
        return {
            mid: {fname: acc.finalize().mean for fname, acc in self.mix_feature_moments[mid].items()}
            for mid in sorted(self.mix_feature_moments)
        }

    def mix_support_counts(self) -> dict[str, int]:
        return {mid: acc.count for mid, acc in sorted(self.mix_target_moments.items())}
