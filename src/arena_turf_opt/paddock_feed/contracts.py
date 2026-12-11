"""Data contracts for arena climate and sea-sand/felt footing telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

FEATURE_FIELDS: tuple[str, ...] = (
    "sand_mesh_mm", "felt_ratio_pct", "moisture_pct", "rebound_kn", "shear_mpa", "drain_mmh",
)


def _opt_float(value: Any) -> float | None:
    return None if (value is None or isinstance(value, bool)) else float(value)


@dataclass(frozen=True)
class CuringWindow:
    """Half-open pre-competition curing time window [start_ts, end_ts)."""

    start_ts: int
    end_ts: int

    def __post_init__(self) -> None:
        if self.end_ts <= self.start_ts:
            raise ValueError(f"CuringWindow requires end_ts > start_ts, got [{self.start_ts}, {self.end_ts})")

    def contains(self, timestamp: int) -> bool:
        return self.start_ts <= timestamp < self.end_ts


@dataclass(frozen=True)
class PaddockObservation:
    """Single observation of arena footing telemetry and candidate mix."""

    record_id: str
    arena_id: str
    shard_id: str
    mix_id: str
    observed_at: int
    sand_mesh_mm: float | None = None
    felt_ratio_pct: float | None = None
    moisture_pct: float | None = None
    rebound_kn: float | None = None
    shear_mpa: float | None = None
    drain_mmh: float | None = None
    target_elasticity: float = 0.5
    sample_weight: float = 1.0
    event_tier: str = "STANDARD"
    is_padding: bool = False
    climate_meta: Mapping[str, Any] = field(default_factory=dict)

    def canonical_key(self) -> tuple[str, str, str, int, str]:
        return (self.arena_id, self.shard_id, self.mix_id, self.observed_at, self.record_id)

    def feature_map(self) -> dict[str, float | None]:
        return {fname: getattr(self, fname) for fname in FEATURE_FIELDS}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "record_id": self.record_id, "arena_id": self.arena_id, "shard_id": self.shard_id,
            "mix_id": self.mix_id, "observed_at": self.observed_at,
            "target_elasticity": self.target_elasticity, "sample_weight": self.sample_weight,
            "event_tier": self.event_tier, "is_padding": self.is_padding,
            "climate_meta": dict(self.climate_meta),
        }
        for fname in FEATURE_FIELDS:
            out[fname] = getattr(self, fname)
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaddockObservation":
        feats = {fname: _opt_float(payload.get(fname)) for fname in FEATURE_FIELDS}
        return cls(
            record_id=str(payload["record_id"]), arena_id=str(payload["arena_id"]),
            shard_id=str(payload["shard_id"]), mix_id=str(payload["mix_id"]),
            observed_at=int(payload["observed_at"]),
            target_elasticity=float(payload.get("target_elasticity", 0.5)),
            sample_weight=float(payload.get("sample_weight", 1.0)),
            event_tier=str(payload.get("event_tier", "STANDARD")),
            is_padding=bool(payload.get("is_padding", False)),
            climate_meta=dict(payload.get("climate_meta", {})),
            **feats,
        )


@dataclass(frozen=True)
class MicroBatchSlice:
    """Canonical micro-batch slice with explicit validity mask."""

    slice_index: int
    records: tuple[PaddockObservation, ...]
    active_mask: tuple[bool, ...]
    shard_ids: tuple[str, ...]

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.active_mask if flag)

    @property
    def padded_count(self) -> int:
        return len(self.active_mask) - self.active_count


@dataclass(frozen=True)
class FeedIngestionReport:
    """Summary emitted after window clipping, masking, and sharding."""

    total_received: int
    active_records: tuple[PaddockObservation, ...]
    slices: tuple[MicroBatchSlice, ...]
    clipped_before: int
    clipped_after: int
    padded_masked: int
    nonpositive_weight_masked: int
    shards_seen: tuple[str, ...]

    def active_by_shard(self) -> dict[str, tuple[PaddockObservation, ...]]:
        grouped: dict[str, list[PaddockObservation]] = {}
        for obs in self.active_records:
            grouped.setdefault(obs.shard_id, []).append(obs)
        return {sid: tuple(items) for sid, items in sorted(grouped.items())}
