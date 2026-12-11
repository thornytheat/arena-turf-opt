"""Contracts for equestrian arena physical safety arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ArenaSafetyBounds:
    """Physical safety thresholds for waterlogging, compaction, and impact spikes."""

    waterlog_moisture_pct: float = 24.5
    waterlog_min_drain_mmh: float = 14.0
    compaction_shear_max_mpa: float = 1.05
    drop_hammer_spike_kn: float = 135.0
    csi5_rebound_ceiling_kn: float = 168.0
    csi5_min_drain_mmh: float = 28.0
    csi5_max_moisture_pct: float = 19.0
    csi5_min_trust_floor: float = 0.72
    quarantine_trust_weight: float = 0.0
    damped_trust_weight: float = 0.18
    normal_trust_weight: float = 1.0
    protected_event_tiers: tuple[str, ...] = ("CSI5_STAR", "CHAMPIONSHIP_FINAL")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "ArenaSafetyBounds":
        return cls(
            waterlog_moisture_pct=float(cfg.get("waterlog_moisture_pct", 24.5)),
            waterlog_min_drain_mmh=float(cfg.get("waterlog_min_drain_mmh", 14.0)),
            compaction_shear_max_mpa=float(cfg.get("compaction_shear_max_mpa", 1.05)),
            drop_hammer_spike_kn=float(cfg.get("drop_hammer_spike_kn", 135.0)),
            csi5_rebound_ceiling_kn=float(cfg.get("csi5_rebound_ceiling_kn", 168.0)),
            csi5_min_drain_mmh=float(cfg.get("csi5_min_drain_mmh", 28.0)),
            csi5_max_moisture_pct=float(cfg.get("csi5_max_moisture_pct", 19.0)),
            csi5_min_trust_floor=float(cfg.get("csi5_min_trust_floor", 0.72)),
            quarantine_trust_weight=float(cfg.get("quarantine_trust_weight", 0.0)),
            damped_trust_weight=float(cfg.get("damped_trust_weight", 0.18)),
            normal_trust_weight=float(cfg.get("normal_trust_weight", 1.0)),
            protected_event_tiers=tuple(
                str(tier) for tier in cfg.get("protected_event_tiers", ("CSI5_STAR", "CHAMPIONSHIP_FINAL"))
            ),
        )


@dataclass(frozen=True)
class RecordArbiterVerdict:
    """Trust and safety verdict for a single arena observation."""

    record_id: str
    shard_id: str
    event_tier: str
    trust_weight: float
    effective_weight: float
    quarantined: bool
    csi5_protected: bool
    reason: str


@dataclass(frozen=True)
class ArbiterBatchReport:
    """Aggregated physical arbitration verdict across all shards in a batch."""

    verdicts_by_id: Mapping[str, RecordArbiterVerdict]
    quarantined_shards: tuple[str, ...]
    damped_record_ids: tuple[str, ...]
    protected_csi5_ids: tuple[str, ...]
    quarantined_record_count: int
    active_record_count: int
