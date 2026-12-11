"""Outlier shard damping/quarantine and CSI5* high-rebound venue preservation."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from arena_turf_opt.paddock_feed.contracts import PaddockObservation
from arena_turf_opt.sand_rescale.contracts import RescaledSample

from .contracts import ArbiterBatchReport, ArenaSafetyBounds, RecordArbiterVerdict


def _finite_or(value: float | None, fallback: float) -> float:
    if value is None or isinstance(value, bool):
        return fallback
    fval = float(value)
    return fval if math.isfinite(fval) else fallback


class HoofArbiterService:
    """Arbitrates physical footing safety while protecting legitimate CSI5* long-tail arenas."""

    def __init__(self, bounds: ArenaSafetyBounds | None = None) -> None:
        self._bounds = bounds or ArenaSafetyBounds()

    @property
    def bounds(self) -> ArenaSafetyBounds:
        return self._bounds

    def _verdict(
        self, obs: PaddockObservation, trust: float, quarantined: bool, csi5: bool, reason: str
    ) -> RecordArbiterVerdict:
        eff = 0.0 if quarantined else round(obs.sample_weight * trust, 6)
        return RecordArbiterVerdict(
            obs.record_id, obs.shard_id, obs.event_tier, round(trust, 6), eff, quarantined, csi5, reason
        )

    def evaluate_record(
        self, obs: PaddockObservation, sample: RescaledSample | None = None
    ) -> RecordArbiterVerdict:
        b = self._bounds
        moisture = _finite_or(obs.moisture_pct, 13.5)
        drain = _finite_or(obs.drain_mmh, 48.0)
        rebound = _finite_or(obs.rebound_kn, 68.0)
        shear = _finite_or(obs.shear_mpa, 0.42)

        is_waterlogged = moisture >= b.waterlog_moisture_pct and drain <= b.waterlog_min_drain_mmh
        is_compacted = shear >= b.compaction_shear_max_mpa
        has_extreme = bool(sample and any(sample.extreme_mask.values()))

        if is_waterlogged:
            tag = "waterlogged_compacted_quarantine" if is_compacted else "waterlogged_quarantine"
            return self._verdict(obs, b.quarantine_trust_weight, True, False, tag)

        if rebound >= b.drop_hammer_spike_kn:
            in_csi5 = (
                obs.event_tier in b.protected_event_tiers
                and rebound <= b.csi5_rebound_ceiling_kn
                and drain >= b.csi5_min_drain_mmh
                and moisture <= b.csi5_max_moisture_pct
                and not is_compacted
                and not has_extreme
            )
            if in_csi5:
                span = max(1.0, b.csi5_rebound_ceiling_kn - b.drop_hammer_spike_kn)
                trust = max(b.csi5_min_trust_floor, b.normal_trust_weight - 0.2 * (rebound - b.drop_hammer_spike_kn) / span)
                return self._verdict(obs, trust, False, True, "csi5_high_rebound_preserved")
            if rebound > b.csi5_rebound_ceiling_kn or has_extreme:
                return self._verdict(obs, b.quarantine_trust_weight, True, False, "drop_hammer_spike_quarantine")
            return self._verdict(obs, b.damped_trust_weight, False, False, "drop_hammer_spike_damped")

        if is_compacted or has_extreme:
            reason = "compaction_damped" if is_compacted else "extreme_sensor_damped"
            return self._verdict(obs, b.damped_trust_weight, False, False, reason)

        return self._verdict(obs, b.normal_trust_weight, False, False, "nominal")

    def arbitrate_batch(
        self,
        observations: Sequence[PaddockObservation],
        rescaled_samples: Sequence[RescaledSample] | None = None,
        shard_quarantine_ratio: float = 0.5,
    ) -> ArbiterBatchReport:
        sample_by_id: Mapping[str, RescaledSample] = (
            {s.record_id: s for s in rescaled_samples} if rescaled_samples else {}
        )
        initial: dict[str, RecordArbiterVerdict] = {}
        shard_totals: dict[str, int] = {}
        shard_bad: dict[str, int] = {}
        shard_csi5: dict[str, bool] = {}

        for obs in observations:
            if obs.is_padding or obs.sample_weight <= 0.0:
                continue
            v = self.evaluate_record(obs, sample_by_id.get(obs.record_id))
            initial[obs.record_id] = v
            shard_totals[obs.shard_id] = shard_totals.get(obs.shard_id, 0) + 1
            if v.quarantined or v.reason.endswith("_damped"):
                shard_bad[obs.shard_id] = shard_bad.get(obs.shard_id, 0) + 1
            if v.csi5_protected:
                shard_csi5[obs.shard_id] = True

        quarantined_shards = tuple(
            sid for sid in sorted(shard_totals)
            if shard_totals[sid] > 0
            and (shard_bad.get(sid, 0) / shard_totals[sid]) >= shard_quarantine_ratio
            and not shard_csi5.get(sid, False)
        )
        q_set = set(quarantined_shards)
        final_verdicts: dict[str, RecordArbiterVerdict] = {}
        damped_ids: list[str] = []
        protected_ids: list[str] = []
        quarantined_count = active_count = 0

        for rid in sorted(initial):
            v = initial[rid]
            if v.shard_id in q_set and not v.csi5_protected:
                v = RecordArbiterVerdict(
                    v.record_id, v.shard_id, v.event_tier, self._bounds.quarantine_trust_weight,
                    0.0, True, False, f"shard_quarantined:{v.reason}",
                )
            final_verdicts[rid] = v
            if v.quarantined or v.effective_weight <= 0.0:
                quarantined_count += 1
            else:
                active_count += 1
                if v.trust_weight < self._bounds.normal_trust_weight and not v.csi5_protected:
                    damped_ids.append(rid)
                if v.csi5_protected:
                    protected_ids.append(rid)

        return ArbiterBatchReport(
            final_verdicts, quarantined_shards, tuple(sorted(damped_ids)),
            tuple(sorted(protected_ids)), quarantined_count, active_count,
        )
