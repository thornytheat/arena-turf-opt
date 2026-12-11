"""Ingestion, curing-window clipping, padding masking, and canonical slicing."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .contracts import CuringWindow, FeedIngestionReport, MicroBatchSlice, PaddockObservation


class PaddockFeedService:
    """Normalizes arena footing telemetry into canonical, masked micro-batches."""

    def __init__(self, default_batch_size: int = 8) -> None:
        if default_batch_size <= 0:
            raise ValueError("default_batch_size must be positive")
        self._default_batch_size = default_batch_size

    def coerce_observations(
        self, items: Sequence[PaddockObservation | Mapping[str, Any]]
    ) -> list[PaddockObservation]:
        coerced: list[PaddockObservation] = []
        for item in items:
            if isinstance(item, PaddockObservation):
                coerced.append(item)
            elif isinstance(item, Mapping):
                coerced.append(PaddockObservation.from_dict(item))
            else:
                raise TypeError(f"Unsupported observation payload type: {type(item).__name__}")
        return coerced

    def ingest_batch(
        self,
        items: Sequence[PaddockObservation | Mapping[str, Any]],
        window: CuringWindow | None = None,
        micro_batch_size: int | None = None,
        pad_to_multiple: bool = False,
    ) -> FeedIngestionReport:
        batch_size = self._default_batch_size if micro_batch_size is None else micro_batch_size
        if batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        observations = self.coerce_observations(items)
        clipped_before = clipped_after = padded_masked = nonpos_masked = 0
        active: list[PaddockObservation] = []

        for obs in observations:
            if obs.is_padding:
                padded_masked += 1
                continue
            if not math.isfinite(obs.sample_weight) or obs.sample_weight <= 0.0:
                nonpos_masked += 1
                continue
            if window is not None:
                if obs.observed_at < window.start_ts:
                    clipped_before += 1
                    continue
                if obs.observed_at >= window.end_ts:
                    clipped_after += 1
                    continue
            active.append(obs)

        active.sort(key=lambda rec: rec.canonical_key())
        slices = self.slice_canonical(active, batch_size, pad_to_multiple=pad_to_multiple)
        return FeedIngestionReport(
            total_received=len(observations), active_records=tuple(active), slices=tuple(slices),
            clipped_before=clipped_before, clipped_after=clipped_after,
            padded_masked=padded_masked, nonpositive_weight_masked=nonpos_masked,
            shards_seen=tuple(sorted({rec.shard_id for rec in active})),
        )

    def slice_canonical(
        self,
        active_records: Sequence[PaddockObservation],
        micro_batch_size: int,
        pad_to_multiple: bool = False,
    ) -> list[MicroBatchSlice]:
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        ordered = sorted(
            (rec for rec in active_records if not rec.is_padding and rec.sample_weight > 0.0),
            key=lambda rec: rec.canonical_key(),
        )
        slices: list[MicroBatchSlice] = []
        for idx in range(0, len(ordered), micro_batch_size):
            chunk = list(ordered[idx : idx + micro_batch_size])
            mask = [True] * len(chunk)
            if pad_to_multiple and len(chunk) < micro_batch_size:
                for pad_idx in range(micro_batch_size - len(chunk)):
                    chunk.append(
                        PaddockObservation(
                            record_id=f"__pad_{idx}_{pad_idx}", arena_id="__pad_arena",
                            shard_id="__pad_shard", mix_id="__pad_mix", observed_at=0,
                            sand_mesh_mm=0.0, felt_ratio_pct=0.0, moisture_pct=0.0,
                            rebound_kn=0.0, shear_mpa=0.0, drain_mmh=0.0,
                            target_elasticity=0.0, sample_weight=0.0, is_padding=True,
                        )
                    )
                    mask.append(False)
            shard_ids = tuple(sorted({rec.shard_id for rec, ok in zip(chunk, mask) if ok}))
            slices.append(MicroBatchSlice(len(slices), tuple(chunk), tuple(mask), shard_ids))
        return slices

    def partition_by_shard(
        self, active_records: Sequence[PaddockObservation]
    ) -> dict[str, tuple[PaddockObservation, ...]]:
        buckets: dict[str, list[PaddockObservation]] = {}
        for rec in active_records:
            if not rec.is_padding and rec.sample_weight > 0.0:
                buckets.setdefault(rec.shard_id, []).append(rec)
        return {
            sid: tuple(sorted(buckets[sid], key=lambda item: item.canonical_key()))
            for sid in sorted(buckets)
        }


def build_sample_paddock_records(
    count: int = 24, base_ts: int = 1_700_000_000, include_csi5: bool = True
) -> list[PaddockObservation]:
    """Generate deterministic multi-arena sea-sand and polyester-felt observations."""
    arenas = (
        ("arena-north-01", "shard-north", "STANDARD"),
        ("arena-east-02", "shard-east", "CSI3_STAR"),
        ("arena-south-03", "shard-south", "CSI5_STAR" if include_csi5 else "STANDARD"),
        ("arena-west-04", "shard-west", "STANDARD"),
    )
    mix_profiles = (
        ("mix-baltic-fine-42", 0.22, 4.2, 13.2, 72.0, 0.45, 52.0, 0.78),
        ("mix-coastal-balanced-38", 0.25, 3.8, 14.1, 64.5, 0.40, 46.0, 0.68),
        ("mix-jump-pro-50", 0.21, 5.0, 12.6, 86.0, 0.51, 62.0, 0.89),
        ("mix-dressage-soft-46", 0.23, 4.6, 14.8, 69.0, 0.43, 49.0, 0.74),
    )
    records: list[PaddockObservation] = []
    for idx in range(count):
        arena_id, shard_id, tier = arenas[idx % len(arenas)]
        mix_id, mesh, felt, moist, rebound, shear, drain, target = mix_profiles[
            (idx // 2 + idx) % len(mix_profiles)
        ]
        phase = ((idx * 17) % 11) - 5
        tier_boost = 18.0 if tier == "CSI5_STAR" else 0.0
        records.append(
            PaddockObservation(
                record_id=f"rec-{idx:05d}", arena_id=arena_id, shard_id=shard_id, mix_id=mix_id,
                observed_at=base_ts + idx * 45,
                sand_mesh_mm=round(mesh + phase * 0.004, 5),
                felt_ratio_pct=round(felt + phase * 0.08, 4),
                moisture_pct=round(moist + phase * 0.25, 4),
                rebound_kn=round(rebound + tier_boost + phase * 1.4, 4),
                shear_mpa=round(shear + phase * 0.012, 5),
                drain_mmh=round(drain + phase * 1.2, 4),
                target_elasticity=round(min(0.98, max(0.15, target + phase * 0.012)), 4),
                sample_weight=round(1.0 + (idx % 3) * 0.25, 3),
                event_tier=tier, is_padding=False,
                climate_meta={"ambient_c": 18.0 + (idx % 7), "rh_pct": 55.0 + (idx % 12)},
            )
        )
    return records
