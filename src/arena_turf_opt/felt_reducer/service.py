"""Canonical fixed-point integer reduction and anchor-shifted second-moment merging."""

from __future__ import annotations

import math
from typing import Sequence

from arena_turf_opt.hoof_arbiter.contracts import ArbiterBatchReport
from arena_turf_opt.paddock_feed.contracts import FEATURE_FIELDS
from arena_turf_opt.sand_rescale.contracts import RescaledSample

from .contracts import FIXED_SCALE, FixedMomentAccumulator, MomentSnapshot, ShardReductionSummary


def float_to_fixed_int(value: float, scale: int = FIXED_SCALE) -> int:
    """Convert any finite float to an exact nearest fixed-point integer via integer ratio."""
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float for fixed-point conversion, got {value!r}")
    if fval == 0.0:
        return 0
    num, den = fval.as_integer_ratio()
    scaled_num = num * scale
    quot, rem = divmod(abs(scaled_num), den)
    if rem * 2 > den or (rem * 2 == den and (quot & 1) == 1):
        quot += 1
    return -quot if scaled_num < 0 else quot


class FeltReducerService:
    """Reduces rescaled arena samples with exact five-topology equivalence."""

    def add_point(
        self, acc: FixedMomentAccumulator, value: float, weight: float = 1.0
    ) -> FixedMomentAccumulator:
        w_int = float_to_fixed_int(weight)
        if w_int <= 0:
            return acc
        x_int = float_to_fixed_int(value)
        if acc.is_empty():
            return FixedMomentAccumulator(1, w_int, x_int, 0, 0)
        dx = x_int - acc.anchor_int
        return FixedMomentAccumulator(
            acc.count + 1, acc.weight_int + w_int, acc.anchor_int,
            acc.sum_w_dx_int + w_int * dx, acc.sum_w_dx2_int + w_int * dx * dx,
        )

    def merge_accumulators(
        self, left: FixedMomentAccumulator, right: FixedMomentAccumulator
    ) -> FixedMomentAccumulator:
        if left.is_empty():
            return right
        if right.is_empty():
            return left
        anchor = min(left.anchor_int, right.anchor_int)
        dl, dr = left.anchor_int - anchor, right.anchor_int - anchor
        l_s1 = left.sum_w_dx_int + left.weight_int * dl
        l_s2 = left.sum_w_dx2_int + 2 * dl * left.sum_w_dx_int + left.weight_int * dl * dl
        r_s1 = right.sum_w_dx_int + right.weight_int * dr
        r_s2 = right.sum_w_dx2_int + 2 * dr * right.sum_w_dx_int + right.weight_int * dr * dr
        return FixedMomentAccumulator(
            left.count + right.count, left.weight_int + right.weight_int,
            anchor, l_s1 + r_s1, l_s2 + r_s2,
        )

    def reduce_scalar_series(
        self, values: Sequence[float], weights: Sequence[float] | None = None
    ) -> MomentSnapshot:
        if weights is not None and len(weights) != len(values):
            raise ValueError("weights length must match values length")
        acc = FixedMomentAccumulator()
        ws = [1.0] * len(values) if weights is None else weights
        for val, w in zip(values, ws):
            acc = self.add_point(acc, val, w)
        return acc.finalize()

    def reduce_samples(
        self, samples: Sequence[RescaledSample], arbiter_report: ArbiterBatchReport | None = None
    ) -> ShardReductionSummary:
        feature_accs = {fname: FixedMomentAccumulator() for fname in FEATURE_FIELDS}
        target_acc = FixedMomentAccumulator()
        mix_feature_accs: dict[str, dict[str, FixedMomentAccumulator]] = {}
        mix_target_accs: dict[str, FixedMomentAccumulator] = {}
        shards: set[str] = set()
        active_count = total_weight_int = 0

        for sample in sorted(samples, key=lambda item: item.canonical_key):
            eff_w = sample.sample_weight
            if arbiter_report is not None:
                v = arbiter_report.verdicts_by_id.get(sample.record_id)
                if v is not None:
                    if v.quarantined or v.effective_weight <= 0.0:
                        continue
                    eff_w = v.effective_weight
            w_int = float_to_fixed_int(eff_w)
            if w_int <= 0:
                continue
            active_count += 1
            total_weight_int += w_int
            shards.add(sample.shard_id)
            target_acc = self.add_point(target_acc, sample.target_elasticity, eff_w)
            mix_bucket = mix_feature_accs.setdefault(
                sample.mix_id, {fname: FixedMomentAccumulator() for fname in FEATURE_FIELDS}
            )
            mix_target_accs[sample.mix_id] = self.add_point(
                mix_target_accs.get(sample.mix_id, FixedMomentAccumulator()),
                sample.target_elasticity, eff_w,
            )
            for fname in FEATURE_FIELDS:
                fval = sample.features[fname]
                feature_accs[fname] = self.add_point(feature_accs[fname], fval, eff_w)
                mix_bucket[fname] = self.add_point(mix_bucket[fname], fval, eff_w)

        return ShardReductionSummary(
            tuple(sorted(shards)), active_count, total_weight_int,
            feature_accs, target_acc, mix_feature_accs, mix_target_accs,
        )

    def merge_summaries(self, summaries: Sequence[ShardReductionSummary]) -> ShardReductionSummary:
        shards: set[str] = set()
        active_count = total_weight_int = 0
        feature_accs = {fname: FixedMomentAccumulator() for fname in FEATURE_FIELDS}
        target_acc = FixedMomentAccumulator()
        mix_feature_accs: dict[str, dict[str, FixedMomentAccumulator]] = {}
        mix_target_accs: dict[str, FixedMomentAccumulator] = {}

        for s in summaries:
            shards.update(s.shard_ids)
            active_count += s.active_count
            total_weight_int += s.total_weight_int
            target_acc = self.merge_accumulators(target_acc, s.target_moment)
            for fname in FEATURE_FIELDS:
                feature_accs[fname] = self.merge_accumulators(
                    feature_accs[fname], s.feature_moments.get(fname, FixedMomentAccumulator())
                )
            for mid, m_acc in s.mix_target_moments.items():
                mix_target_accs[mid] = self.merge_accumulators(
                    mix_target_accs.get(mid, FixedMomentAccumulator()), m_acc
                )
            for mid, fmap in s.mix_feature_moments.items():
                bucket = mix_feature_accs.setdefault(
                    mid, {fname: FixedMomentAccumulator() for fname in FEATURE_FIELDS}
                )
                for fname in FEATURE_FIELDS:
                    bucket[fname] = self.merge_accumulators(
                        bucket[fname], fmap.get(fname, FixedMomentAccumulator())
                    )
        return ShardReductionSummary(
            tuple(sorted(shards)), active_count, total_weight_int,
            feature_accs, target_acc, mix_feature_accs, mix_target_accs,
        )
