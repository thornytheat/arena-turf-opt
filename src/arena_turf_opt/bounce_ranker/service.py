"""Epoch-locked micro-batch gradient accumulation, clipping, and deterministic ranking."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Mapping, Sequence

from arena_turf_opt.felt_reducer.contracts import FIXED_SCALE, ShardReductionSummary
from arena_turf_opt.felt_reducer.service import float_to_fixed_int
from arena_turf_opt.hoof_arbiter.contracts import ArbiterBatchReport
from arena_turf_opt.paddock_feed.contracts import FEATURE_FIELDS
from arena_turf_opt.sand_rescale.contracts import RescaledSample

from .contracts import (
    EpochMismatchError,
    GradientBuffer,
    RankedMixCandidate,
    RankerStepResult,
    RuleEpochSpec,
)

_DECIMAL_SCALE = Decimal(FIXED_SCALE)


class BounceRankerService:
    """Maintains epoch-locked footing weights with exact micro-batch gradient accumulation."""

    def __init__(self, spec: RuleEpochSpec, weights: Mapping[str, float] | None = None) -> None:
        self._spec = spec
        src = weights or spec.initial_weights
        self._weights: dict[str, float] = {fname: float(src[fname]) for fname in FEATURE_FIELDS}
        self._step_count = 0
        self._buffer = self._empty_buffer(spec.epoch_id)

    @staticmethod
    def _empty_buffer(epoch_id: str) -> GradientBuffer:
        return GradientBuffer(epoch_id, 0, 0, 0, {fname: 0 for fname in FEATURE_FIELDS})

    @property
    def spec(self) -> RuleEpochSpec:
        return self._spec

    @property
    def epoch_id(self) -> str:
        return self._spec.epoch_id

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def weights(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def buffer(self) -> GradientBuffer:
        return self._buffer

    def reset_for_epoch(
        self, new_spec: RuleEpochSpec, weights: Mapping[str, float] | None = None
    ) -> None:
        self._spec = new_spec
        src = new_spec.initial_weights if weights is None else weights
        self._weights = {fname: float(src[fname]) for fname in FEATURE_FIELDS}
        self._step_count = 0
        self._buffer = self._empty_buffer(new_spec.epoch_id)

    def load_weights(self, weights: Mapping[str, float], step_count: int | None = None) -> None:
        self._weights = {fname: float(weights[fname]) for fname in FEATURE_FIELDS}
        if step_count is not None:
            self._step_count = int(step_count)
        self._buffer = self._empty_buffer(self._spec.epoch_id)

    def score_features(self, features: Mapping[str, float]) -> float:
        acc_int = sum(float_to_fixed_int(self._weights[f] * float(features[f])) for f in FEATURE_FIELDS)
        with localcontext() as ctx:
            ctx.prec = 50
            return float(Decimal(acc_int) / _DECIMAL_SCALE)

    def compute_micro_batch_buffer(
        self, samples: Sequence[RescaledSample], arbiter_report: ArbiterBatchReport | None = None
    ) -> GradientBuffer:
        grad_ints = {fname: 0 for fname in FEATURE_FIELDS}
        weight_int = sample_count = 0
        for sample in sorted(samples, key=lambda item: item.canonical_key):
            if sample.rule_epoch != self._spec.epoch_id:
                raise EpochMismatchError(
                    f"Sample {sample.record_id} epoch {sample.rule_epoch!r} != {self._spec.epoch_id!r}"
                )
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
            residual = self.score_features(sample.features) - sample.target_elasticity
            sample_count += 1
            weight_int += w_int
            for fname in FEATURE_FIELDS:
                grad_ints[fname] += float_to_fixed_int(2.0 * eff_w * residual * float(sample.features[fname]))
        return GradientBuffer(
            self._spec.epoch_id, 1 if sample_count > 0 else 0, sample_count, weight_int, grad_ints
        )

    def merge_buffers(self, left: GradientBuffer, right: GradientBuffer) -> GradientBuffer:
        if left.epoch_id != right.epoch_id:
            raise EpochMismatchError(f"Cannot merge epochs {left.epoch_id!r} and {right.epoch_id!r}")
        return GradientBuffer(
            left.epoch_id,
            left.micro_batch_count + right.micro_batch_count,
            left.sample_count + right.sample_count,
            left.weight_int + right.weight_int,
            {f: left.grad_sum_int[f] + right.grad_sum_int[f] for f in FEATURE_FIELDS},
        )

    def accumulate_micro_batch(
        self, samples: Sequence[RescaledSample], arbiter_report: ArbiterBatchReport | None = None
    ) -> GradientBuffer:
        self._buffer = self.merge_buffers(
            self._buffer, self.compute_micro_batch_buffer(samples, arbiter_report=arbiter_report)
        )
        return self._buffer

    def accumulate_buffer(self, external: GradientBuffer) -> GradientBuffer:
        if external.epoch_id != self._spec.epoch_id:
            raise EpochMismatchError(f"Buffer epoch {external.epoch_id!r} != {self._spec.epoch_id!r}")
        self._buffer = self.merge_buffers(self._buffer, external)
        return self._buffer

    def apply_accumulated_step(self) -> RankerStepResult:
        before = dict(self._weights)
        if self._buffer.is_empty():
            return RankerStepResult(
                self._spec.epoch_id, self._step_count, 0, 0.0, 0.0, False,
                before, dict(self._weights), {f: 0.0 for f in FEATURE_FIELDS},
            )
        with localcontext() as ctx:
            ctx.prec = 60
            w_dec = Decimal(self._buffer.weight_int)
            total_w = float(w_dec / _DECIMAL_SCALE)
            reg_g = {
                f: float(Decimal(self._buffer.grad_sum_int[f]) / w_dec) + 2.0 * self._spec.l2_lambda * self._weights[f]
                for f in FEATURE_FIELDS
            }
        raw_norm = math.sqrt(sum(v * v for v in reg_g.values()))
        clipped = raw_norm > self._spec.clip_norm and raw_norm > 0.0
        scale = (self._spec.clip_norm / raw_norm) if clipped else 1.0
        applied = {f: reg_g[f] * scale for f in FEATURE_FIELDS}
        self._weights = {f: self._weights[f] - self._spec.learning_rate * applied[f] for f in FEATURE_FIELDS}
        samples_applied = self._buffer.sample_count
        self._step_count += 1
        self._buffer = self._empty_buffer(self._spec.epoch_id)
        return RankerStepResult(
            self._spec.epoch_id, self._step_count, samples_applied, total_w,
            raw_norm, clipped, before, dict(self._weights), applied,
        )

    def rank_candidates(self, summary: ShardReductionSummary) -> tuple[RankedMixCandidate, ...]:
        mix_means = summary.mix_feature_means()
        scored = [
            (self.score_features(mix_means[mid]), mid, snap.count, snap.total_weight, snap.mean)
            for mid in sorted(mix_means)
            for snap in (summary.mix_target_moments[mid].finalize(),)
            if snap.count > 0 and snap.total_weight > 0.0
        ]
        scored.sort(key=lambda item: (-round(item[0], 12), item[1]))
        return tuple(
            RankedMixCandidate(idx, mid, score, cnt, eff_w, mean_t, self._spec.epoch_id)
            for idx, (score, mid, cnt, eff_w, mean_t) in enumerate(scored, start=1)
        )
