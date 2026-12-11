"""Versioned feature scaling with sentinel isolation, extreme-scale mapping, and zero-var guards."""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

from arena_turf_opt.paddock_feed.contracts import FEATURE_FIELDS, PaddockObservation

from .contracts import FeatureBaseline, RescaleBatchSummary, RescaledSample, ScalerSpec


class SandRescaleService:
    """Transforms raw footing observations into finite, epoch-versioned feature vectors."""

    def __init__(self, default_spec: ScalerSpec | None = None) -> None:
        self._default_spec = default_spec

    @staticmethod
    def spec_from_config(
        config: Mapping[str, Any],
        rule_epoch: str | None = None,
        schema_version: str = "footing-v1",
    ) -> ScalerSpec:
        epoch = rule_epoch or str(config.get("default_epoch", "epoch-2026-q4-v1"))
        raw_baselines = config.get("scaler_baselines", {})
        baselines = {
            fname: FeatureBaseline(
                field_name=fname, median=float(raw_baselines[fname]["median"]),
                scale=float(raw_baselines[fname]["scale"]),
                min_valid=float(raw_baselines[fname]["min_valid"]),
                max_valid=float(raw_baselines[fname]["max_valid"]),
                zero_variance=abs(float(raw_baselines[fname]["scale"])) < 1e-12,
            )
            for fname in FEATURE_FIELDS
        }
        sentinels = tuple(float(v) for v in config.get("sentinel_values", (-999.0, -9999.0, 99999.0)))
        return ScalerSpec(epoch, schema_version, baselines, sentinel_values=sentinels)

    @staticmethod
    def is_missing_or_sentinel(value: float | None, sentinels: Sequence[float]) -> bool:
        if value is None or isinstance(value, bool):
            return True
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return True
        if not math.isfinite(fval):
            return True
        return any(abs(fval - m) <= 1e-9 * max(1.0, abs(m)) for m in sentinels)

    def fit_spec(
        self,
        observations: Sequence[PaddockObservation],
        rule_epoch: str,
        schema_version: str = "footing-fitted-v1",
        sentinel_values: Sequence[float] = (-999.0, -9999.0, 99999.0),
        extreme_threshold: float = 1e6,
        zero_var_eps: float = 1e-12,
    ) -> ScalerSpec:
        sentinels = tuple(float(v) for v in sentinel_values)
        baselines: dict[str, FeatureBaseline] = {}
        for fname in FEATURE_FIELDS:
            valid_vals = sorted(
                float(obs.feature_map()[fname])  # type: ignore[arg-type]
                for obs in observations
                if not obs.is_padding
                and obs.sample_weight > 0.0
                and not self.is_missing_or_sentinel(obs.feature_map()[fname], sentinels)
                and abs(float(obs.feature_map()[fname])) < extreme_threshold  # type: ignore[arg-type]
            )
            if not valid_vals:
                baselines[fname] = FeatureBaseline(fname, 0.0, 0.0, 0.0, 0.0, zero_variance=True)
                continue
            med = float(statistics.median(valid_vals))
            mad = float(statistics.median(abs(v - med) for v in valid_vals)) * 1.4826
            span = valid_vals[-1] - valid_vals[0]
            if span < zero_var_eps:
                scale_val, zero_var = 0.0, True
            elif mad >= zero_var_eps:
                scale_val, zero_var = mad, False
            else:
                scale_val = max(span / 4.0, 0.0)
                zero_var = scale_val < zero_var_eps
            baselines[fname] = FeatureBaseline(
                fname, med, scale_val, valid_vals[0], valid_vals[-1], zero_variance=zero_var
            )
        return ScalerSpec(
            rule_epoch, schema_version, baselines, sentinels, extreme_threshold, 1e-12, zero_var_eps
        )

    def _scale_single_value(
        self, raw: float | None, baseline: FeatureBaseline, spec: ScalerSpec
    ) -> tuple[float, bool, bool, bool]:
        if self.is_missing_or_sentinel(raw, spec.sentinel_values):
            return 0.0, True, False, baseline.zero_variance
        fval = float(raw)  # type: ignore[arg-type]
        if baseline.zero_variance or abs(baseline.scale) < spec.zero_var_eps:
            is_ext = abs(fval) >= spec.extreme_threshold or (
                0.0 < abs(fval) <= spec.tiny_threshold and abs(baseline.median) > spec.tiny_threshold
            )
            return 0.0, False, is_ext, True
        if abs(fval) >= spec.extreme_threshold:
            sign = 1.0 if fval > 0.0 else -1.0
            comp = sign * (6.0 + math.log10(max(abs(fval) / spec.extreme_threshold, 1.0)) * 0.04)
            return max(-spec.clamp_limit, min(spec.clamp_limit, comp)), False, True, False
        if 0.0 < abs(fval) <= spec.tiny_threshold and abs(baseline.median) > spec.tiny_threshold:
            z_tiny = (0.0 - baseline.median) / baseline.scale
            return max(-spec.clamp_limit, min(spec.clamp_limit, z_tiny)), False, True, False
        z_score = (fval - baseline.median) / baseline.scale
        if not math.isfinite(z_score):
            return 0.0, True, True, False
        return max(-spec.clamp_limit, min(spec.clamp_limit, z_score)), False, False, False

    def transform_observation(
        self, obs: PaddockObservation, spec: ScalerSpec | None = None
    ) -> RescaledSample:
        active_spec = spec or self._default_spec
        if active_spec is None:
            raise ValueError("ScalerSpec must be supplied either to constructor or transform call")
        raw_map = obs.feature_map()
        scaled: dict[str, float] = {}
        missing_mask: dict[str, bool] = {}
        extreme_mask: dict[str, bool] = {}
        zero_var_mask: dict[str, bool] = {}
        for fname in FEATURE_FIELDS:
            val, is_miss, is_ext, is_zvar = self._scale_single_value(
                raw_map[fname], active_spec.baselines[fname], active_spec
            )
            scaled[fname] = val
            missing_mask[fname] = is_miss
            extreme_mask[fname] = is_ext
            zero_var_mask[fname] = is_zvar
        target = float(obs.target_elasticity)
        target = max(0.0, min(1.0, target if math.isfinite(target) else 0.5))
        return RescaledSample(
            record_id=obs.record_id, canonical_key=obs.canonical_key(), arena_id=obs.arena_id,
            shard_id=obs.shard_id, mix_id=obs.mix_id, event_tier=obs.event_tier,
            rule_epoch=active_spec.rule_epoch, features=scaled, missing_mask=missing_mask,
            extreme_mask=extreme_mask, zero_var_mask=zero_var_mask,
            target_elasticity=target, sample_weight=float(obs.sample_weight),
        )

    def transform_batch(
        self, observations: Sequence[PaddockObservation], spec: ScalerSpec | None = None
    ) -> tuple[list[RescaledSample], RescaleBatchSummary]:
        active_spec = spec or self._default_spec
        if active_spec is None:
            raise ValueError("ScalerSpec must be supplied either to constructor or transform_batch")
        outputs: list[RescaledSample] = []
        skipped_padding = sentinel_count = extreme_count = 0
        zero_var_set: set[str] = set()
        for obs in observations:
            if obs.is_padding or not math.isfinite(obs.sample_weight) or obs.sample_weight <= 0.0:
                skipped_padding += 1
                continue
            sample = self.transform_observation(obs, active_spec)
            outputs.append(sample)
            sentinel_count += sum(1 for f in sample.missing_mask.values() if f)
            extreme_count += sum(1 for f in sample.extreme_mask.values() if f)
            zero_var_set.update(k for k, v in sample.zero_var_mask.items() if v)
        return outputs, RescaleBatchSummary(
            active_spec.rule_epoch, len(outputs), skipped_padding,
            sentinel_count, extreme_count, tuple(sorted(zero_var_set)),
        )
