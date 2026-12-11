"""Unit tests for bounce_ranker micro-batch accumulation, epoch lock, clipping, and ranking."""

from __future__ import annotations

import math
import unittest

from arena_turf_opt.bounce_ranker import (
    BounceRankerService,
    EpochMismatchError,
    RuleEpochSpec,
)
from arena_turf_opt.felt_reducer import FeltReducerService
from arena_turf_opt.paddock_feed import (
    FEATURE_FIELDS,
    PaddockObservation,
    build_sample_paddock_records,
)
from arena_turf_opt.pipeline import load_default_configs
from arena_turf_opt.sand_rescale import SandRescaleService


class TestBounceRanker(unittest.TestCase):
    def setUp(self) -> None:
        mixes_cfg, _ = load_default_configs()
        self.spec_v1 = RuleEpochSpec(
            epoch_id="epoch-v1",
            initial_weights=mixes_cfg["initial_weights"],
            l2_lambda=0.015,
            learning_rate=0.08,
            clip_norm=2.5,
        )
        self.spec_v2 = RuleEpochSpec(
            epoch_id="epoch-v2",
            initial_weights={fname: 0.1 for fname in FEATURE_FIELDS},
            l2_lambda=0.02,
            learning_rate=0.05,
            clip_norm=1.5,
        )
        self.scaler_v1 = SandRescaleService.spec_from_config(mixes_cfg, rule_epoch="epoch-v1")
        self.scaler_v2 = SandRescaleService.spec_from_config(mixes_cfg, rule_epoch="epoch-v2")
        self.rescaler = SandRescaleService()
        self.reducer = FeltReducerService()

    def test_micro_batch_accumulation_equals_full_batch_step_exactly(self) -> None:
        raw = build_sample_paddock_records(count=18)
        samples, _ = self.rescaler.transform_batch(raw, self.scaler_v1)

        ranker_full = BounceRankerService(self.spec_v1)
        ranker_full.accumulate_micro_batch(samples)
        step_full = ranker_full.apply_accumulated_step()

        ranker_micro = BounceRankerService(self.spec_v1)
        for idx in range(0, len(samples), 4):
            ranker_micro.accumulate_micro_batch(samples[idx : idx + 4])
        step_micro = ranker_micro.apply_accumulated_step()

        self.assertEqual(step_full.samples_applied, step_micro.samples_applied)
        self.assertEqual(step_full.raw_grad_norm, step_micro.raw_grad_norm)
        for fname in FEATURE_FIELDS:
            self.assertEqual(step_full.weights_after[fname], step_micro.weights_after[fname])

    def test_epoch_mismatch_raises_without_corrupting_active_buffer(self) -> None:
        raw = build_sample_paddock_records(count=6)
        samples_v1, _ = self.rescaler.transform_batch(raw[:3], self.scaler_v1)
        samples_v2, _ = self.rescaler.transform_batch(raw[3:], self.scaler_v2)

        ranker = BounceRankerService(self.spec_v1)
        ranker.accumulate_micro_batch(samples_v1)
        buf_before = ranker.buffer
        with self.assertRaises(EpochMismatchError):
            ranker.accumulate_micro_batch(samples_v2)
        self.assertEqual(ranker.buffer, buf_before)

    def test_reset_for_epoch_forcibly_clears_stale_gradient_buffer(self) -> None:
        raw = build_sample_paddock_records(count=6)
        samples_v1, _ = self.rescaler.transform_batch(raw[:3], self.scaler_v1)
        ranker = BounceRankerService(self.spec_v1)
        ranker.accumulate_micro_batch(samples_v1)
        self.assertGreater(ranker.buffer.sample_count, 0)

        ranker.reset_for_epoch(self.spec_v2)
        self.assertEqual(ranker.epoch_id, "epoch-v2")
        self.assertTrue(ranker.buffer.is_empty())
        self.assertEqual(ranker.step_count, 0)
        self.assertEqual(ranker.weights, dict(self.spec_v2.initial_weights))

    def test_gradient_norm_clipping_caps_large_update_step(self) -> None:
        tight_spec = RuleEpochSpec(
            epoch_id="epoch-clip",
            initial_weights={fname: 4.0 for fname in FEATURE_FIELDS},
            l2_lambda=0.0,
            learning_rate=0.1,
            clip_norm=0.5,
        )
        scaler = SandRescaleService.spec_from_config(
            load_default_configs()[0], rule_epoch="epoch-clip"
        )
        extreme_rows = [
            PaddockObservation(
                record_id="big-1", arena_id="a1", shard_id="s1", mix_id="m1",
                observed_at=100, sand_mesh_mm=0.80, felt_ratio_pct=13.0,
                moisture_pct=30.0, rebound_kn=160.0, shear_mpa=1.2, drain_mmh=140.0,
                target_elasticity=0.0,
            )
        ]
        samples, _ = self.rescaler.transform_batch(extreme_rows, scaler)
        ranker = BounceRankerService(tight_spec)
        ranker.accumulate_micro_batch(samples)
        step = ranker.apply_accumulated_step()
        self.assertTrue(step.clipped)
        applied_norm = math.sqrt(sum(v * v for v in step.applied_gradient.values()))
        self.assertAlmostEqual(applied_norm, 0.5, places=10)

    def test_deterministic_tie_breaking_orders_equal_scores_by_mix_id(self) -> None:
        zero_spec = RuleEpochSpec(
            epoch_id="epoch-tie",
            initial_weights={fname: 0.0 for fname in FEATURE_FIELDS},
        )
        scaler = SandRescaleService.spec_from_config(
            load_default_configs()[0], rule_epoch="epoch-tie"
        )
        rows = [
            PaddockObservation(
                record_id=f"tie-{idx}", arena_id="a1", shard_id="s1", mix_id=mix_id,
                observed_at=100 + idx, sand_mesh_mm=0.24, felt_ratio_pct=4.2,
                moisture_pct=13.5, rebound_kn=68.0, shear_mpa=0.42, drain_mmh=48.0,
            )
            for idx, mix_id in enumerate(("mix-zeta", "mix-alpha", "mix-mid"))
        ]
        samples, _ = self.rescaler.transform_batch(rows, scaler)
        summary = self.reducer.reduce_samples(samples)
        ranker = BounceRankerService(zero_spec)
        ranked = ranker.rank_candidates(summary)
        self.assertEqual([c.mix_id for c in ranked], ["mix-alpha", "mix-mid", "mix-zeta"])
        self.assertEqual([c.rank for c in ranked], [1, 2, 3])

    def test_merge_shard_gradient_buffers_matches_direct_accumulation(self) -> None:
        raw = build_sample_paddock_records(count=12)
        samples, _ = self.rescaler.transform_batch(raw, self.scaler_v1)

        ranker_a = BounceRankerService(self.spec_v1)
        b1 = ranker_a.compute_micro_batch_buffer(samples[:5])
        b2 = ranker_a.compute_micro_batch_buffer(samples[5:])
        ranker_a.accumulate_buffer(ranker_a.merge_buffers(b2, b1))
        step_a = ranker_a.apply_accumulated_step()

        ranker_b = BounceRankerService(self.spec_v1)
        ranker_b.accumulate_micro_batch(samples)
        step_b = ranker_b.apply_accumulated_step()

        self.assertEqual(step_a.weights_after, step_b.weights_after)

    def test_empty_step_is_noop_and_preserves_weights(self) -> None:
        ranker = BounceRankerService(self.spec_v1)
        step = ranker.apply_accumulated_step()
        self.assertEqual(step.samples_applied, 0)
        self.assertEqual(step.step_index, 0)
        self.assertEqual(step.weights_before, step.weights_after)


if __name__ == "__main__":
    unittest.main()
