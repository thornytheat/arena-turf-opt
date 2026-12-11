"""Unit tests for felt_reducer fixed-point integer accumulation and shard invariance."""

from __future__ import annotations

import random
import unittest

from arena_turf_opt.felt_reducer import (
    FeltReducerService,
    FixedMomentAccumulator,
    float_to_fixed_int,
)
from arena_turf_opt.paddock_feed import FEATURE_FIELDS, build_sample_paddock_records
from arena_turf_opt.pipeline import load_default_configs
from arena_turf_opt.sand_rescale import SandRescaleService


class TestFeltReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.reducer = FeltReducerService()
        mixes_cfg, _ = load_default_configs()
        self.scaler_spec = SandRescaleService.spec_from_config(mixes_cfg)
        self.rescaler = SandRescaleService(default_spec=self.scaler_spec)

    def test_large_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        base = 1_000_000_000.0
        # Exact binary-representable deltas around 1e9: naive E[x^2]-E[x]^2 collapses completely
        deltas = [0.125, 0.25, 0.375, 0.5, 0.625]
        series = [base + d for d in deltas]
        snap = self.reducer.reduce_scalar_series(series)
        self.assertAlmostEqual(snap.mean, base + 0.375, places=12)
        self.assertAlmostEqual(snap.variance, 0.03125, places=15)
        self.assertGreater(snap.std, 0.0)

    def test_accumulator_merge_is_exact_associative_and_commutative(self) -> None:
        vals_a = [1e9 + 0.0001, 1e9 + 0.0004, 1e9 + 0.0009]
        vals_b = [1e9 + 0.0002, 1e9 + 0.0007]
        vals_c = [1e9 + 0.0003, 1e9 + 0.0005, 1e9 + 0.0008]

        def build_acc(seq: list[float]) -> FixedMomentAccumulator:
            acc = FixedMomentAccumulator()
            for v in seq:
                acc = self.reducer.add_point(acc, v, 1.25)
            return acc

        a, b, c = build_acc(vals_a), build_acc(vals_b), build_acc(vals_c)
        left_assoc = self.reducer.merge_accumulators(self.reducer.merge_accumulators(a, b), c)
        right_assoc = self.reducer.merge_accumulators(a, self.reducer.merge_accumulators(b, c))
        commuted = self.reducer.merge_accumulators(self.reducer.merge_accumulators(c, a), b)

        self.assertEqual(left_assoc, right_assoc)
        self.assertEqual(left_assoc, commuted)
        self.assertEqual(left_assoc.finalize(), commuted.finalize())

    def test_single_micro_full_shuffled_and_sharded_summaries_match_exactly(self) -> None:
        raw = build_sample_paddock_records(count=20)
        samples, _ = self.rescaler.transform_batch(raw)

        full = self.reducer.reduce_samples(samples)
        single = self.reducer.merge_summaries([self.reducer.reduce_samples([s]) for s in samples])
        micro = self.reducer.merge_summaries(
            [self.reducer.reduce_samples(samples[i : i + 3]) for i in range(0, len(samples), 3)]
        )
        shuffled_samples = list(samples)
        random.Random(99).shuffle(shuffled_samples)
        shuffled = self.reducer.reduce_samples(shuffled_samples)

        shards: dict[str, list] = {}
        for s in samples:
            shards.setdefault(s.shard_id, []).append(s)
        sharded = self.reducer.merge_summaries(
            [self.reducer.reduce_samples(shards[sid]) for sid in reversed(sorted(shards))]
        )

        ref_snaps = full.feature_snapshots()
        for other in (single, micro, shuffled, sharded):
            self.assertEqual(other.active_count, full.active_count)
            self.assertEqual(other.total_weight_int, full.total_weight_int)
            snaps = other.feature_snapshots()
            for fname in FEATURE_FIELDS:
                self.assertEqual(snaps[fname].mean, ref_snaps[fname].mean)
                self.assertEqual(snaps[fname].variance, ref_snaps[fname].variance)

    def test_weighted_scalar_reduction_matches_analytical_formula(self) -> None:
        values = [10.0, 20.0, 40.0]
        weights = [1.0, 2.0, 1.0]
        snap = self.reducer.reduce_scalar_series(values, weights)
        # weighted mean = (10 + 40 + 40)/4 = 22.5
        # weighted var = (1*156.25 + 2*6.25 + 1*306.25)/4 = 118.75
        self.assertAlmostEqual(snap.mean, 22.5, places=12)
        self.assertAlmostEqual(snap.variance, 118.75, places=12)

    def test_empty_accumulator_and_zero_weight_points_are_safe(self) -> None:
        empty = FixedMomentAccumulator()
        snap = empty.finalize()
        self.assertEqual(snap.count, 0)
        self.assertEqual(snap.mean, 0.0)
        self.assertEqual(snap.variance, 0.0)
        unchanged = self.reducer.add_point(empty, 12.34, weight=0.0)
        self.assertTrue(unchanged.is_empty())

    def test_accumulator_serialization_roundtrip_preserves_exact_integers(self) -> None:
        acc = FixedMomentAccumulator()
        for v in (1e9 + 0.123456, 1e9 + 0.654321):
            acc = self.reducer.add_point(acc, v, 0.75)
        restored = FixedMomentAccumulator.from_dict(acc.to_dict())
        self.assertEqual(restored, acc)
        self.assertEqual(restored.finalize(), acc.finalize())

    def test_float_to_fixed_int_rejects_non_finite_values(self) -> None:
        with self.assertRaises(ValueError):
            float_to_fixed_int(float("nan"))
        with self.assertRaises(ValueError):
            float_to_fixed_int(float("inf"))


if __name__ == "__main__":
    unittest.main()
