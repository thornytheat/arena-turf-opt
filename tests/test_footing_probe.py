"""Unit tests for footing_probe five-state equivalence, residual reconciliation, and benchmark."""

from __future__ import annotations

import unittest

from arena_turf_opt.bounce_ranker import RankedMixCandidate, RuleEpochSpec
from arena_turf_opt.footing_probe import FootingProbeService
from arena_turf_opt.hoof_arbiter import ArenaSafetyBounds
from arena_turf_opt.paddock_feed import PaddockObservation, build_sample_paddock_records
from arena_turf_opt.pipeline import load_default_configs
from arena_turf_opt.sand_rescale import SandRescaleService


class TestFootingProbe(unittest.TestCase):
    def setUp(self) -> None:
        mixes_cfg, bounds_cfg = load_default_configs()
        self.scaler_spec = SandRescaleService.spec_from_config(mixes_cfg)
        self.ranker_spec = RuleEpochSpec(
            epoch_id=self.scaler_spec.rule_epoch,
            initial_weights=mixes_cfg["initial_weights"],
            l2_lambda=float(mixes_cfg["l2_lambda"]),
            learning_rate=float(mixes_cfg["learning_rate"]),
            clip_norm=float(mixes_cfg["clip_norm"]),
        )
        self.bounds = ArenaSafetyBounds.from_config(bounds_cfg)
        self.probe = FootingProbeService()

    def test_five_state_equivalence_passes_with_zero_drift_on_clean_batch(self) -> None:
        records = build_sample_paddock_records(count=24, include_csi5=True)
        report = self.probe.verify_five_state_equivalence(
            observations=records,
            scaler_spec=self.scaler_spec,
            ranker_spec=self.ranker_spec,
            safety_bounds=self.bounds,
            micro_batch_size=3,
            tolerance=1e-12,
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_moment_mean_residual, 1e-12)
        self.assertLessEqual(report.max_moment_var_residual, 1e-12)
        self.assertLessEqual(report.max_weight_residual, 1e-12)
        self.assertLessEqual(report.max_score_residual, 1e-12)
        self.assertEqual(len(report.state_orders), 5)

    def test_five_state_equivalence_holds_with_padding_sentinels_and_outlier_shards(self) -> None:
        records = build_sample_paddock_records(count=18, include_csi5=True)
        records.extend(
            [
                PaddockObservation(
                    record_id="pad-99", arena_id="a-pad", shard_id="s-pad", mix_id="mix-pad",
                    observed_at=1_700_000_000, is_padding=True, sample_weight=0.0,
                ),
                PaddockObservation(
                    record_id="sent-99", arena_id="arena-north-01", shard_id="shard-north",
                    mix_id="mix-baltic-fine-42", observed_at=1_700_000_999,
                    sand_mesh_mm=-999.0, felt_ratio_pct=4.2, moisture_pct=13.4,
                    rebound_kn=70.0, shear_mpa=0.42, drain_mmh=50.0,
                ),
                PaddockObservation(
                    record_id="bad-shard-1", arena_id="arena-flood", shard_id="shard-flood",
                    mix_id="mix-coastal-balanced-38", observed_at=1_700_001_000,
                    sand_mesh_mm=0.25, felt_ratio_pct=3.8, moisture_pct=29.0,
                    rebound_kn=40.0, shear_mpa=1.2, drain_mmh=5.0,
                ),
            ]
        )
        report = self.probe.verify_five_state_equivalence(
            observations=records,
            scaler_spec=self.scaler_spec,
            ranker_spec=self.ranker_spec,
            safety_bounds=self.bounds,
            micro_batch_size=5,
            tolerance=1e-12,
        )
        self.assertTrue(report.passed)
        self.assertEqual(set(report.state_orders.values()), {report.reference_order})

    def test_reconcile_ranking_residuals_detects_rank_swaps_and_score_deltas(self) -> None:
        pre = [
            RankedMixCandidate(1, "mix-a", 0.80, 10, 10.0, 0.8, "ep-1"),
            RankedMixCandidate(2, "mix-b", 0.75, 10, 10.0, 0.7, "ep-1"),
        ]
        post = [
            RankedMixCandidate(1, "mix-b", 0.85, 10, 10.0, 0.7, "ep-1"),
            RankedMixCandidate(2, "mix-a", 0.78, 10, 10.0, 0.8, "ep-1"),
        ]
        rec = self.probe.reconcile_ranking_residuals(pre, post)
        self.assertFalse(rec.order_preserved)
        self.assertEqual(rec.rank_shifts["mix-a"], 1)
        self.assertEqual(rec.rank_shifts["mix-b"], -1)
        self.assertAlmostEqual(rec.score_deltas["mix-b"], 0.10, places=12)
        self.assertAlmostEqual(rec.max_abs_delta, 0.10, places=12)

    def test_reconcile_ranking_residuals_preserves_order_when_unchanged(self) -> None:
        ranked = [
            RankedMixCandidate(1, "mix-jump-pro-50", 0.91, 6, 6.0, 0.9, "ep-1"),
            RankedMixCandidate(2, "mix-baltic-fine-42", 0.74, 6, 6.0, 0.75, "ep-1"),
        ]
        rec = self.probe.reconcile_ranking_residuals(ranked, ranked)
        self.assertTrue(rec.order_preserved)
        self.assertEqual(rec.max_abs_delta, 0.0)
        self.assertEqual(rec.mean_abs_delta, 0.0)

    def test_throughput_benchmark_reports_linear_metrics_and_tracemalloc_peak(self) -> None:
        bench = self.probe.run_throughput_benchmark(
            paddocks=160,
            batch_size=16,
            scaler_spec=self.scaler_spec,
            ranker_spec=self.ranker_spec,
            safety_bounds=self.bounds,
        )
        self.assertEqual(bench.paddocks, 160)
        self.assertEqual(bench.batch_size, 16)
        self.assertGreater(bench.throughput_rec_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_kb, 0.0)
        self.assertGreater(bench.complexity_ratio, 0.0)

    def test_benchmark_rejects_nonpositive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.run_throughput_benchmark(
                paddocks=0,
                batch_size=8,
                scaler_spec=self.scaler_spec,
                ranker_spec=self.ranker_spec,
            )


if __name__ == "__main__":
    unittest.main()
