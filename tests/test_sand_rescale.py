"""Unit tests for sand_rescale versioned scaling, sentinel isolation, and extreme guards."""

from __future__ import annotations

import math
import unittest

from arena_turf_opt.paddock_feed import (
    FEATURE_FIELDS,
    PaddockObservation,
    build_sample_paddock_records,
)
from arena_turf_opt.pipeline import load_default_configs
from arena_turf_opt.sand_rescale import SandRescaleService


class TestSandRescale(unittest.TestCase):
    def setUp(self) -> None:
        mixes_cfg, _ = load_default_configs()
        self.spec = SandRescaleService.spec_from_config(mixes_cfg, rule_epoch="epoch-test-v1")
        self.svc = SandRescaleService(default_spec=self.spec)

    def test_missing_and_sentinel_values_are_isolated_to_zero_without_pollution(self) -> None:
        obs = PaddockObservation(
            record_id="obs-sent",
            arena_id="arena-1",
            shard_id="shard-1",
            mix_id="mix-a",
            observed_at=1_700_000_000,
            sand_mesh_mm=-999.0,
            felt_ratio_pct=-9999.0,
            moisture_pct=None,
            rebound_kn=float("nan"),
            shear_mpa=float("inf"),
            drain_mmh=48.0,
        )
        sample = self.svc.transform_observation(obs)
        for fname in ("sand_mesh_mm", "felt_ratio_pct", "moisture_pct", "rebound_kn", "shear_mpa"):
            self.assertTrue(sample.missing_mask[fname])
            self.assertEqual(sample.features[fname], 0.0)
        self.assertFalse(sample.missing_mask["drain_mmh"])

    def test_extreme_large_and_tiny_scales_remain_finite_and_bounded(self) -> None:
        obs = PaddockObservation(
            record_id="obs-ext",
            arena_id="arena-1",
            shard_id="shard-1",
            mix_id="mix-a",
            observed_at=1_700_000_010,
            sand_mesh_mm=1e120,
            felt_ratio_pct=-1e120,
            moisture_pct=1e-120,
            rebound_kn=-1e-120,
            shear_mpa=0.42,
            drain_mmh=48.0,
        )
        sample = self.svc.transform_observation(obs)
        for fname in FEATURE_FIELDS:
            val = sample.features[fname]
            self.assertTrue(math.isfinite(val))
            self.assertLessEqual(abs(val), self.spec.clamp_limit)
        self.assertTrue(sample.extreme_mask["sand_mesh_mm"])
        self.assertTrue(sample.extreme_mask["felt_ratio_pct"])
        self.assertTrue(sample.extreme_mask["moisture_pct"])
        self.assertTrue(sample.extreme_mask["rebound_kn"])
        self.assertGreater(sample.features["sand_mesh_mm"], 0.0)
        self.assertLess(sample.features["felt_ratio_pct"], 0.0)

    def test_zero_variance_column_protection_returns_zero_cleanly(self) -> None:
        constant_rows = [
            PaddockObservation(
                record_id=f"c-{i}",
                arena_id="arena-const",
                shard_id="shard-c",
                mix_id="mix-a",
                observed_at=1_700_000_000 + i,
                sand_mesh_mm=0.22,
                felt_ratio_pct=4.5,
                moisture_pct=13.0,
                rebound_kn=70.0 + i * 2.0,
                shear_mpa=0.45,
                drain_mmh=50.0,
            )
            for i in range(6)
        ]
        fitted = self.svc.fit_spec(constant_rows, rule_epoch="epoch-zvar")
        self.assertTrue(fitted.baselines["sand_mesh_mm"].zero_variance)
        self.assertFalse(fitted.baselines["rebound_kn"].zero_variance)

        samples, summary = self.svc.transform_batch(constant_rows, fitted)
        self.assertEqual(len(samples), 6)
        self.assertIn("sand_mesh_mm", summary.zero_var_fields)
        for sample in samples:
            self.assertEqual(sample.features["sand_mesh_mm"], 0.0)
            self.assertTrue(sample.zero_var_mask["sand_mesh_mm"])

    def test_fit_spec_excludes_sentinels_padding_and_extreme_spikes(self) -> None:
        clean = build_sample_paddock_records(count=12)
        polluted = list(clean) + [
            PaddockObservation(
                record_id="bad-pad", arena_id="a", shard_id="s", mix_id="m", observed_at=1,
                sand_mesh_mm=500.0, felt_ratio_pct=500.0, is_padding=True,
            ),
            PaddockObservation(
                record_id="bad-sent", arena_id="a", shard_id="s", mix_id="m", observed_at=2,
                sand_mesh_mm=-999.0, felt_ratio_pct=1e120, moisture_pct=-9999.0,
                rebound_kn=1e120, shear_mpa=float("nan"), drain_mmh=99999.0,
            ),
        ]
        spec_clean = self.svc.fit_spec(clean, rule_epoch="epoch-fit")
        spec_polluted = self.svc.fit_spec(polluted, rule_epoch="epoch-fit")
        for fname in FEATURE_FIELDS:
            self.assertAlmostEqual(
                spec_clean.baselines[fname].median,
                spec_polluted.baselines[fname].median,
                places=12,
            )
            self.assertAlmostEqual(
                spec_clean.baselines[fname].scale,
                spec_polluted.baselines[fname].scale,
                places=12,
            )

    def test_transform_batch_skips_padding_records_and_tracks_summary(self) -> None:
        records = build_sample_paddock_records(count=4)
        records.append(
            PaddockObservation(
                record_id="pad-slot", arena_id="a", shard_id="s", mix_id="m",
                observed_at=10, is_padding=True, sample_weight=0.0,
            )
        )
        samples, summary = self.svc.transform_batch(records)
        self.assertEqual(summary.processed_count, 4)
        self.assertEqual(summary.skipped_padding_count, 1)
        self.assertEqual(len(samples), 4)

    def test_rule_epoch_tag_propagates_to_rescaled_samples(self) -> None:
        records = build_sample_paddock_records(count=3)
        custom_spec = self.svc.fit_spec(records, rule_epoch="epoch-2027-spring")
        samples, summary = self.svc.transform_batch(records, custom_spec)
        self.assertEqual(summary.rule_epoch, "epoch-2027-spring")
        self.assertTrue(all(s.rule_epoch == "epoch-2027-spring" for s in samples))

    def test_missing_spec_raises_clear_value_error(self) -> None:
        bare = SandRescaleService()
        rec = build_sample_paddock_records(count=1)[0]
        with self.assertRaises(ValueError):
            bare.transform_observation(rec)


if __name__ == "__main__":
    unittest.main()
