"""Unit tests for hoof_arbiter physical safety bounds and CSI5* long-tail protection."""

from __future__ import annotations

import unittest

from arena_turf_opt.hoof_arbiter import ArenaSafetyBounds, HoofArbiterService
from arena_turf_opt.paddock_feed import PaddockObservation


class TestHoofArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.bounds = ArenaSafetyBounds()
        self.arbiter = HoofArbiterService(bounds=self.bounds)

    def test_waterlogged_compacted_record_is_quarantined(self) -> None:
        obs = PaddockObservation(
            record_id="mud-1", arena_id="a1", shard_id="s-mud", mix_id="mix-a",
            observed_at=100, moisture_pct=27.5, drain_mmh=8.0, shear_mpa=1.15, rebound_kn=50.0,
        )
        verdict = self.arbiter.evaluate_record(obs)
        self.assertTrue(verdict.quarantined)
        self.assertEqual(verdict.effective_weight, 0.0)
        self.assertEqual(verdict.reason, "waterlogged_compacted_quarantine")

    def test_csi5_high_rebound_long_tail_venue_is_preserved(self) -> None:
        obs = PaddockObservation(
            record_id="csi5-1", arena_id="grand-prix", shard_id="s-csi5", mix_id="mix-jump",
            observed_at=200, moisture_pct=13.4, drain_mmh=58.0, shear_mpa=0.49,
            rebound_kn=155.0, event_tier="CSI5_STAR", sample_weight=1.0,
        )
        verdict = self.arbiter.evaluate_record(obs)
        self.assertFalse(verdict.quarantined)
        self.assertTrue(verdict.csi5_protected)
        self.assertGreaterEqual(verdict.trust_weight, self.bounds.csi5_min_trust_floor)
        self.assertEqual(verdict.reason, "csi5_high_rebound_preserved")

    def test_standard_tier_drop_hammer_spike_is_damped_or_quarantined(self) -> None:
        damped_obs = PaddockObservation(
            record_id="std-spike", arena_id="a2", shard_id="s-std", mix_id="mix-a",
            observed_at=300, moisture_pct=13.0, drain_mmh=50.0, shear_mpa=0.42,
            rebound_kn=148.0, event_tier="STANDARD",
        )
        extreme_obs = PaddockObservation(
            record_id="std-huge", arena_id="a2", shard_id="s-std", mix_id="mix-a",
            observed_at=301, moisture_pct=13.0, drain_mmh=50.0, shear_mpa=0.42,
            rebound_kn=195.0, event_tier="STANDARD",
        )
        v1 = self.arbiter.evaluate_record(damped_obs)
        v2 = self.arbiter.evaluate_record(extreme_obs)
        self.assertFalse(v1.csi5_protected)
        self.assertAlmostEqual(v1.trust_weight, self.bounds.damped_trust_weight)
        self.assertTrue(v2.quarantined)
        self.assertEqual(v2.effective_weight, 0.0)

    def test_csi5_exceeding_physical_safety_ceiling_is_still_quarantined(self) -> None:
        unsafe_csi5 = PaddockObservation(
            record_id="csi5-unsafe", arena_id="grand-prix", shard_id="s-csi5", mix_id="mix-jump",
            observed_at=400, moisture_pct=13.0, drain_mmh=55.0, shear_mpa=0.45,
            rebound_kn=185.0, event_tier="CSI5_STAR",
        )
        verdict = self.arbiter.evaluate_record(unsafe_csi5)
        self.assertTrue(verdict.quarantined)
        self.assertFalse(verdict.csi5_protected)

    def test_shard_level_quarantine_isolates_corrupted_shard_without_harming_healthy(self) -> None:
        rows = [
            PaddockObservation(
                record_id="b1", arena_id="bad", shard_id="shard-bad", mix_id="m1",
                observed_at=10, moisture_pct=28.0, drain_mmh=7.0, rebound_kn=50.0, shear_mpa=0.4,
            ),
            PaddockObservation(
                record_id="b2", arena_id="bad", shard_id="shard-bad", mix_id="m1",
                observed_at=11, moisture_pct=14.0, drain_mmh=40.0, rebound_kn=70.0, shear_mpa=0.4,
            ),
            PaddockObservation(
                record_id="g1", arena_id="good", shard_id="shard-good", mix_id="m2",
                observed_at=12, moisture_pct=13.5, drain_mmh=52.0, rebound_kn=72.0, shear_mpa=0.42,
            ),
        ]
        report = self.arbiter.arbitrate_batch(rows, shard_quarantine_ratio=0.5)
        self.assertIn("shard-bad", report.quarantined_shards)
        self.assertNotIn("shard-good", report.quarantined_shards)
        self.assertTrue(report.verdicts_by_id["b2"].quarantined)
        self.assertFalse(report.verdicts_by_id["g1"].quarantined)
        self.assertEqual(report.active_record_count, 1)

    def test_csi5_shard_is_not_escalated_to_shard_quarantine(self) -> None:
        rows = [
            PaddockObservation(
                record_id="c1", arena_id="gp", shard_id="shard-gp", mix_id="m1",
                observed_at=10, moisture_pct=12.8, drain_mmh=60.0, rebound_kn=152.0,
                shear_mpa=0.46, event_tier="CSI5_STAR",
            ),
            PaddockObservation(
                record_id="c2", arena_id="gp", shard_id="shard-gp", mix_id="m1",
                observed_at=11, moisture_pct=13.2, drain_mmh=58.0, rebound_kn=149.0,
                shear_mpa=0.45, event_tier="CSI5_STAR",
            ),
        ]
        report = self.arbiter.arbitrate_batch(rows)
        self.assertEqual(report.quarantined_shards, ())
        self.assertEqual(report.protected_csi5_ids, ("c1", "c2"))
        self.assertEqual(report.active_record_count, 2)


if __name__ == "__main__":
    unittest.main()
