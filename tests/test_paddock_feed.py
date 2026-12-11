"""Unit tests for paddock_feed ingestion, curing-window clipping, masking, and sharding."""

from __future__ import annotations

import unittest

from arena_turf_opt.paddock_feed import (
    CuringWindow,
    PaddockFeedService,
    PaddockObservation,
    build_sample_paddock_records,
)


class TestPaddockFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PaddockFeedService(default_batch_size=4)

    def test_half_open_curing_window_boundary_clipping(self) -> None:
        window = CuringWindow(start_ts=1000, end_ts=2000)
        rows = [
            PaddockObservation("r-before", "a1", "s1", "mix-a", observed_at=999),
            PaddockObservation("r-start", "a1", "s1", "mix-a", observed_at=1000),
            PaddockObservation("r-mid", "a1", "s1", "mix-a", observed_at=1500),
            PaddockObservation("r-end", "a1", "s1", "mix-a", observed_at=2000),
            PaddockObservation("r-after", "a1", "s1", "mix-a", observed_at=2001),
        ]
        report = self.svc.ingest_batch(rows, window=window)
        kept_ids = [r.record_id for r in report.active_records]
        self.assertEqual(kept_ids, ["r-start", "r-mid"])
        self.assertEqual(report.clipped_before, 1)
        self.assertEqual(report.clipped_after, 2)

    def test_adjacent_curing_windows_never_double_count_boundary(self) -> None:
        w1 = CuringWindow(start_ts=1000, end_ts=2000)
        w2 = CuringWindow(start_ts=2000, end_ts=3000)
        boundary_row = PaddockObservation("r-edge", "a1", "s1", "mix-a", observed_at=2000)
        r1 = self.svc.ingest_batch([boundary_row], window=w1)
        r2 = self.svc.ingest_batch([boundary_row], window=w2)
        self.assertEqual(len(r1.active_records), 0)
        self.assertEqual(len(r2.active_records), 1)
        self.assertEqual(r2.active_records[0].record_id, "r-edge")

    def test_padding_and_nonpositive_weight_slots_are_masked(self) -> None:
        rows = [
            PaddockObservation("r-valid", "a1", "s1", "mix-a", observed_at=1100, sample_weight=1.5),
            PaddockObservation("r-pad", "a1", "s1", "mix-a", observed_at=1101, is_padding=True),
            PaddockObservation("r-zero", "a1", "s1", "mix-a", observed_at=1102, sample_weight=0.0),
            PaddockObservation("r-neg", "a1", "s1", "mix-a", observed_at=1103, sample_weight=-2.0),
        ]
        report = self.svc.ingest_batch(rows)
        self.assertEqual([r.record_id for r in report.active_records], ["r-valid"])
        self.assertEqual(report.padded_masked, 1)
        self.assertEqual(report.nonpositive_weight_masked, 2)

    def test_canonical_key_sorting_is_order_invariant(self) -> None:
        records = build_sample_paddock_records(count=12)
        rep_forward = self.svc.ingest_batch(records, micro_batch_size=3)
        rep_reverse = self.svc.ingest_batch(list(reversed(records)), micro_batch_size=3)
        self.assertEqual(
            [r.canonical_key() for r in rep_forward.active_records],
            [r.canonical_key() for r in rep_reverse.active_records],
        )

    def test_padded_micro_batch_slicing_tracks_active_mask(self) -> None:
        records = build_sample_paddock_records(count=5)
        report = self.svc.ingest_batch(records, micro_batch_size=4, pad_to_multiple=True)
        self.assertEqual(len(report.slices), 2)
        self.assertEqual(report.slices[0].active_count, 4)
        self.assertEqual(report.slices[0].padded_count, 0)
        self.assertEqual(report.slices[1].active_count, 1)
        self.assertEqual(report.slices[1].padded_count, 3)
        self.assertEqual(report.slices[1].active_mask, (True, False, False, False))

    def test_partition_by_shard_and_dict_roundtrip(self) -> None:
        records = build_sample_paddock_records(count=8)
        payloads = [r.to_dict() for r in records]
        report = self.svc.ingest_batch(payloads)
        by_shard = self.svc.partition_by_shard(report.active_records)
        self.assertEqual(sorted(by_shard.keys()), list(report.shards_seen))
        self.assertEqual(sum(len(v) for v in by_shard.values()), 8)
        with self.assertRaises(ValueError):
            CuringWindow(start_ts=2000, end_ts=2000)


if __name__ == "__main__":
    unittest.main()
