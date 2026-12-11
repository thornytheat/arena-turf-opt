"""Regression tests for shard retraction consistency.

Covers the issue contract:
* post-retraction weights and quarantine decisions equal the counterfactual where the
  withdrawn shard never reported, under arbitrary micro-batch splitting;
* retries of affected old batch ids never serve the voided pre-retraction ranking;
* concurrent reports still produce rankings while retraction is in flight, and rankings
  produced after retraction is effective never mix withdrawn observations;
* retracting 600 observations stays within 1 second and an 8 MiB tracemalloc peak.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import tracemalloc
import unittest
import urllib.error
import urllib.request

from arena_turf_opt.equine_vault import EquineVaultService
from arena_turf_opt.http_api import create_http_server
from arena_turf_opt.paddock_feed import FEATURE_FIELDS, PaddockObservation, build_sample_paddock_records
from arena_turf_opt.pipeline import ArenaTurfPipeline

FLOOD_SHARD = "shard-flood"
EPOCH = "epoch-2026-q4-v1"


def mud_record(rid: str, ts: int, *, shard_id: str = FLOOD_SHARD) -> PaddockObservation:
    return PaddockObservation(
        record_id=rid, arena_id="arena-flood", shard_id=shard_id,
        mix_id="mix-coastal-balanced-38", observed_at=ts,
        sand_mesh_mm=0.25, felt_ratio_pct=3.8, moisture_pct=28.5,
        rebound_kn=40.0, shear_mpa=1.18, drain_mmh=6.5,
        target_elasticity=0.2, sample_weight=1.0,
    )


def healthy_record(
    rid: str, shard_id: str, ts: int, *, mix_id: str = "mix-baltic-fine-42",
    seed: int = 0, tier: str = "STANDARD", rebound: float | None = None,
    moisture: float | None = None, drain: float | None = None, shear: float | None = None,
    target: float | None = None, weight: float = 1.0,
) -> PaddockObservation:
    profiles = {
        "mix-baltic-fine-42": (0.22, 4.2, 13.2, 72.0, 0.45, 52.0, 0.78),
        "mix-coastal-balanced-38": (0.25, 3.8, 14.1, 64.5, 0.40, 46.0, 0.68),
        "mix-jump-pro-50": (0.21, 5.0, 12.6, 86.0, 0.51, 62.0, 0.89),
        "mix-dressage-soft-46": (0.23, 4.6, 14.8, 69.0, 0.43, 49.0, 0.74),
    }
    mesh, felt, moist, rebound_base, shear_base, drain_base, target_base = profiles[mix_id]
    phase = (seed * 7) % 9 - 4
    return PaddockObservation(
        record_id=rid, arena_id=f"arena-{shard_id.split('-')[-1]}", shard_id=shard_id,
        mix_id=mix_id, observed_at=ts,
        sand_mesh_mm=round(mesh + phase * 0.004, 5),
        felt_ratio_pct=round(felt + phase * 0.08, 4),
        moisture_pct=moisture if moisture is not None else round(moist + phase * 0.25, 4),
        rebound_kn=rebound if rebound is not None else round(rebound_base + phase * 1.4, 4),
        shear_mpa=shear if shear is not None else round(shear_base + phase * 0.012, 5),
        drain_mmh=drain if drain is not None else round(drain_base + phase * 1.2, 4),
        target_elasticity=target if target is not None else round(
            min(0.98, max(0.15, target_base + phase * 0.012)), 4),
        sample_weight=round(weight + (seed % 3) * 0.25, 3), event_tier=tier,
    )


def build_clean_multi_batch() -> list[tuple[str, list[PaddockObservation], int]]:
    """Three per-batch submissions: the waterlogged shard plus three healthy shards."""
    batches: list[tuple[str, list[PaddockObservation], int]] = []
    b1: list[PaddockObservation] = []
    for i in range(4):
        b1.append(mud_record(f"f1-{i}", 1_700_000_100 + i * 10))
        b1.append(healthy_record(f"n1-{i}", "shard-north", 1_700_000_200 + i * 10, seed=i))
        b1.append(healthy_record(
            f"e1-{i}", "shard-east", 1_700_000_300 + i * 10,
            mix_id="mix-jump-pro-50", seed=i + 1))
    batches.append(("batch-1", b1, 4))

    b2: list[PaddockObservation] = []
    for i in range(4):
        b2.append(mud_record(f"f2-{i}", 1_700_000_400 + i * 10))
        b2.append(healthy_record(f"n2-{i}", "shard-north", 1_700_000_500 + i * 10, seed=i + 3))
        b2.append(healthy_record(
            f"s2-{i}", "shard-south", 1_700_000_600 + i * 10,
            mix_id="mix-dressage-soft-46", seed=i + 2))
    batches.append(("batch-2", b2, 3))

    b3: list[PaddockObservation] = []
    for i in range(4):
        b3.append(mud_record(f"f3-{i}", 1_700_000_700 + i * 10))
        b3.append(healthy_record(
            f"e3-{i}", "shard-east", 1_700_000_800 + i * 10,
            mix_id="mix-jump-pro-50", seed=i + 5))
        b3.append(healthy_record(
            f"s3-{i}", "shard-south", 1_700_000_900 + i * 10,
            mix_id="mix-jump-pro-50", seed=i + 4,
            tier="CSI5_STAR" if i == 0 else "STANDARD"))
    batches.append(("batch-3", b3, 5))
    return batches


def build_quarantine_scope_batches() -> list[tuple[str, list[PaddockObservation], int]]:
    """A healthy shard H that hits the 0.5 bad-record ratio only inside batch-A."""
    batch_a = [
        mud_record("qa-flood-1", 100),
        healthy_record("qa-h-good", "shard-H", 101),
        healthy_record("qa-h-spike", "shard-H", 102, rebound=148.0),
        healthy_record("qa-g-1", "shard-G", 103, mix_id="mix-jump-pro-50", target=0.89),
    ]
    batch_b = [
        mud_record("qb-flood-1", 200),
        healthy_record("qb-h-1", "shard-H", 201),
        healthy_record("qb-h-2", "shard-H", 202),
        healthy_record("qb-g-1", "shard-G", 203, mix_id="mix-jump-pro-50", target=0.89),
    ]
    return [("scope-A", batch_a, 4), ("scope-B", batch_b, 3)]


def build_600_batches() -> list[list[PaddockObservation]]:
    records: list[PaddockObservation] = []
    for i in range(600):
        if i % 24 == 0:
            records.append(mud_record(f"budget-flood-{i:04d}", 1_700_000_000 + i * 10))
        else:
            shards = ("shard-north", "shard-east", "shard-south", "shard-west")
            mixes = (
                "mix-baltic-fine-42", "mix-coastal-balanced-38",
                "mix-jump-pro-50", "mix-dressage-soft-46",
            )
            s = i % 4
            records.append(healthy_record(
                f"budget-obs-{i:04d}", shards[s], 1_700_000_000 + i * 10,
                mix_id=mixes[(i // 2 + i) % 4], seed=i,
                tier="CSI5_STAR" if s == 2 and i % 12 == 0 else "STANDARD"))
    return [records[b * 100:(b + 1) * 100] for b in range(6)]


def assert_ranking_matches(testcase: unittest.TestCase, actual: dict, expected: dict, places: int = 12) -> None:
    testcase.assertEqual(
        [m["mix_id"] for m in actual["ranked_mixes"]],
        [m["mix_id"] for m in expected["ranked_mixes"]],
    )
    for got, want in zip(actual["ranked_mixes"], expected["ranked_mixes"]):
        testcase.assertEqual(got["rank"], want["rank"])
        testcase.assertAlmostEqual(got["score"], want["score"], places=places)
        testcase.assertEqual(got["support_count"], want["support_count"])
    for fname in FEATURE_FIELDS:
        testcase.assertAlmostEqual(actual["weights"][fname], expected["weights"][fname], places=places)


class TestRetractionNeverReportedEquivalence(unittest.TestCase):
    def test_multi_batch_retraction_matches_never_reported_history(self) -> None:
        batches = build_clean_multi_batch()

        reference = ArenaTurfPipeline(":memory:")
        try:
            ref_responses = {
                bid: reference.rank_and_commit_batch(
                    bid, [r for r in recs if r.shard_id != FLOOD_SHARD], micro_batch_size=mbs
                )
                for bid, recs, mbs in batches
            }
            ref_final_weights = dict(reference.ranker.weights)
            ref_steps = reference.ranker.step_count
        finally:
            reference.close()

        live = ArenaTurfPipeline(":memory:")
        try:
            for bid, recs, mbs in batches:
                live.rank_and_commit_batch(bid, recs, micro_batch_size=mbs)

            result = live.retract_shard(FLOOD_SHARD, reason="waterlogged_area_withdrawal")

            self.assertEqual(
                result["remaining_shards"], ["shard-east", "shard-north", "shard-south"]
            )
            self.assertEqual(result["quarantined_shards"], [])
            self.assertEqual(live.ranker.step_count, ref_steps)
            for fname in FEATURE_FIELDS:
                self.assertAlmostEqual(
                    result["weights"][fname], ref_final_weights[fname], places=12
                )
                self.assertAlmostEqual(
                    live.ranker.weights[fname], ref_final_weights[fname], places=12
                )

            # Retrying every affected old batch id serves the exact never-reported batch.
            for bid, recs, mbs in batches:
                retry = live.rank_and_commit_batch(bid, recs, micro_batch_size=mbs)
                expected = ref_responses[bid]
                self.assertTrue(retry["idempotent_replay"])
                self.assertTrue(retry["retraction_rebuilt"])
                self.assertEqual(retry["checkpoint_version"], result["new_version"])
                self.assertEqual(retry["active_count"], expected["active_count"])
                self.assertEqual(retry["quarantined_shards"], expected["quarantined_shards"])
                assert_ranking_matches(self, retry, expected)

            statuses = {
                r.batch_id: r.status for r in live.vault.vault_state().recent_receipts
            }
            for bid, _, _ in batches:
                self.assertEqual(statuses[bid], "REBUILT_AFTER_RETRACTION")
        finally:
            live.close()

    def test_retraction_quarantine_scope_follows_per_batch_arbitration(self) -> None:
        batches = build_quarantine_scope_batches()

        reference = ArenaTurfPipeline(":memory:")
        try:
            ref_a = reference.rank_and_commit_batch(
                "scope-A", [r for r in batches[0][1] if r.shard_id != FLOOD_SHARD],
                micro_batch_size=4,
            )
            reference.rank_and_commit_batch(
                "scope-B", [r for r in batches[1][1] if r.shard_id != FLOOD_SHARD],
                micro_batch_size=3,
            )
            ref_weights = dict(reference.ranker.weights)
        finally:
            reference.close()

        live = ArenaTurfPipeline(":memory:")
        try:
            for bid, recs, mbs in batches:
                live.rank_and_commit_batch(bid, recs, micro_batch_size=mbs)

            result = live.retract_shard(FLOOD_SHARD, reason="waterlogged_withdrawal")

            # The borderline healthy shard keeps its per-batch quarantine decision; the
            # withdrawn flood shard never appears in the rebuilt quarantine set.
            self.assertIn("shard-H", result["quarantined_shards"])
            self.assertNotIn(FLOOD_SHARD, result["quarantined_shards"])
            for fname in FEATURE_FIELDS:
                self.assertAlmostEqual(result["weights"][fname], ref_weights[fname], places=12)

            retry_a = live.rank_and_commit_batch("scope-A", batches[0][1], micro_batch_size=4)
            self.assertEqual(retry_a["quarantined_shards"], ["shard-H"])
            self.assertEqual(retry_a["quarantined_shards"], ref_a["quarantined_shards"])
            assert_ranking_matches(self, retry_a, ref_a)
        finally:
            live.close()

    def test_equivalence_holds_under_arbitrary_micro_batch_splits(self) -> None:
        batches = build_clean_multi_batch()

        live = ArenaTurfPipeline(":memory:")
        reference = ArenaTurfPipeline(":memory:")
        try:
            # Live history used odd micro sizes; the never-reported reference used others.
            for bid, recs, _mbs in batches:
                live.rank_and_commit_batch(bid, recs, micro_batch_size=7)
                reference.rank_and_commit_batch(
                    bid, [r for r in recs if r.shard_id != FLOOD_SHARD], micro_batch_size=2
                )
            result = live.retract_shard(FLOOD_SHARD)
            for fname in FEATURE_FIELDS:
                self.assertAlmostEqual(
                    result["weights"][fname], reference.ranker.weights[fname], places=12
                )
        finally:
            live.close()
            reference.close()

    def test_retry_after_retracting_nominal_shard_returns_a_new_ranking(self) -> None:
        records = build_sample_paddock_records(count=12)
        clean = [r for r in records if r.shard_id != "shard-west"]

        reference = ArenaTurfPipeline(":memory:")
        try:
            ref_res = reference.rank_and_commit_batch("nominal-b1", clean)
            ref_weights = dict(reference.ranker.weights)
        finally:
            reference.close()

        live = ArenaTurfPipeline(":memory:")
        try:
            old = live.rank_and_commit_batch("nominal-b1", records)
            old_weights = dict(old["weights"])

            result = live.retract_shard("shard-west", reason="sensor_recalibration")
            self.assertEqual(result["remaining_shards"], ["shard-east", "shard-north", "shard-south"])
            self.assertEqual(result["quarantined_shards"], [])
            for fname in FEATURE_FIELDS:
                self.assertAlmostEqual(result["weights"][fname], ref_weights[fname], places=12)

            retry = live.rank_and_commit_batch("nominal-b1", records)
            self.assertTrue(retry["idempotent_replay"])
            self.assertEqual(retry["checkpoint_version"], result["new_version"])
            assert_ranking_matches(self, retry, ref_res)

            # The voided pre-retraction weights/ranking were genuinely different.
            drifted = any(
                abs(retry["weights"][f] - old_weights[f]) > 1e-12 for f in FEATURE_FIELDS
            )
            self.assertTrue(drifted)
            self.assertNotEqual(
                [m["score"] for m in retry["ranked_mixes"]],
                [m["score"] for m in old["ranked_mixes"]],
            )
        finally:
            live.close()

    def test_new_batch_after_retraction_filters_voided_shard(self) -> None:
        batches = build_clean_multi_batch()
        new_records = [
            mud_record("after-flood-1", 1_700_001_000),
            mud_record("after-flood-2", 1_700_001_010),
            healthy_record("after-n-1", "shard-north", 1_700_001_100, seed=11),
            healthy_record("after-e-1", "shard-east", 1_700_001_200,
                          mix_id="mix-jump-pro-50", seed=12),
            healthy_record("after-s-1", "shard-south", 1_700_001_300,
                          mix_id="mix-dressage-soft-46", seed=13),
        ]
        new_clean = [r for r in new_records if r.shard_id != FLOOD_SHARD]

        reference = ArenaTurfPipeline(":memory:")
        live = ArenaTurfPipeline(":memory:")
        try:
            for bid, recs, mbs in batches:
                clean = [r for r in recs if r.shard_id != FLOOD_SHARD]
                reference.rank_and_commit_batch(bid, clean, micro_batch_size=mbs)
                live.rank_and_commit_batch(bid, recs, micro_batch_size=mbs)
            live.retract_shard(FLOOD_SHARD)

            ref_new = reference.rank_and_commit_batch("after-retract", new_clean)
            live_new = live.rank_and_commit_batch("after-retract", new_records)

            self.assertEqual(live_new["active_count"], len(new_clean))
            self.assertEqual(live_new["quarantined_shards"], [])
            assert_ranking_matches(self, live_new, ref_new)

            active_flood = live.vault._conn.execute(  # noqa: SLF001 - ledger invariant
                "SELECT COUNT(*) FROM shard_contributions WHERE shard_id=? AND status='ACTIVE'",
                (FLOOD_SHARD,),
            ).fetchone()[0]
            self.assertEqual(active_flood, 0)
            new_rows = live.vault._conn.execute(  # noqa: SLF001
                "SELECT DISTINCT shard_id FROM shard_contributions WHERE batch_id='after-retract'"
            ).fetchall()
            self.assertEqual(sorted(r[0] for r in new_rows), ["shard-east", "shard-north", "shard-south"])
        finally:
            reference.close()
            live.close()

    def test_retracting_every_shard_restores_initial_and_retries_empty(self) -> None:
        records = build_sample_paddock_records(count=8)
        pipe = ArenaTurfPipeline(":memory:")
        try:
            pipe.rank_and_commit_batch("all-shards-batch", records)
            result = None
            for shard_id in ("shard-north", "shard-east", "shard-south", "shard-west"):
                result = pipe.retract_shard(shard_id)
            assert result is not None
            self.assertEqual(result["remaining_shards"], [])
            for fname in FEATURE_FIELDS:
                self.assertAlmostEqual(
                    result["weights"][fname], pipe.ranker.spec.initial_weights[fname], places=12
                )
            retry = pipe.rank_and_commit_batch("all-shards-batch", records)
            self.assertEqual(retry["active_count"], 0)
            self.assertEqual(retry["ranked_mixes"], [])
            self.assertEqual(retry["checkpoint_version"], result["new_version"])
        finally:
            pipe.close()


class TestRetractionBudget(unittest.TestCase):
    def test_600_observations_retraction_under_one_second_and_eight_mib(self) -> None:
        batches = build_600_batches()
        pipe = ArenaTurfPipeline(":memory:")
        try:
            for index, batch in enumerate(batches):
                pipe.rank_and_commit_batch(f"budget-batch-{index}", batch, micro_batch_size=16)

            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                started = time.perf_counter()
                result = pipe.retract_shard(FLOOD_SHARD, reason="six_hundred_observation_budget")
                elapsed = time.perf_counter() - started
                _current, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertLess(elapsed, 1.0, f"600-observation retraction took {elapsed:.3f}s")
            self.assertLessEqual(
                peak_bytes, 8 * 1024 * 1024,
                f"tracemalloc peak {peak_bytes / 1024 / 1024:.2f} MiB exceeds 8 MiB",
            )
            self.assertNotIn(FLOOD_SHARD, result["remaining_shards"])
        finally:
            pipe.close()


class TestRetractionConcurrencyOverHTTP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "retract_concurrency.sqlite")
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self._thread.join(timeout=2.0)
        self._tmpdir.cleanup()

    def _request(self, method: str, path: str, body: dict | None = None,
                 timeout: float = 15.0) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    @staticmethod
    def _concurrent_chunks(n_batches: int = 8, per_batch: int = 30) -> list[list[PaddockObservation]]:
        chunks: list[list[PaddockObservation]] = []
        for bi in range(n_batches):
            chunk: list[PaddockObservation] = []
            for j in range(per_batch):
                idx = bi * per_batch + j
                if j % 10 == 0:
                    chunk.append(mud_record(f"cc-flood-{bi}-{j}", 1_700_000_000 + idx * 10))
                else:
                    shard = ("shard-north", "shard-east", "shard-south", "shard-west")[idx % 4]
                    chunk.append(healthy_record(
                        f"cc-obs-{idx:04d}", shard, 1_700_000_000 + idx * 10, seed=idx))
            chunks.append(chunk)
        return chunks

    def test_concurrent_reports_and_retraction_all_succeed_and_new_rank_is_clean(self) -> None:
        chunks = self._concurrent_chunks()
        parties = len(chunks) + 1
        barrier = threading.Barrier(parties)
        outcomes: dict[str, tuple[int, dict] | str] = {}
        outcomes_lock = threading.Lock()

        def rank_worker(index: int) -> None:
            barrier.wait(timeout=20)
            body = {
                "batch_id": f"conc-batch-{index}",
                "micro_batch_size": 8,
                "records": [r.to_dict() for r in chunks[index]],
            }
            try:
                status, payload = self._request("POST", "/arena/footing/rank", body)
                with outcomes_lock:
                    outcomes[f"rank-{index}"] = (status, payload)
            except Exception as exc:  # pragma: no cover - reported as assertion failure
                with outcomes_lock:
                    outcomes[f"rank-{index}"] = f"EXC:{type(exc).__name__}:{exc}"

        def retract_worker() -> None:
            barrier.wait(timeout=20)
            try:
                status, payload = self._request(
                    "POST", "/arena/shards/retract",
                    {"shard_id": FLOOD_SHARD, "reason": "concurrent_with_reports"},
                )
                with outcomes_lock:
                    outcomes["retract"] = (status, payload)
            except Exception as exc:  # pragma: no cover
                with outcomes_lock:
                    outcomes["retract"] = f"EXC:{type(exc).__name__}:{exc}"

        threads = [threading.Thread(target=rank_worker, args=(i,)) for i in range(len(chunks))]
        threads.append(threading.Thread(target=retract_worker))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "concurrent workers hung")

        for index in range(len(chunks)):
            outcome = outcomes.get(f"rank-{index}")
            self.assertIsInstance(outcome, tuple, f"rank worker {index} missing: {outcome}")
            assert isinstance(outcome, tuple)
            status, payload = outcome
            self.assertEqual(status, 200, f"rank {index} failed: {payload}")
            self.assertIsInstance(payload.get("ranked_mixes"), list)
            self.assertGreater(len(payload["ranked_mixes"]), 0)

        retract_outcome = outcomes.get("retract")
        self.assertIsInstance(retract_outcome, tuple, f"retract missing: {retract_outcome}")
        assert isinstance(retract_outcome, tuple)
        retract_status, retract_payload = retract_outcome
        self.assertEqual(retract_status, 200, retract_payload)
        self.assertNotIn(FLOOD_SHARD, retract_payload["remaining_shards"])

        vault_status, vault = self._request("GET", "/arena/vault")
        self.assertEqual(vault_status, 200)
        self.assertIn(FLOOD_SHARD, vault["retracted_shards"])

        # A ranking submitted after retraction is effective must exclude withdrawn obs.
        fresh = [
            mud_record("http-after-flood-1", 1_700_002_000),
            mud_record("http-after-flood-2", 1_700_002_010),
            healthy_record("http-after-n", "shard-north", 1_700_002_100, seed=21),
            healthy_record("http-after-e", "shard-east", 1_700_002_200,
                          mix_id="mix-jump-pro-50", seed=22),
            healthy_record("http-after-s", "shard-south", 1_700_002_300,
                          mix_id="mix-dressage-soft-46", seed=23),
        ]
        status, payload = self._request(
            "POST", "/arena/footing/rank",
            {"batch_id": "http-after-retract", "records": [r.to_dict() for r in fresh]},
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["active_count"], 3)
        self.assertNotIn(FLOOD_SHARD, payload["quarantined_shards"])

    def test_http_retry_of_old_batch_after_retract_returns_rebuilt_ranking(self) -> None:
        records = [r.to_dict() for r in build_sample_paddock_records(count=12)]
        payload = {"batch_id": "http-retry-b1", "micro_batch_size": 4, "records": records}

        s1, r1 = self._request("POST", "/arena/footing/rank", payload)
        self.assertEqual(s1, 200)
        old_scores = [m["score"] for m in r1["ranked_mixes"]]
        old_version = r1["checkpoint_version"]

        sr, retracted = self._request(
            "POST", "/arena/shards/retract",
            {"shard_id": "shard-west", "reason": "sensor_recalibration"},
        )
        self.assertEqual(sr, 200)
        new_version = retracted["new_version"]
        self.assertGreater(new_version, old_version)
        self.assertNotIn("shard-west", retracted["remaining_shards"])

        s2, r2 = self._request("POST", "/arena/footing/rank", payload)
        self.assertEqual(s2, 200, r2)
        self.assertTrue(r2["idempotent_replay"])
        self.assertTrue(r2.get("retraction_rebuilt"))
        self.assertEqual(r2["checkpoint_version"], new_version)
        self.assertEqual(
            [m["mix_id"] for m in r2["ranked_mixes"]],
            [m["mix_id"] for m in r1["ranked_mixes"]],
        )
        self.assertNotEqual([m["score"] for m in r2["ranked_mixes"]], old_scores)
        for fname in FEATURE_FIELDS:
            self.assertAlmostEqual(r2["weights"][fname], retracted["weights"][fname], places=12)

        sv, vault = self._request("GET", "/arena/vault")
        self.assertEqual(sv, 200)
        receipt = next(r for r in vault["recent_receipts"] if r["batch_id"] == "http-retry-b1")
        self.assertEqual(receipt["status"], "REBUILT_AFTER_RETRACTION")


if __name__ == "__main__":
    unittest.main()
