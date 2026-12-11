"""Unit tests for equine_vault SQLite WAL checkpoints, idempotency, locking, and retraction."""

from __future__ import annotations

import os
import tempfile
import unittest

from arena_turf_opt.bounce_ranker import RuleEpochSpec
from arena_turf_opt.equine_vault import (
    EquineVaultService,
    IdempotencyConflictError,
    OptimisticLockError,
)
from arena_turf_opt.paddock_feed import FEATURE_FIELDS, build_sample_paddock_records
from arena_turf_opt.pipeline import ArenaTurfPipeline, load_default_configs


class TestEquineVault(unittest.TestCase):
    def setUp(self) -> None:
        mixes_cfg, _ = load_default_configs()
        self.spec = RuleEpochSpec(
            epoch_id="epoch-vault-v1",
            initial_weights=mixes_cfg["initial_weights"],
        )

    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "vault.sqlite")
            vault = EquineVaultService(db_path=db_path)
            try:
                self.assertEqual(vault.journal_mode, "wal")
                ckpt = vault.register_rule_epoch(self.spec, activate=True)
                self.assertEqual(ckpt.version, 1)
                self.assertEqual(ckpt.epoch_id, "epoch-vault-v1")
            finally:
                vault.close()

    def test_idempotent_batch_receipt_replays_cleanly_and_blocks_digest_conflict(self) -> None:
        vault = EquineVaultService(":memory:")
        try:
            ckpt = vault.register_rule_epoch(self.spec, activate=True)
            digest_a = EquineVaultService.compute_digest({"k": "v1"})
            digest_b = EquineVaultService.compute_digest({"k": "v2"})
            rcpt, new_ckpt = vault.commit_batch_checkpoint(
                batch_id="batch-100",
                payload_digest=digest_a,
                epoch_id=self.spec.epoch_id,
                expected_version=ckpt.version,
                new_weights=self.spec.initial_weights,
                step_count=1,
                shard_records={"shard-north": [{"record_id": "r1"}]},
                response_payload={"batch_id": "batch-100", "ok": True},
            )
            self.assertEqual(rcpt.checkpoint_version, new_ckpt.version)

            # Identical batch_id + digest returns existing receipt
            replay = vault.check_batch_receipt("batch-100", digest_a)
            self.assertIsNotNone(replay)
            assert replay is not None
            self.assertEqual(replay.checkpoint_version, new_ckpt.version)

            # Same batch_id + altered digest raises IdempotencyConflictError
            with self.assertRaises(IdempotencyConflictError):
                vault.check_batch_receipt("batch-100", digest_b)
        finally:
            vault.close()

    def test_optimistic_lock_rejects_stale_expected_version(self) -> None:
        vault = EquineVaultService(":memory:")
        try:
            ckpt1 = vault.register_rule_epoch(self.spec, activate=True)
            ckpt2 = vault.save_checkpoint(
                epoch_id=self.spec.epoch_id,
                expected_version=ckpt1.version,
                weights=self.spec.initial_weights,
                step_count=1,
                active_shards=("shard-north",),
            )
            self.assertEqual(ckpt2.version, ckpt1.version + 1)

            with self.assertRaises(OptimisticLockError):
                vault.save_checkpoint(
                    epoch_id=self.spec.epoch_id,
                    expected_version=ckpt1.version,
                    weights=self.spec.initial_weights,
                    step_count=2,
                    active_shards=("shard-east",),
                )
        finally:
            vault.close()

    def test_late_shard_retraction_rolls_back_to_consistent_remaining_weights(self) -> None:
        records = build_sample_paddock_records(count=16)
        shard_north = [r for r in records if r.shard_id == "shard-north"]
        shard_east = [r for r in records if r.shard_id == "shard-east"]

        # Reference pipeline with only shard-north
        ref_pipe = ArenaTurfPipeline(":memory:")
        ref_res = ref_pipe.rank_and_commit_batch("only-north", shard_north)
        ref_weights = ref_res["weights"]
        ref_pipe.close()

        # Full pipeline commits both shards, then retracts shard-east
        live_pipe = ArenaTurfPipeline(":memory:")
        try:
            live_pipe.rank_and_commit_batch("both-shards", shard_north + shard_east)
            retract_res = live_pipe.retract_shard("shard-east", reason="late_moisture_fault")
            self.assertEqual(retract_res["remaining_shards"], ["shard-north"])
            for fname in FEATURE_FIELDS:
                self.assertAlmostEqual(
                    retract_res["weights"][fname],
                    ref_weights[fname],
                    places=12,
                )
                self.assertAlmostEqual(
                    live_pipe.ranker.weights[fname],
                    ref_weights[fname],
                    places=12,
                )
        finally:
            live_pipe.close()

    def test_registering_second_rule_epoch_switches_active_epoch_cleanly(self) -> None:
        vault = EquineVaultService(":memory:")
        try:
            vault.register_rule_epoch(self.spec, activate=True)
            spec2 = RuleEpochSpec(
                epoch_id="epoch-vault-v2",
                initial_weights={fname: 0.25 for fname in FEATURE_FIELDS},
                season_profile="monsoon",
            )
            ckpt2 = vault.register_rule_epoch(spec2, activate=True)
            active = vault.get_active_rule_epoch()
            self.assertIsNotNone(active)
            assert active is not None
            self.assertEqual(active.epoch_id, "epoch-vault-v2")
            self.assertEqual(active.season_profile, "monsoon")
            self.assertEqual(ckpt2.epoch_id, "epoch-vault-v2")
        finally:
            vault.close()

    def test_retracting_all_shards_restores_epoch_initial_weights(self) -> None:
        vault = EquineVaultService(":memory:")
        try:
            ckpt = vault.register_rule_epoch(self.spec, activate=True)
            modified = {fname: 0.99 for fname in FEATURE_FIELDS}
            vault.commit_batch_checkpoint(
                batch_id="solo-batch",
                payload_digest=EquineVaultService.compute_digest({"x": 1}),
                epoch_id=self.spec.epoch_id,
                expected_version=ckpt.version,
                new_weights=modified,
                step_count=1,
                shard_records={"shard-solo": [{"record_id": "r-solo"}]},
                response_payload={"ok": True},
            )
            res = vault.retract_shard("shard-solo", reason="venue_withdrawn")
            self.assertEqual(res.remaining_shards, ())
            self.assertEqual(res.weights, dict(self.spec.initial_weights))
        finally:
            vault.close()

    def test_vault_state_reports_epochs_receipts_and_retracted_shards(self) -> None:
        vault = EquineVaultService(":memory:")
        try:
            ckpt = vault.register_rule_epoch(self.spec, activate=True)
            vault.commit_batch_checkpoint(
                batch_id="b-state",
                payload_digest=EquineVaultService.compute_digest({"s": 1}),
                epoch_id=self.spec.epoch_id,
                expected_version=ckpt.version,
                new_weights=self.spec.initial_weights,
                step_count=1,
                shard_records={"shard-west": [{"record_id": "r1"}]},
                response_payload={"ok": True},
            )
            vault.retract_shard("shard-west", reason="audit")
            state = vault.vault_state()
            self.assertEqual(state.active_epoch_id, self.spec.epoch_id)
            self.assertEqual(len(state.recent_receipts), 1)
            self.assertIn("shard-west", state.retracted_shards)
            self.assertIsNotNone(state.latest_checkpoint)
        finally:
            vault.close()


if __name__ == "__main__":
    unittest.main()
