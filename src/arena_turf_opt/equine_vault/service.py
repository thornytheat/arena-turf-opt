"""SQLite WAL checkpoint ledger with idempotency, optimistic locking, and shard retraction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from arena_turf_opt.bounce_ranker.contracts import RuleEpochSpec
from arena_turf_opt.paddock_feed.contracts import FEATURE_FIELDS

from .contracts import (
    BatchReceipt,
    CheckpointSnapshot,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionResult,
    VaultStateSnapshot,
)

ReplayBatch = Mapping[str, Any]
ReplayRebuild = Mapping[str, Any]
ReplayCallback = Callable[
    [RuleEpochSpec, Sequence[ReplayBatch]],
    ReplayRebuild,
]

_DDL = (
    "CREATE TABLE IF NOT EXISTS rule_epochs ("
    "epoch_id TEXT PRIMARY KEY, initial_weights_json TEXT NOT NULL, l2_lambda REAL NOT NULL, "
    "learning_rate REAL NOT NULL, clip_norm REAL NOT NULL, season_profile TEXT NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS weight_checkpoints ("
    "version INTEGER PRIMARY KEY AUTOINCREMENT, epoch_id TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "step_count INTEGER NOT NULL, active_shards_json TEXT NOT NULL, parent_version INTEGER, "
    "reason TEXT NOT NULL, integrity_digest TEXT NOT NULL, created_at REAL NOT NULL, "
    "FOREIGN KEY (epoch_id) REFERENCES rule_epochs(epoch_id));"
    "CREATE TABLE IF NOT EXISTS batch_receipts ("
    "batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, epoch_id TEXT NOT NULL, "
    "status TEXT NOT NULL, shard_ids_json TEXT NOT NULL, checkpoint_version INTEGER NOT NULL, "
    "response_json TEXT NOT NULL, created_at REAL NOT NULL, "
    "FOREIGN KEY (epoch_id) REFERENCES rule_epochs(epoch_id));"
    "CREATE TABLE IF NOT EXISTS shard_contributions ("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, epoch_id TEXT NOT NULL, "
    "shard_id TEXT NOT NULL, records_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE', "
    "retracted_reason TEXT, created_at REAL NOT NULL, "
    "FOREIGN KEY (epoch_id) REFERENCES rule_epochs(epoch_id));"
    "CREATE INDEX IF NOT EXISTS idx_contrib_epoch_shard ON shard_contributions(epoch_id, shard_id, status);"
    "CREATE TABLE IF NOT EXISTS shard_retractions ("
    "epoch_id TEXT NOT NULL, shard_id TEXT NOT NULL, reason TEXT NOT NULL, created_at REAL NOT NULL, "
    "PRIMARY KEY (epoch_id, shard_id), FOREIGN KEY (epoch_id) REFERENCES rule_epochs(epoch_id));"
)


class EquineVaultService:
    """Thread-safe SQLite WAL store for arena footing rule epochs and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(_DDL)
            self._conn.commit()
            self._journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def compute_digest(payload: Mapping[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _ckpt_digest(epoch_id: str, weights: Mapping[str, float], step_count: int, shards: Sequence[str]) -> str:
        return EquineVaultService.compute_digest({
            "epoch_id": epoch_id,
            "weights": {k: round(float(weights[k]), 12) for k in FEATURE_FIELDS},
            "step_count": int(step_count), "active_shards": sorted(shards),
        })

    def _row_to_ckpt(self, row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            int(row["version"]), str(row["epoch_id"]), json.loads(row["weights_json"]),
            int(row["step_count"]), tuple(json.loads(row["active_shards_json"])),
            int(row["parent_version"]) if row["parent_version"] is not None else None,
            str(row["reason"]), float(row["created_at"]), str(row["integrity_digest"]),
        )

    def _row_to_receipt(self, row: sqlite3.Row) -> BatchReceipt:
        return BatchReceipt(
            str(row["batch_id"]), str(row["payload_digest"]), str(row["epoch_id"]),
            str(row["status"]), tuple(json.loads(row["shard_ids_json"])),
            int(row["checkpoint_version"]), json.loads(row["response_json"]), float(row["created_at"]),
        )

    def _row_to_spec(self, row: sqlite3.Row) -> RuleEpochSpec:
        return RuleEpochSpec(
            str(row["epoch_id"]), json.loads(row["initial_weights_json"]),
            float(row["l2_lambda"]), float(row["learning_rate"]),
            float(row["clip_norm"]), str(row["season_profile"]),
        )

    def _latest_ckpt_unlocked(self, epoch_id: str | None = None) -> CheckpointSnapshot | None:
        if epoch_id:
            row = self._conn.execute(
                "SELECT * FROM weight_checkpoints WHERE epoch_id=? ORDER BY version DESC LIMIT 1", (epoch_id,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT * FROM weight_checkpoints ORDER BY version DESC LIMIT 1").fetchone()
        return self._row_to_ckpt(row) if row is not None else None

    def _insert_ckpt_unlocked(
        self, epoch_id: str, weights: Mapping[str, float], step_count: int,
        shards: Sequence[str], parent_ver: int | None, reason: str, now: float,
    ) -> CheckpointSnapshot:
        shards_sorted = sorted(set(shards))
        w_clean = {k: float(weights[k]) for k in FEATURE_FIELDS}
        digest = self._ckpt_digest(epoch_id, w_clean, step_count, shards_sorted)
        cur = self._conn.execute(
            "INSERT INTO weight_checkpoints (epoch_id, weights_json, step_count, active_shards_json, "
            "parent_version, reason, integrity_digest, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (epoch_id, json.dumps(w_clean, sort_keys=True), int(step_count),
             json.dumps(shards_sorted), parent_ver, reason, digest, now),
        )
        row = self._conn.execute("SELECT * FROM weight_checkpoints WHERE version=?", (cur.lastrowid,)).fetchone()
        return self._row_to_ckpt(row)

    def register_rule_epoch(self, spec: RuleEpochSpec, activate: bool = True) -> CheckpointSnapshot:
        now = time.time()
        with self._lock:
            w_json = json.dumps({k: float(spec.initial_weights[k]) for k in FEATURE_FIELDS}, sort_keys=True)
            self._conn.execute(
                "INSERT INTO rule_epochs (epoch_id, initial_weights_json, l2_lambda, learning_rate, "
                "clip_norm, season_profile, is_active, created_at) VALUES (?,?,?,?,?,?,?,?) "
                "ON CONFLICT(epoch_id) DO UPDATE SET initial_weights_json=excluded.initial_weights_json, "
                "l2_lambda=excluded.l2_lambda, learning_rate=excluded.learning_rate, "
                "clip_norm=excluded.clip_norm, season_profile=excluded.season_profile",
                (spec.epoch_id, w_json, spec.l2_lambda, spec.learning_rate,
                 spec.clip_norm, spec.season_profile, 1 if activate else 0, now),
            )
            if activate:
                self._conn.execute("UPDATE rule_epochs SET is_active=CASE WHEN epoch_id=? THEN 1 ELSE 0 END", (spec.epoch_id,))
            latest = self._latest_ckpt_unlocked(spec.epoch_id)
            if latest is None:
                prev = self._latest_ckpt_unlocked()
                latest = self._insert_ckpt_unlocked(
                    spec.epoch_id, spec.initial_weights, 0, (),
                    prev.version if prev else None, f"init_epoch:{spec.epoch_id}", now,
                )
            self._conn.commit()
            return latest

    def get_active_rule_epoch(self) -> RuleEpochSpec | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM rule_epochs WHERE is_active=1 LIMIT 1").fetchone()
            return self._row_to_spec(row) if row is not None else None

    def get_latest_checkpoint(self, epoch_id: str | None = None) -> CheckpointSnapshot | None:
        with self._lock:
            return self._latest_ckpt_unlocked(epoch_id)

    def get_retracted_shards(self, epoch_id: str | None = None) -> frozenset[str]:
        """Return shard ids currently withdrawn.

        The ``shard_retractions`` registry records the withdrawal at its linearization
        point even when no contribution rows exist yet (e.g. a retract racing ahead of
        concurrent reports); RETRACTED contribution rows cover the ledger trail.
        """
        with self._lock:
            if epoch_id is None:
                rows = self._conn.execute(
                    "SELECT shard_id FROM shard_retractions "
                    "UNION SELECT DISTINCT shard_id FROM shard_contributions WHERE status='RETRACTED'"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT shard_id FROM shard_retractions WHERE epoch_id=? "
                    "UNION SELECT DISTINCT shard_id FROM shard_contributions "
                    "WHERE status='RETRACTED' AND epoch_id=?",
                    (epoch_id, epoch_id),
                ).fetchall()
            return frozenset(str(row[0]) for row in rows)

    def check_batch_receipt(self, batch_id: str, payload_digest: str) -> BatchReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id=?", (batch_id,)).fetchone()
            if row is None:
                return None
            receipt = self._row_to_receipt(row)
            if receipt.payload_digest != payload_digest:
                raise IdempotencyConflictError(
                    f"Batch {batch_id!r} digest mismatch ({receipt.payload_digest[:12]} != {payload_digest[:12]})"
                )
            return receipt

    def save_checkpoint(
        self, epoch_id: str, expected_version: int, weights: Mapping[str, float],
        step_count: int, active_shards: Sequence[str], reason: str = "checkpoint_update",
    ) -> CheckpointSnapshot:
        with self._lock:
            latest = self._latest_ckpt_unlocked()
            cur_ver = latest.version if latest is not None else 0
            if cur_ver != expected_version:
                raise OptimisticLockError(f"Expected version {expected_version}, current is {cur_ver}")
            snap = self._insert_ckpt_unlocked(
                epoch_id, weights, step_count, active_shards, cur_ver or None, reason, time.time()
            )
            self._conn.commit()
            return snap

    def commit_batch_checkpoint(
        self, batch_id: str, payload_digest: str, epoch_id: str, expected_version: int,
        new_weights: Mapping[str, float], step_count: int,
        shard_records: Mapping[str, Sequence[Mapping[str, Any]]], response_payload: Mapping[str, Any],
    ) -> tuple[BatchReceipt, CheckpointSnapshot]:
        now = time.time()
        with self._lock:
            existing = self.check_batch_receipt(batch_id, payload_digest)
            if existing is not None:
                snap = self._latest_ckpt_unlocked(epoch_id)
                assert snap is not None
                return existing, snap
            latest = self._latest_ckpt_unlocked()
            cur_ver = latest.version if latest is not None else 0
            if cur_ver != expected_version:
                raise OptimisticLockError(f"Batch {batch_id!r} expected version {expected_version}, found {cur_ver}")
            prev_shards = set(latest.active_shards) if (latest and latest.epoch_id == epoch_id) else set()
            snap = self._insert_ckpt_unlocked(
                epoch_id, new_weights, step_count, sorted(prev_shards | set(shard_records)),
                cur_ver or None, f"batch:{batch_id}", now,
            )
            for sid in sorted(shard_records):
                self._conn.execute(
                    "INSERT INTO shard_contributions (batch_id, epoch_id, shard_id, records_json, status, created_at) "
                    "VALUES (?,?,?,?,'ACTIVE',?)",
                    (batch_id, epoch_id, sid, json.dumps(list(shard_records[sid])), now),
                )
            resp = dict(response_payload, checkpoint_version=snap.version)
            self._conn.execute(
                "INSERT INTO batch_receipts (batch_id, payload_digest, epoch_id, status, shard_ids_json, "
                "checkpoint_version, response_json, created_at) VALUES (?,?,?,'COMMITTED',?,?,?,?)",
                (batch_id, payload_digest, epoch_id, json.dumps(sorted(shard_records)),
                 snap.version, json.dumps(resp, sort_keys=True), now),
            )
            rcpt_row = self._conn.execute("SELECT * FROM batch_receipts WHERE batch_id=?", (batch_id,)).fetchone()
            self._conn.commit()
            return self._row_to_receipt(rcpt_row), snap

    def retract_shard(
        self, shard_id: str, reason: str = "late_venue_retraction", replay_fn: ReplayCallback | None = None
    ) -> RetractionResult:
        now = time.time()
        with self._lock:
            try:
                return self._retract_shard_locked(shard_id, reason, replay_fn, now)
            except Exception:
                self._conn.rollback()
                raise

    def _retract_shard_locked(
        self, shard_id: str, reason: str, replay_fn: ReplayCallback | None, now: float
    ) -> RetractionResult:
            active_spec = self.get_active_rule_epoch()
            if active_spec is None:
                raise RuntimeError("No active rule epoch found in vault")
            epoch_id = active_spec.epoch_id
            latest = self._latest_ckpt_unlocked()
            prev_ver = latest.version if latest is not None else 0

            # Durable withdrawal intent at the retraction linearization point. This must
            # exist even if no contribution rows for the shard have been committed yet.
            self._conn.execute(
                "INSERT INTO shard_retractions (epoch_id, shard_id, reason, created_at) "
                "VALUES (?,?,?,?) ON CONFLICT(epoch_id, shard_id) DO UPDATE SET "
                "reason=excluded.reason, created_at=excluded.created_at",
                (epoch_id, shard_id, reason, now),
            )

            cur = self._conn.execute(
                "UPDATE shard_contributions SET status='RETRACTED', retracted_reason=? "
                "WHERE epoch_id=? AND shard_id=? AND status='ACTIVE'",
                (reason, epoch_id, shard_id),
            )
            retracted_entries = int(cur.rowcount)

            # Reconstruct the ordered batch history. Every ledger batch gets one descriptor
            # in commit order; its records are the union of its still-ACTIVE contribution
            # rows, so every retracted shard (including earlier retractions) is excluded.
            # Batches whose contributions were all withdrawn still appear with an empty
            # record list so their receipts can be rebuilt as empty counterfactual batches.
            rows = self._conn.execute(
                "SELECT batch_id, shard_id, records_json, status FROM shard_contributions "
                "WHERE epoch_id=? ORDER BY id ASC",
                (epoch_id,),
            ).fetchall()
            replay_batches: list[dict[str, Any]] = []
            batch_index: dict[str, dict[str, Any]] = {}
            remaining_shards: set[str] = set()
            for row in rows:
                bid = str(row["batch_id"])
                sid = str(row["shard_id"])
                batch = batch_index.get(bid)
                if batch is None:
                    batch = {"batch_id": bid, "records": []}
                    batch_index[bid] = batch
                    replay_batches.append(batch)
                if row["status"] != "ACTIVE":
                    continue
                remaining_shards.add(sid)
                try:
                    batch["records"].extend(json.loads(row["records_json"]))
                except (TypeError, json.JSONDecodeError):
                    # A corrupt ledger payload must not block the retraction audit trail.
                    continue
            del rows

            batch_responses: dict[str, Mapping[str, Any]] = {}
            quarantined_shards: tuple[str, ...] = ()
            if replay_fn is not None and replay_batches:
                rebuild = replay_fn(active_spec, replay_batches) or {}
                recomputed_w = {k: float(rebuild["weights"][k]) for k in FEATURE_FIELDS}
                step_count = int(rebuild.get("step_count", 0))
                rebuilt_shards = tuple(str(s) for s in rebuild.get("shards") or ())
                shards_sorted = sorted(set(rebuilt_shards) | remaining_shards)
                batch_responses = dict(rebuild.get("batch_responses") or {})
                quarantined_shards = tuple(
                    sorted({str(s) for s in (rebuild.get("quarantined_shards") or ())})
                )
            else:
                recomputed_w = dict(active_spec.initial_weights)
                step_count = 0
                shards_sorted = sorted(remaining_shards)

            snap = self._insert_ckpt_unlocked(
                epoch_id, recomputed_w, step_count, shards_sorted,
                prev_ver or None, f"retract:{shard_id}:{reason}", now,
            )

            # Replace every stale pre-retraction receipt payload with the rebuilt
            # never-reported equivalent. Retrying an old batch_id with the same digest
            # then serves the valid post-retraction ranking instead of the voided one.
            for bid, payload in batch_responses.items():
                refreshed = dict(payload)
                refreshed["checkpoint_version"] = snap.version
                self._conn.execute(
                    "UPDATE batch_receipts SET response_json=?, status='REBUILT_AFTER_RETRACTION', "
                    "checkpoint_version=? WHERE batch_id=? AND epoch_id=?",
                    (json.dumps(refreshed, sort_keys=True), snap.version, str(bid), epoch_id),
                )
            self._conn.commit()
            return RetractionResult(
                shard_id, epoch_id, retracted_entries, prev_ver,
                snap.version, tuple(shards_sorted), snap.weights, reason,
                quarantined_shards,
            )

    def vault_state(self, limit_receipts: int = 20) -> VaultStateSnapshot:
        with self._lock:
            e_rows = self._conn.execute("SELECT * FROM rule_epochs ORDER BY created_at DESC").fetchall()
            active_id = next((str(r["epoch_id"]) for r in e_rows if bool(r["is_active"])), None)
            epochs = tuple(
                {"epoch_id": str(r["epoch_id"]), "is_active": bool(r["is_active"]),
                 "l2_lambda": float(r["l2_lambda"]), "learning_rate": float(r["learning_rate"]),
                 "clip_norm": float(r["clip_norm"]), "season_profile": str(r["season_profile"])}
                for r in e_rows
            )
            rcpts = tuple(
                self._row_to_receipt(r)
                for r in self._conn.execute("SELECT * FROM batch_receipts ORDER BY created_at DESC LIMIT ?", (limit_receipts,)).fetchall()
            )
            retracted = tuple(
                str(r["shard_id"])
                for r in self._conn.execute(
                    "SELECT shard_id FROM shard_retractions "
                    "UNION SELECT DISTINCT shard_id FROM shard_contributions "
                    "WHERE status='RETRACTED' ORDER BY shard_id"
                ).fetchall()
            )
            return VaultStateSnapshot(
                self._journal_mode, active_id, epochs, self._latest_ckpt_unlocked(), rcpts, retracted
            )
