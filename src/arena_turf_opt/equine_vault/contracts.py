"""Contracts and exceptions for SQLite WAL footing checkpoint persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint commit fails expected_version concurrency validation."""


class IdempotencyConflictError(ValueError):
    """Raised when a batch_id is reused with a different payload digest."""


@dataclass(frozen=True)
class BatchReceipt:
    """Idempotent persistence receipt for an ingested arena footing batch."""

    batch_id: str
    payload_digest: str
    epoch_id: str
    status: str
    shard_ids: tuple[str, ...]
    checkpoint_version: int
    response_payload: Mapping[str, Any]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id, "payload_digest": self.payload_digest,
            "epoch_id": self.epoch_id, "status": self.status,
            "shard_ids": list(self.shard_ids),
            "checkpoint_version": self.checkpoint_version, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Versioned ranker weight checkpoint persisted in SQLite WAL."""

    version: int
    epoch_id: str
    weights: Mapping[str, float]
    step_count: int
    active_shards: tuple[str, ...]
    parent_version: int | None
    reason: str
    created_at: float
    integrity_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version, "epoch_id": self.epoch_id, "weights": dict(self.weights),
            "step_count": self.step_count, "active_shards": list(self.active_shards),
            "parent_version": self.parent_version, "reason": self.reason,
            "created_at": self.created_at, "integrity_digest": self.integrity_digest,
        }


@dataclass(frozen=True)
class RetractionResult:
    """Audit record returned after retracting a late arena shard and rebuilding weights."""

    shard_id: str
    epoch_id: str
    retracted_entries: int
    previous_version: int
    new_version: int
    remaining_shards: tuple[str, ...]
    weights: Mapping[str, float]
    reason: str
    quarantined_shards: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id, "epoch_id": self.epoch_id,
            "retracted_entries": self.retracted_entries,
            "previous_version": self.previous_version, "new_version": self.new_version,
            "remaining_shards": list(self.remaining_shards),
            "weights": dict(self.weights), "reason": self.reason,
            "quarantined_shards": list(self.quarantined_shards),
        }


@dataclass(frozen=True)
class VaultStateSnapshot:
    """Read-only diagnostic overview of the equine vault."""

    journal_mode: str
    active_epoch_id: str | None
    rule_epochs: tuple[Mapping[str, Any], ...]
    latest_checkpoint: CheckpointSnapshot | None
    recent_receipts: tuple[BatchReceipt, ...]
    retracted_shards: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "journal_mode": self.journal_mode, "active_epoch_id": self.active_epoch_id,
            "rule_epochs": [dict(r) for r in self.rule_epochs],
            "latest_checkpoint": self.latest_checkpoint.to_dict() if self.latest_checkpoint else None,
            "recent_receipts": [r.to_dict() for r in self.recent_receipts],
            "retracted_shards": list(self.retracted_shards),
        }
