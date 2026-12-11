"""SQLite WAL persistence vault for rule epochs, batch receipts, checkpoints, and retraction."""

from .contracts import (
    BatchReceipt,
    CheckpointSnapshot,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionResult,
    VaultStateSnapshot,
)
from .service import EquineVaultService

__all__ = [
    "BatchReceipt",
    "CheckpointSnapshot",
    "IdempotencyConflictError",
    "OptimisticLockError",
    "RetractionResult",
    "VaultStateSnapshot",
    "EquineVaultService",
]
