"""Contracts for ranking residual auditing, five-state equivalence, and performance probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ReconciliationReport:
    """Comparison of candidate footing mix scores and ranks before and after a weight update."""

    pre_order: tuple[str, ...]
    post_order: tuple[str, ...]
    order_preserved: bool
    rank_shifts: Mapping[str, int]
    score_deltas: Mapping[str, float]
    max_abs_delta: float
    mean_abs_delta: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pre_order": list(self.pre_order),
            "post_order": list(self.post_order),
            "order_preserved": self.order_preserved,
            "rank_shifts": dict(self.rank_shifts),
            "score_deltas": dict(self.score_deltas),
            "max_abs_delta": self.max_abs_delta,
            "mean_abs_delta": self.mean_abs_delta,
        }


@dataclass(frozen=True)
class FiveStateEquivalenceReport:
    """Parity verification across single, micro-batch, full-batch, shuffled, and sharded topologies."""

    passed: bool
    tolerance: float
    max_moment_mean_residual: float
    max_moment_var_residual: float
    max_weight_residual: float
    max_score_residual: float
    reference_order: tuple[str, ...]
    state_orders: Mapping[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_moment_mean_residual": self.max_moment_mean_residual,
            "max_moment_var_residual": self.max_moment_var_residual,
            "max_weight_residual": self.max_weight_residual,
            "max_score_residual": self.max_score_residual,
            "reference_order": list(self.reference_order),
            "state_orders": {k: list(v) for k, v in self.state_orders.items()},
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, P95 micro-batch latency, peak memory, and O(N) scaling report."""

    paddocks: int
    batch_size: int
    batches: int
    elapsed_ms: float
    throughput_rec_per_sec: float
    p95_batch_ms: float
    peak_kb: float
    complexity_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "paddocks": self.paddocks,
            "batch_size": self.batch_size,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_rec_per_sec": round(self.throughput_rec_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "complexity_ratio": round(self.complexity_ratio, 3),
        }
