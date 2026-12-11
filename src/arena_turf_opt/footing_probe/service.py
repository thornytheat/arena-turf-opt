"""Five-state equivalence verifier, ranking residual auditor, and O(N) benchmark harness."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from arena_turf_opt.bounce_ranker.contracts import RankedMixCandidate, RuleEpochSpec
from arena_turf_opt.bounce_ranker.service import BounceRankerService
from arena_turf_opt.felt_reducer.contracts import ShardReductionSummary
from arena_turf_opt.felt_reducer.service import FeltReducerService
from arena_turf_opt.hoof_arbiter.contracts import ArenaSafetyBounds
from arena_turf_opt.hoof_arbiter.service import HoofArbiterService
from arena_turf_opt.paddock_feed.contracts import FEATURE_FIELDS, PaddockObservation
from arena_turf_opt.paddock_feed.service import PaddockFeedService, build_sample_paddock_records
from arena_turf_opt.sand_rescale.contracts import ScalerSpec
from arena_turf_opt.sand_rescale.service import SandRescaleService

from .contracts import BenchmarkReport, FiveStateEquivalenceReport, ReconciliationReport


class FootingProbeService:
    """Audits ranking consistency, five-topology parity, and O(N) performance budgets."""

    def reconcile_ranking_residuals(
        self, pre_ranked: Sequence[RankedMixCandidate], post_ranked: Sequence[RankedMixCandidate]
    ) -> ReconciliationReport:
        pre_order = tuple(item.mix_id for item in pre_ranked)
        post_order = tuple(item.mix_id for item in post_ranked)
        pre_pos = {item.mix_id: item.rank for item in pre_ranked}
        post_pos = {item.mix_id: item.rank for item in post_ranked}
        pre_sc = {item.mix_id: item.score for item in pre_ranked}
        post_sc = {item.mix_id: item.score for item in post_ranked}
        all_mixes = sorted(set(pre_pos) | set(post_pos))
        shifts = {m: post_pos.get(m, 0) - pre_pos.get(m, 0) for m in all_mixes}
        deltas = {m: post_sc.get(m, 0.0) - pre_sc.get(m, 0.0) for m in all_mixes}
        abs_d = [abs(v) for v in deltas.values()]
        return ReconciliationReport(
            pre_order, post_order, pre_order == post_order, shifts, deltas,
            max(abs_d) if abs_d else 0.0, (sum(abs_d) / len(abs_d)) if abs_d else 0.0,
        )

    def _run_topology(
        self, mode: str, observations: Sequence[PaddockObservation], scaler_spec: ScalerSpec,
        ranker_spec: RuleEpochSpec, safety_bounds: ArenaSafetyBounds, micro_batch_size: int,
    ) -> tuple[ShardReductionSummary, Mapping[str, float], tuple[RankedMixCandidate, ...]]:
        feed = PaddockFeedService(default_batch_size=micro_batch_size)
        rescaler = SandRescaleService(default_spec=scaler_spec)
        arbiter = HoofArbiterService(bounds=safety_bounds)
        reducer = FeltReducerService()
        ranker = BounceRankerService(spec=ranker_spec)

        raw_list = list(observations)
        if mode == "shuffled_order":
            random.Random(202611).shuffle(raw_list)

        batch_sz = 1 if mode == "single_record" else (
            max(1, len(raw_list)) if mode in {"full_batch", "shuffled_order"} else micro_batch_size
        )
        report = feed.ingest_batch(raw_list, micro_batch_size=batch_sz, pad_to_multiple=(mode == "micro_batch"))
        all_samples, _ = rescaler.transform_batch(report.active_records, scaler_spec)
        verdicts = arbiter.arbitrate_batch(report.active_records, all_samples)

        if mode in {"full_batch", "shuffled_order"}:
            summary = reducer.reduce_samples(all_samples, verdicts)
            ranker.accumulate_micro_batch(all_samples, verdicts)
        elif mode == "single_record":
            parts = []
            for sample in all_samples:
                parts.append(reducer.reduce_samples([sample], verdicts))
                ranker.accumulate_micro_batch([sample], verdicts)
            summary = reducer.merge_summaries(parts)
        elif mode == "micro_batch":
            parts = []
            for slc in report.slices:
                slc_samples, _ = rescaler.transform_batch(slc.records, scaler_spec)
                parts.append(reducer.reduce_samples(slc_samples, verdicts))
                ranker.accumulate_micro_batch(slc_samples, verdicts)
            summary = reducer.merge_summaries(parts)
        elif mode == "sharded_split":
            by_shard = feed.partition_by_shard(report.active_records)
            parts, bufs = [], []
            for sid in reversed(sorted(by_shard)):
                sh_samples, _ = rescaler.transform_batch(by_shard[sid], scaler_spec)
                parts.append(reducer.reduce_samples(sh_samples, verdicts))
                bufs.append(ranker.compute_micro_batch_buffer(sh_samples, verdicts))
            summary = reducer.merge_summaries(parts)
            for buf in bufs:
                ranker.accumulate_buffer(buf)
        else:
            raise ValueError(f"Unknown execution topology mode: {mode}")

        ranker.apply_accumulated_step()
        return summary, ranker.weights, ranker.rank_candidates(summary)

    def verify_five_state_equivalence(
        self, observations: Sequence[PaddockObservation], scaler_spec: ScalerSpec,
        ranker_spec: RuleEpochSpec, safety_bounds: ArenaSafetyBounds | None = None,
        micro_batch_size: int = 3, tolerance: float = 1e-12,
    ) -> FiveStateEquivalenceReport:
        bounds = safety_bounds or ArenaSafetyBounds()
        modes = ("full_batch", "single_record", "micro_batch", "shuffled_order", "sharded_split")
        results = {m: self._run_topology(m, observations, scaler_spec, ranker_spec, bounds, micro_batch_size) for m in modes}
        ref_summary, ref_weights, ref_ranked = results["full_batch"]
        ref_snaps = ref_summary.feature_snapshots()
        ref_scores = {item.mix_id: item.score for item in ref_ranked}
        ref_order = tuple(item.mix_id for item in ref_ranked)

        max_mean = max_var = max_w = max_sc = 0.0
        orders: dict[str, tuple[str, ...]] = {}
        orders_ok = True
        for mode, (summary, weights, ranked) in results.items():
            snaps = summary.feature_snapshots()
            for f in FEATURE_FIELDS:
                max_mean = max(max_mean, abs(snaps[f].mean - ref_snaps[f].mean))
                max_var = max(max_var, abs(snaps[f].variance - ref_snaps[f].variance))
                max_w = max(max_w, abs(weights[f] - ref_weights[f]))
            order = tuple(item.mix_id for item in ranked)
            orders[mode] = order
            orders_ok = orders_ok and (order == ref_order)
            for item in ranked:
                max_sc = max(max_sc, abs(item.score - ref_scores.get(item.mix_id, 0.0)))

        passed = orders_ok and max(max_mean, max_var, max_w, max_sc) <= tolerance
        return FiveStateEquivalenceReport(passed, tolerance, max_mean, max_var, max_w, max_sc, ref_order, orders)

    def _execute_bench_pass(
        self, records: Sequence[PaddockObservation], batch_size: int,
        scaler_spec: ScalerSpec, ranker_spec: RuleEpochSpec, bounds: ArenaSafetyBounds,
    ) -> tuple[float, list[float]]:
        feed = PaddockFeedService(default_batch_size=batch_size)
        rescaler = SandRescaleService(default_spec=scaler_spec)
        arbiter = HoofArbiterService(bounds=bounds)
        reducer = FeltReducerService()
        ranker = BounceRankerService(spec=ranker_spec)

        t0 = time.perf_counter()
        report = feed.ingest_batch(records, micro_batch_size=batch_size)
        all_samples, _ = rescaler.transform_batch(report.active_records, scaler_spec)
        verdicts = arbiter.arbitrate_batch(report.active_records, all_samples)
        lat_ms: list[float] = []
        parts = []
        for idx in range(0, len(all_samples), batch_size):
            b0 = time.perf_counter()
            chunk = all_samples[idx : idx + batch_size]
            parts.append(reducer.reduce_samples(chunk, verdicts))
            ranker.accumulate_micro_batch(chunk, verdicts)
            lat_ms.append((time.perf_counter() - b0) * 1000.0)
        merged = reducer.merge_summaries(parts)
        ranker.apply_accumulated_step()
        ranker.rank_candidates(merged)
        return (time.perf_counter() - t0) * 1000.0, lat_ms

    def run_throughput_benchmark(
        self, paddocks: int, batch_size: int, scaler_spec: ScalerSpec,
        ranker_spec: RuleEpochSpec, safety_bounds: ArenaSafetyBounds | None = None,
    ) -> BenchmarkReport:
        if paddocks <= 0 or batch_size <= 0:
            raise ValueError("paddocks and batch_size must be positive")
        bounds = safety_bounds or ArenaSafetyBounds()
        half_n = max(16, paddocks // 2)
        half_records = build_sample_paddock_records(count=half_n)
        full_records = build_sample_paddock_records(count=paddocks)

        # Measure both N/2 and N without tracemalloc overhead for true O(N) scaling ratio
        half_ms, _ = self._execute_bench_pass(half_records, batch_size, scaler_spec, ranker_spec, bounds)
        elapsed_ms, batch_ms = self._execute_bench_pass(full_records, batch_size, scaler_spec, ranker_spec, bounds)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        self._execute_bench_pass(full_records, batch_size, scaler_spec, ranker_spec, bounds)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(batch_ms) if batch_ms else [0.0]
        p95_idx = min(len(sorted_lat) - 1, max(0, math.ceil(0.95 * len(sorted_lat)) - 1))
        throughput = (paddocks / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        complexity_ratio = (elapsed_ms / max(half_ms, 1e-6)) / max(paddocks / float(half_n), 1.0)
        return BenchmarkReport(
            paddocks, batch_size, len(batch_ms), elapsed_ms,
            throughput, sorted_lat[p95_idx], peak_bytes / 1024.0, complexity_ratio,
        )
