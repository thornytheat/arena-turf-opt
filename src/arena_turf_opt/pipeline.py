"""End-to-end orchestration pipeline connecting all seven arena_turf_opt subpackages."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from .bounce_ranker import BounceRankerService, EpochMismatchError, RuleEpochSpec
from .equine_vault import EquineVaultService, IdempotencyConflictError, OptimisticLockError
from .felt_reducer import FeltReducerService
from .footing_probe import FootingProbeService
from .hoof_arbiter import ArenaSafetyBounds, HoofArbiterService
from .paddock_feed import CuringWindow, PaddockFeedService, PaddockObservation, build_sample_paddock_records
from .sand_rescale import SandRescaleService, ScalerSpec

_FALLBACK_MIXES_CFG: dict[str, Any] = {
    "default_epoch": "epoch-2026-q4-v1",
    "scaler_baselines": {
        "sand_mesh_mm": {"median": 0.24, "scale": 0.06, "min_valid": 0.08, "max_valid": 0.85},
        "felt_ratio_pct": {"median": 4.2, "scale": 1.1, "min_valid": 0.0, "max_valid": 14.0},
        "moisture_pct": {"median": 13.5, "scale": 2.4, "min_valid": 2.0, "max_valid": 35.0},
        "rebound_kn": {"median": 68.0, "scale": 12.5, "min_valid": 15.0, "max_valid": 180.0},
        "shear_mpa": {"median": 0.42, "scale": 0.09, "min_valid": 0.05, "max_valid": 1.4},
        "drain_mmh": {"median": 48.0, "scale": 14.0, "min_valid": 2.0, "max_valid": 160.0},
    },
    "initial_weights": {
        "sand_mesh_mm": -0.22, "felt_ratio_pct": 0.46, "moisture_pct": 0.31,
        "rebound_kn": 0.58, "shear_mpa": 0.44, "drain_mmh": 0.27,
    },
    "l2_lambda": 0.015, "learning_rate": 0.08, "clip_norm": 2.5,
    "sentinel_values": [-999.0, -9999.0, 99999.0],
}


def load_default_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load footing mix and arena safety JSON configs with built-in safe fallbacks."""
    cfg_dir = Path(__file__).resolve().parents[2] / "config"
    mixes_path, bounds_path = cfg_dir / "footing_mixes.json", cfg_dir / "arena_bounds.json"
    mixes_cfg = json.loads(mixes_path.read_text(encoding="utf-8")) if mixes_path.is_file() else dict(_FALLBACK_MIXES_CFG)
    bounds_cfg = json.loads(bounds_path.read_text(encoding="utf-8")) if bounds_path.is_file() else {}
    return mixes_cfg, bounds_cfg


class ArenaTurfPipeline:
    """Facade coordinating feed, rescaling, arbitration, reduction, ranking, vault, and probe."""

    def __init__(self, db_path: str = ":memory:") -> None:
        # Serializes composite rank/retract/epoch operations so concurrent HTTP reports
        # are linearizable with shard withdrawal (lock ordering: pipeline -> vault).
        self._op_lock = threading.RLock()
        self._mixes_cfg, self._bounds_cfg = load_default_configs()
        self.feed = PaddockFeedService(default_batch_size=8)
        self.rescaler = SandRescaleService()
        self.bounds = ArenaSafetyBounds.from_config(self._bounds_cfg)
        self.arbiter = HoofArbiterService(bounds=self.bounds)
        self.reducer = FeltReducerService()
        self.probe = FootingProbeService()
        self.vault = EquineVaultService(db_path=db_path)

        default_spec = RuleEpochSpec(
            epoch_id=str(self._mixes_cfg.get("default_epoch", "epoch-2026-q4-v1")),
            initial_weights=self._mixes_cfg["initial_weights"],
            l2_lambda=float(self._mixes_cfg.get("l2_lambda", 0.015)),
            learning_rate=float(self._mixes_cfg.get("learning_rate", 0.08)),
            clip_norm=float(self._mixes_cfg.get("clip_norm", 2.5)),
        )
        active_spec = self.vault.get_active_rule_epoch()
        if active_spec is None:
            ckpt = self.vault.register_rule_epoch(default_spec, activate=True)
            active_spec = default_spec
        else:
            ckpt = self.vault.get_latest_checkpoint(active_spec.epoch_id)

        self.scaler_spec: ScalerSpec = SandRescaleService.spec_from_config(
            self._mixes_cfg, rule_epoch=active_spec.epoch_id
        )
        self.ranker = BounceRankerService(
            spec=active_spec, weights=ckpt.weights if ckpt else active_spec.initial_weights
        )
        if ckpt is not None:
            self.ranker.load_weights(ckpt.weights, step_count=ckpt.step_count)

    def close(self) -> None:
        self.vault.close()

    def register_rule_epoch(
        self, epoch_id: str, weights: Mapping[str, float], l2_lambda: float = 0.015,
        learning_rate: float = 0.08, clip_norm: float = 2.5,
        season_profile: str = "all_weather", activate: bool = True,
    ) -> dict[str, Any]:
        with self._op_lock:
            spec = RuleEpochSpec(epoch_id, weights, l2_lambda, learning_rate, clip_norm, season_profile)
            ckpt = self.vault.register_rule_epoch(spec, activate=activate)
            if activate:
                self.scaler_spec = SandRescaleService.spec_from_config(self._mixes_cfg, rule_epoch=spec.epoch_id)
                self.ranker.reset_for_epoch(spec, weights=ckpt.weights)
            return {"epoch_id": spec.epoch_id, "activated": activate, "checkpoint": ckpt.to_dict()}

    def rank_and_commit_batch(
        self, batch_id: str, records: Sequence[PaddockObservation | Mapping[str, Any]],
        rule_epoch: str | None = None, window_start: int | None = None,
        window_end: int | None = None, micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        """Serialize a full batch commit against concurrent shard retractions."""
        with self._op_lock:
            return self._rank_and_commit_batch(
                batch_id, records, rule_epoch, window_start, window_end, micro_batch_size
            )

    def _process_batch(
        self,
        batch_id: str,
        records: Sequence[PaddockObservation | Mapping[str, Any]],
        target_epoch: str,
        window: CuringWindow | None,
        micro_batch_size: int,
        ranker: BounceRankerService,
        scaler_spec: ScalerSpec | None = None,
    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        """Run feed clipping -> rescale -> arbitration -> reduction -> ranking -> one step.

        The same deterministic path backs live commits and retraction reconstruction,
        so a rebuilt batch is byte-for-byte the counterfactual batch that would have run
        had every retracted shard never reported. Micro-batch slicing does not change the
        accumulated fixed-point gradient or the single normalized optimizer step.
        """
        spec = scaler_spec or self.scaler_spec
        feed_rep = self.feed.ingest_batch(
            records, window=window, micro_batch_size=micro_batch_size, pad_to_multiple=True
        )
        all_samples, rescale_sum = self.rescaler.transform_batch(feed_rep.active_records, spec)
        arb_rep = self.arbiter.arbitrate_batch(feed_rep.active_records, all_samples)

        parts = []
        for slc in feed_rep.slices:
            slc_samples, _ = self.rescaler.transform_batch(slc.records, spec)
            parts.append(self.reducer.reduce_samples(slc_samples, arb_rep))
            ranker.accumulate_micro_batch(slc_samples, arb_rep)

        summary = self.reducer.merge_summaries(parts)
        pre_ranked = ranker.rank_candidates(summary)
        step_res = ranker.apply_accumulated_step()
        post_ranked = ranker.rank_candidates(summary)
        reconciliation = self.probe.reconcile_ranking_residuals(pre_ranked, post_ranked)

        shard_records: dict[str, list[dict[str, Any]]] = {}
        for rec in feed_rep.active_records:
            shard_records.setdefault(rec.shard_id, []).append(rec.to_dict())

        response: dict[str, Any] = {
            "batch_id": batch_id, "rule_epoch": target_epoch, "idempotent_replay": False,
            "active_count": summary.active_count,
            "clipped_before": feed_rep.clipped_before, "clipped_after": feed_rep.clipped_after,
            "padded_masked": feed_rep.padded_masked,
            "sentinel_imputations": rescale_sum.sentinel_imputations,
            "extreme_remappings": rescale_sum.extreme_remappings,
            "quarantined_shards": list(arb_rep.quarantined_shards),
            "protected_csi5_ids": list(arb_rep.protected_csi5_ids),
            "step_index": step_res.step_index, "gradient_clipped": step_res.clipped,
            "weights": dict(step_res.weights_after),
            "ranked_mixes": [item.to_dict() for item in post_ranked],
            "reconciliation": reconciliation.to_dict(),
            "moment_summary": {k: v.to_dict() for k, v in summary.feature_snapshots().items()},
        }
        return response, shard_records

    def _rank_and_commit_batch(
        self, batch_id: str, records: Sequence[PaddockObservation | Mapping[str, Any]],
        rule_epoch: str | None = None, window_start: int | None = None,
        window_end: int | None = None, micro_batch_size: int = 4,
    ) -> dict[str, Any]:
        target_epoch = rule_epoch or self.ranker.epoch_id
        if target_epoch != self.ranker.epoch_id:
            raise EpochMismatchError(f"Batch {batch_id!r} targets {target_epoch!r} != {self.ranker.epoch_id!r}")
        coerced = self.feed.coerce_observations(records)
        payload_digest = EquineVaultService.compute_digest({
            "batch_id": batch_id, "rule_epoch": target_epoch,
            "window_start": window_start, "window_end": window_end,
            "records": [r.to_dict() for r in sorted(coerced, key=lambda rec: rec.canonical_key())],
        })
        existing = self.vault.check_batch_receipt(batch_id, payload_digest)
        if existing is not None:
            # A receipt refreshed by a retraction already carries the rebuilt valid ranking;
            # an ordinary receipt carries its original idempotent response.
            return dict(existing.response_payload, idempotent_replay=True)

        # Once a shard withdrawal is effective, no newly processed batch may admit its
        # observations even if the request still resends the original payload.
        retracted_shards = self.vault.get_retracted_shards(target_epoch)
        if retracted_shards:
            coerced = [rec for rec in coerced if rec.shard_id not in retracted_shards]

        window = CuringWindow(window_start, window_end) if (window_start is not None and window_end is not None) else None
        response, shard_records = self._process_batch(
            batch_id, coerced, target_epoch, window, micro_batch_size, self.ranker
        )

        latest = self.vault.get_latest_checkpoint()
        _, new_ckpt = self.vault.commit_batch_checkpoint(
            batch_id, payload_digest, target_epoch, latest.version if latest else 0,
            response["weights"], response["step_index"], shard_records, response,
        )
        response["checkpoint_version"] = new_ckpt.version
        return response

    def _replay_history_for_retraction(
        self, epoch_spec: RuleEpochSpec, replay_batches: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Rebuild the checkpoint and per-batch rankings as if withdrawn shards never reported.

        Each stored batch is replayed in ledger commit order as its own optimizer step on a
        fresh ranker seeded from the epoch initial weights, using the epoch-frozen scaler.
        The returned per-batch responses refresh the old idempotent receipts so retries of
        affected batch ids never serve the voided pre-retraction ranking.
        """
        scaler_spec = SandRescaleService.spec_from_config(
            self._mixes_cfg, rule_epoch=epoch_spec.epoch_id
        )
        ranker = BounceRankerService(spec=epoch_spec)
        batch_responses: dict[str, dict[str, Any]] = {}
        all_shards: set[str] = set()
        quarantined_shards: set[str] = set()

        for batch_desc in replay_batches:
            batch_id = str(batch_desc.get("batch_id", ""))
            batch_records = list(batch_desc.get("records") or [])
            response, shard_records = self._process_batch(
                batch_id, batch_records, epoch_spec.epoch_id, None, 4, ranker, scaler_spec
            )
            response["retraction_rebuilt"] = True
            batch_responses[batch_id] = response
            all_shards.update(shard_records.keys())
            quarantined_shards.update(response["quarantined_shards"])

        return {
            "weights": ranker.weights,
            "step_count": ranker.step_count,
            "shards": sorted(all_shards),
            "batch_responses": batch_responses,
            "quarantined_shards": sorted(quarantined_shards),
        }

    def retract_shard(self, shard_id: str, reason: str = "late_venue_retraction") -> dict[str, Any]:
        with self._op_lock:
            res = self.vault.retract_shard(
                shard_id, reason=reason, replay_fn=self._replay_history_for_retraction
            )
            ckpt = self.vault.get_latest_checkpoint(res.epoch_id)
            if ckpt is not None and ckpt.epoch_id == self.ranker.epoch_id:
                self.ranker.load_weights(ckpt.weights, step_count=ckpt.step_count)
            return res.to_dict()

    def run_demo(self) -> dict[str, Any]:
        records = build_sample_paddock_records(count=24, include_csi5=True)
        eq_rep = self.probe.verify_five_state_equivalence(
            records, self.scaler_spec, self.ranker.spec, self.bounds, micro_batch_size=3
        )
        batch_res = self.rank_and_commit_batch("demo-batch-001", records, micro_batch_size=4)
        return {"five_state_equivalence": eq_rep.to_dict(), "batch_result": batch_res}

    def run_benchmark(self, paddocks: int = 600, batch_size: int = 16) -> dict[str, Any]:
        return self.probe.run_throughput_benchmark(
            paddocks, batch_size, self.scaler_spec, self.ranker.spec, self.bounds
        ).to_dict()

    def run_fault_replay(self) -> dict[str, Any]:
        checks: dict[str, Any] = {}
        fault_obs = [
            PaddockObservation("bad-w1", "arena-mud", "shard-bad", "mix-coastal-balanced-38", 1_700_000_100,
                               0.25, 3.5, 29.0, 42.0, 1.18, 6.0, 0.2),
            PaddockObservation("bad-s1", "arena-mud", "shard-bad", "mix-coastal-balanced-38", 1_700_000_200,
                               0.25, 3.5, 14.0, 210.0, 0.45, 30.0, 0.95),
            PaddockObservation("csi5-ok", "arena-grand", "shard-csi5", "mix-jump-pro-50", 1_700_000_300,
                               0.21, 5.0, 13.0, 152.0, 0.48, 56.0, 0.92, event_tier="CSI5_STAR"),
        ]
        verdicts = self.arbiter.arbitrate_batch(fault_obs)
        checks["waterlogged_and_csi5_arbitration"] = {
            "passed": "shard-bad" in verdicts.quarantined_shards and "csi5-ok" in verdicts.protected_csi5_ids,
            "quarantined_shards": list(verdicts.quarantined_shards),
            "protected_csi5_ids": list(verdicts.protected_csi5_ids),
        }

        ext_obs = PaddockObservation("ext-1", "arena-ext", "shard-ext", "mix-baltic-fine-42", 1_700_000_400,
                                     1e120, 1e-120, -999.0, float("nan"), 0.42, 48.0)
        ext_sample = self.rescaler.transform_observation(ext_obs, self.rescaler.fit_spec([ext_obs], self.ranker.epoch_id))
        all_finite = all(math.isfinite(v) for v in ext_sample.features.values())
        checks["extreme_scale_and_sentinel_guard"] = {
            "passed": all_finite and ext_sample.missing_mask["moisture_pct"], "all_finite": all_finite,
        }

        base = 1_000_000_000.0
        snap = self.reducer.reduce_scalar_series([base + 0.125 * k for k in (1, 2, 3, 4, 5)])
        var_err = abs(snap.variance - 0.03125)
        checks["large_offset_cancellation_guard"] = {
            "passed": var_err <= 1e-12, "computed_variance": snap.variance, "abs_error": var_err,
        }

        iso = ArenaTurfPipeline(":memory:")
        epoch_blocked = opt_blocked = idem_blocked = False
        try:
            iso.rank_and_commit_batch("bad-ep", build_sample_paddock_records(4), rule_epoch="epoch-foreign")
        except EpochMismatchError:
            epoch_blocked = True
        try:
            iso.vault.save_checkpoint(iso.ranker.epoch_id, 999, iso.ranker.weights, 1, ("shard-north",))
        except OptimisticLockError:
            opt_blocked = True
        sample_a = build_sample_paddock_records(8)
        iso.rank_and_commit_batch("replay-01", sample_a[:4])
        try:
            iso.rank_and_commit_batch("replay-01", sample_a[4:])
        except IdempotencyConflictError:
            idem_blocked = True
        retract_res = iso.retract_shard("shard-north", reason="fault_replay_retraction")
        iso.close()

        checks["epoch_mismatch_isolation"] = {"passed": epoch_blocked}
        checks["optimistic_lock_and_idempotency"] = {"passed": opt_blocked and idem_blocked}
        checks["late_shard_retraction_rollback"] = {
            "passed": "shard-north" not in retract_res["remaining_shards"]
            and retract_res["new_version"] > retract_res["previous_version"],
            "new_version": retract_res["new_version"],
        }
        return {"all_passed": all(item["passed"] for item in checks.values()), "scenarios": checks}
