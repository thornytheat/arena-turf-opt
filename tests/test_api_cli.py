"""Integration tests for CLI commands and ThreadingHTTPServer domain routes."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from arena_turf_opt.cli import main as cli_main
from arena_turf_opt.http_api import create_http_server
from arena_turf_opt.paddock_feed import FEATURE_FIELDS, build_sample_paddock_records


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmpdir.name, "api_test.sqlite")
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

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, health = self._request("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"], "wal")

        status_r, routes = self._request("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertTrue(
            {
                "/healthz",
                "/routes",
                "/arena/footing/rank",
                "/arena/vault",
                "/arena/shards/retract",
                "/arena/rules",
            }.issubset(paths)
        )

    def test_rank_idempotency_conflict_and_vault_inspection(self) -> None:
        records = [r.to_dict() for r in build_sample_paddock_records(count=12)]
        payload = {"batch_id": "http-batch-01", "micro_batch_size": 4, "records": records}

        s1, r1 = self._request("POST", "/arena/footing/rank", payload)
        self.assertEqual(s1, 200)
        self.assertFalse(r1["idempotent_replay"])
        self.assertGreater(len(r1["ranked_mixes"]), 0)

        # Exact replay returns cached idempotent response
        s2, r2 = self._request("POST", "/arena/footing/rank", payload)
        self.assertEqual(s2, 200)
        self.assertTrue(r2["idempotent_replay"])
        self.assertEqual(r1["checkpoint_version"], r2["checkpoint_version"])

        # Modified payload with same batch_id returns 409 Conflict
        conflict_payload = {
            "batch_id": "http-batch-01",
            "micro_batch_size": 4,
            "records": records[:4],
        }
        s3, _ = self._request("POST", "/arena/footing/rank", conflict_payload)
        self.assertEqual(s3, 409)

        sv, vault = self._request("GET", "/arena/vault")
        self.assertEqual(sv, 200)
        self.assertEqual(vault["latest_checkpoint"]["version"], r1["checkpoint_version"])

    def test_shard_retraction_and_rule_epoch_activation_via_http(self) -> None:
        records = [r.to_dict() for r in build_sample_paddock_records(count=12)]
        self._request("POST", "/arena/footing/rank", {"batch_id": "b-retract", "records": records})

        sr, retracted = self._request(
            "POST", "/arena/shards/retract", {"shard_id": "shard-west", "reason": "sensor_drift"}
        )
        self.assertEqual(sr, 200)
        self.assertNotIn("shard-west", retracted["remaining_shards"])

        new_rule = {
            "epoch_id": "epoch-http-v2",
            "weights": {fname: 0.3 for fname in FEATURE_FIELDS},
            "l2_lambda": 0.02,
            "clip_norm": 2.0,
            "activate": True,
        }
        se, created = self._request("POST", "/arena/rules", new_rule)
        self.assertEqual(se, 201)
        self.assertEqual(created["epoch_id"], "epoch-http-v2")

        # Submitting under old epoch now yields 409 Conflict
        s_old, _ = self._request(
            "POST",
            "/arena/footing/rank",
            {"batch_id": "b-old-epoch", "rule_epoch": "epoch-2026-q4-v1", "records": records[:4]},
        )
        self.assertEqual(s_old, 409)

    def test_cli_demo_returns_zero_and_passes_five_state_equivalence(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["five_state_equivalence"]["passed"])

    def test_cli_bench_outputs_throughput_p95_and_peak_memory(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["bench", "--paddocks", "120", "--batch-size", "12"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["paddocks"], 120)
        self.assertGreater(parsed["throughput_rec_per_sec"], 0.0)
        self.assertGreater(parsed["peak_kb"], 0.0)

    def test_cli_fault_replay_passes_all_scenarios(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_passed"])


if __name__ == "__main__":
    unittest.main()
