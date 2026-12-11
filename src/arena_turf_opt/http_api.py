"""Standard-library ThreadingHTTPServer exposing domain footing ranking endpoints."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .bounce_ranker import EpochMismatchError
from .equine_vault import IdempotencyConflictError, OptimisticLockError
from .pipeline import ArenaTurfPipeline

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active epoch status"},
    {"method": "GET", "path": "/routes", "summary": "Available domain API route table"},
    {"method": "POST", "path": "/arena/footing/rank", "summary": "Ingest, arbitrate, reduce, rank, and commit batch"},
    {"method": "GET", "path": "/arena/vault", "summary": "Inspect SQLite WAL checkpoints, epochs, and receipts"},
    {"method": "POST", "path": "/arena/shards/retract", "summary": "Retract a late arena shard and rebuild checkpoint"},
    {"method": "POST", "path": "/arena/rules", "summary": "Register or activate a footing ranking rule epoch"},
)


class ArenaTurfHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a shared ArenaTurfPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: ArenaTurfPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, ArenaTurfRequestHandler)


class ArenaTurfRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP request handler for equestrian arena footing optimization."""

    server: ArenaTurfHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        length = int(raw_len) if raw_len.isdigit() else 0
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        pipe = self.server.pipeline

        if path == "/healthz":
            ckpt = pipe.vault.get_latest_checkpoint()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "arena_turf_opt",
                    "active_epoch": pipe.ranker.epoch_id,
                    "checkpoint_version": ckpt.version if ckpt else 0,
                    "journal_mode": pipe.vault.journal_mode,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return

        if path == "/arena/vault":
            self._send_json(HTTPStatus.OK, pipe.vault.vault_state().to_dict())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET route: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        pipe = self.server.pipeline
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        try:
            if path == "/arena/footing/rank":
                batch_id = str(body.get("batch_id", "")).strip()
                records = body.get("records")
                if not batch_id or not isinstance(records, list):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "batch_id (non-empty str) and records (list) are required"},
                    )
                    return
                result = pipe.rank_and_commit_batch(
                    batch_id=batch_id,
                    records=records,
                    rule_epoch=body.get("rule_epoch"),
                    window_start=body.get("window_start"),
                    window_end=body.get("window_end"),
                    micro_batch_size=int(body.get("micro_batch_size", 4)),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/arena/shards/retract":
                shard_id = str(body.get("shard_id", "")).strip()
                if not shard_id:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "shard_id is required"})
                    return
                reason = str(body.get("reason", "api_shard_retraction"))
                res = pipe.retract_shard(shard_id=shard_id, reason=reason)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/arena/rules":
                epoch_id = str(body.get("epoch_id", "")).strip()
                weights = body.get("weights")
                if not epoch_id or not isinstance(weights, dict):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "epoch_id (str) and weights (dict) are required"},
                    )
                    return
                res = pipe.register_rule_epoch(
                    epoch_id=epoch_id,
                    weights=weights,
                    l2_lambda=float(body.get("l2_lambda", 0.015)),
                    learning_rate=float(body.get("learning_rate", 0.08)),
                    clip_norm=float(body.get("clip_norm", 2.5)),
                    season_profile=str(body.get("season_profile", "all_weather")),
                    activate=bool(body.get("activate", True)),
                )
                self._send_json(HTTPStatus.CREATED, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {path}"})
        except (IdempotencyConflictError, OptimisticLockError, EpochMismatchError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (KeyError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str = ":memory:",
) -> ArenaTurfHTTPServer:
    """Instantiate a configured ArenaTurfHTTPServer ready to serve_forever."""
    pipeline = ArenaTurfPipeline(db_path=db_path)
    return ArenaTurfHTTPServer((host, port), pipeline)
