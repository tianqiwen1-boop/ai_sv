"""Durable claim ledger and ordered, phase-aware callback outbox.

Only task routing metadata and callback payloads are stored. Source URLs, image
bytes, prompts and provider secrets are deliberately excluded.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from app.errors import NonRetryableError, RetryableProcessingError
from app.provider_cost import ProviderCostSnapshot


AI_PREVIEW = "AI_PREVIEW"
PATTERN = "PATTERN"
_PHASE_SEQUENCE = {AI_PREVIEW: 1, PATTERN: 2}


class BetaLedger:
    def __init__(self, path: str):
        self.path = str(Path(path).resolve())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS beta_tasks (
                task_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, state TEXT NOT NULL,
                expires REAL NOT NULL, callback TEXT, delivered INTEGER NOT NULL DEFAULT 0,
                provider TEXT, model TEXT, started REAL NOT NULL, remote_job_id TEXT)""")
            self._ensure_column(db, "beta_tasks", "pattern_requested", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column(db, "beta_tasks", "task_expires", "REAL")
            self._ensure_column(db, "beta_tasks", "provider_cost", "TEXT")
            db.execute("""CREATE TABLE IF NOT EXISTS beta_outbox (
                task_id TEXT NOT NULL, phase TEXT NOT NULL, sequence INTEGER NOT NULL,
                payload TEXT NOT NULL, delivered INTEGER NOT NULL DEFAULT 0,
                created REAL NOT NULL, PRIMARY KEY(task_id, phase))""")
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_beta_outbox_pending "
                "ON beta_outbox(delivered, task_id, sequence)"
            )
            # Safe migration from the original single-callback ledger. Existing
            # callbacks are preview terminals; their original JSON is preserved.
            rows = db.execute(
                "SELECT task_id, callback, delivered FROM beta_tasks WHERE callback IS NOT NULL"
            ).fetchall()
            for row in rows:
                try:
                    payload = json.loads(row["callback"])
                    phase = payload.get("callbackPhase") or AI_PREVIEW
                    sequence = _PHASE_SEQUENCE.get(phase, 1)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                db.execute(
                    "INSERT OR IGNORE INTO beta_outbox"
                    "(task_id,phase,sequence,payload,delivered,created) VALUES(?,?,?,?,?,?)",
                    (row["task_id"], phase, sequence, row["callback"], row["delivered"], time.time()),
                )

    @staticmethod
    def _ensure_column(db, table: str, column: str, definition: str) -> None:
        names = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
        if column not in names:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous=FULL")
        try:
            with db:
                yield db
        finally:
            db.close()

    def claim(
        self,
        task_id,
        fingerprint,
        provider,
        model,
        *,
        pattern_requested: bool = False,
        task_expires: float | None = None,
    ):
        now = time.time()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM beta_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row:
                if row["fingerprint"] != fingerprint:
                    raise NonRetryableError("TASK_ID_COLLISION")
                event = db.execute(
                    "SELECT payload FROM beta_outbox WHERE task_id=? ORDER BY sequence DESC LIMIT 1",
                    (task_id,),
                ).fetchone()
                if event:
                    return json.loads(event["payload"])
                # No reclaim or automatic paid resubmit, including after restart.
                raise RetryableProcessingError("BETA_ALREADY_CLAIMED")
            lease_expires = now + 720
            if task_expires is not None:
                try:
                    expires = float(task_expires)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise NonRetryableError("TASK_DEADLINE_INVALID") from exc
                if (isinstance(task_expires, bool) or not math.isfinite(expires)
                        or not math.isfinite(now) or expires > now + 86400):
                    raise NonRetryableError("TASK_DEADLINE_INVALID")
                if expires <= now:
                    raise NonRetryableError("TASK_EXPIRED")
                # New claims inherit the already validated immutable task deadline.
                # Existing rows above retain their original lease and replay rules.
                lease_expires = task_expires = expires
            db.execute(
                "INSERT INTO beta_tasks"
                "(task_id,fingerprint,state,expires,provider,model,started,pattern_requested,task_expires) "
                "VALUES(?,?,'RUNNING',?,?,?,?,?,?)",
                (
                    task_id,
                    fingerprint,
                    lease_expires,
                    provider,
                    model,
                    now,
                    1 if pattern_requested else 0,
                    task_expires,
                ),
            )
        return None

    def remote_job(self, task_id, job_id):
        with self._connect() as db:
            db.execute(
                "UPDATE beta_tasks SET remote_job_id=? WHERE task_id=? AND state='RUNNING'",
                (job_id, task_id),
            )

    def freeze_cost(self, task_id: str, snapshot: ProviderCostSnapshot):
        serialized = snapshot.model_dump_json()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT provider_cost FROM beta_tasks WHERE task_id=?", (task_id,)).fetchone()
            if not row:
                raise RuntimeError("BETA_LEDGER_TASK_MISSING")
            if row["provider_cost"] is not None and row["provider_cost"] != serialized:
                raise NonRetryableError("TASK_ID_COLLISION")
            db.execute("UPDATE beta_tasks SET provider_cost=? WHERE task_id=?", (serialized, task_id))

    @staticmethod
    def _serialize(payload) -> str:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def record_event(self, task_id: str, phase: str, payload: dict):
        if phase not in _PHASE_SEQUENCE:
            raise ValueError("BETA_CALLBACK_PHASE_INVALID")
        value = dict(payload)
        value["callbackPhase"] = phase
        serialized = self._serialize(value)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            task = db.execute("SELECT * FROM beta_tasks WHERE task_id=?", (task_id,)).fetchone()
            if not task:
                raise RuntimeError("BETA_LEDGER_TASK_MISSING")
            existing = db.execute(
                "SELECT payload FROM beta_outbox WHERE task_id=? AND phase=?", (task_id, phase)
            ).fetchone()
            if existing:
                return json.loads(existing["payload"])
            if phase == PATTERN:
                preview = db.execute(
                    "SELECT payload FROM beta_outbox WHERE task_id=? AND phase=?",
                    (task_id, AI_PREVIEW),
                ).fetchone()
                if not preview or json.loads(preview["payload"]).get("status") != "SUCCESS":
                    raise RetryableProcessingError("BETA_PREVIEW_EVENT_REQUIRED")
            db.execute(
                "INSERT INTO beta_outbox(task_id,phase,sequence,payload,created) VALUES(?,?,?,?,?)",
                (task_id, phase, _PHASE_SEQUENCE[phase], serialized, time.time()),
            )
            if phase == AI_PREVIEW:
                next_state = (
                    "PREVIEW_READY"
                    if value.get("status") == "SUCCESS" and task["pattern_requested"]
                    else "TERMINAL"
                )
                db.execute(
                    "UPDATE beta_tasks SET state=?,callback=?,delivered=0 WHERE task_id=?",
                    (next_state, serialized, task_id),
                )
            else:
                db.execute("UPDATE beta_tasks SET state='TERMINAL' WHERE task_id=?", (task_id,))
        return value

    def finish(self, task_id, payload):
        """Backward-compatible alias for the original single preview terminal."""
        with self._connect() as db:
            existing = db.execute(
                "SELECT payload FROM beta_outbox WHERE task_id=? AND phase=?", (task_id, AI_PREVIEW)
            ).fetchone()
        if existing:
            return json.loads(existing["payload"])
        # Preserve the old payload shape for callers that use this legacy API.
        serialized = self._serialize(payload)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM beta_tasks WHERE task_id=?", (task_id,)).fetchone()
            if not row:
                raise RuntimeError("BETA_LEDGER_COMMIT_FAILED")
            existing = db.execute(
                "SELECT payload FROM beta_outbox WHERE task_id=? AND phase=?", (task_id, AI_PREVIEW)
            ).fetchone()
            if existing:
                return json.loads(existing["payload"])
            db.execute(
                "INSERT INTO beta_outbox(task_id,phase,sequence,payload,created) VALUES(?,?,?,?,?)",
                (task_id, AI_PREVIEW, 1, serialized, time.time()),
            )
            db.execute(
                "UPDATE beta_tasks SET state='TERMINAL',callback=?,delivered=0 WHERE task_id=?",
                (serialized, task_id),
            )
        return dict(payload)

    def finish_pre_submit_failure(self, task_id, fingerprint, provider, model, payload):
        """Atomically terminalize an invalid/expired delivery without a provider call."""
        now = time.time()
        value = dict(payload)
        value["callbackPhase"] = AI_PREVIEW
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM beta_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row and row["fingerprint"] != fingerprint:
                raise NonRetryableError("TASK_ID_COLLISION")
            existing = db.execute(
                "SELECT payload FROM beta_outbox WHERE task_id=? AND phase=?", (task_id, AI_PREVIEW)
            ).fetchone()
            if existing:
                return json.loads(existing["payload"])
            if row:
                # A restored claim may have submitted upstream before the worker stopped.
                value["errorCode"] = "PROVIDER_SUBMIT_UNCERTAIN"
                value["errorMessage"] = "生成结果待核对，次数仍在预占。"
                if row["provider_cost"]:
                    value["providerCost"] = json.loads(row["provider_cost"])
            serialized = self._serialize(value)
            if row:
                db.execute(
                    "UPDATE beta_tasks SET state='TERMINAL',callback=?,delivered=0 WHERE task_id=?",
                    (serialized, task_id),
                )
            else:
                db.execute(
                    "INSERT INTO beta_tasks"
                    "(task_id,fingerprint,state,expires,callback,provider,model,started,pattern_requested) "
                    "VALUES(?,?,'TERMINAL',?,?,?,?,?,0)",
                    (task_id, fingerprint, now, serialized, provider, model, now),
                )
            db.execute(
                "INSERT INTO beta_outbox(task_id,phase,sequence,payload,created) VALUES(?,?,?,?,?)",
                (task_id, AI_PREVIEW, 1, serialized, now),
            )
        return value

    def delivered(self, task_id, phase: str | None = None):
        selected = phase or AI_PREVIEW
        with self._connect() as db:
            db.execute(
                "UPDATE beta_outbox SET delivered=1 WHERE task_id=? AND phase=?",
                (task_id, selected),
            )
            if selected == AI_PREVIEW:
                db.execute(
                    "UPDATE beta_tasks SET delivered=1 WHERE task_id=? AND callback IS NOT NULL",
                    (task_id,),
                )

    def events(self, task_id: str):
        with self._connect() as db:
            return [
                json.loads(row["payload"])
                for row in db.execute(
                    "SELECT payload FROM beta_outbox WHERE task_id=? ORDER BY sequence", (task_id,)
                )
            ]

    def pending(self, task_id: str | None = None):
        params: list[object] = []
        where = "o.delivered=0"
        if task_id is not None:
            where += " AND o.task_id=?"
            params.append(task_id)
        # A later phase is never observable before every earlier phase for the
        # same task has been acknowledged by Java.
        sql = f"""SELECT o.payload FROM beta_outbox o
            WHERE {where} AND NOT EXISTS (
                SELECT 1 FROM beta_outbox earlier
                WHERE earlier.task_id=o.task_id AND earlier.sequence<o.sequence
                  AND earlier.delivered=0)
            ORDER BY o.created,o.sequence LIMIT 100"""
        with self._connect() as db:
            return [json.loads(row["payload"]) for row in db.execute(sql, params)]

    def expire_orphans(self):
        now = time.time()
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM beta_tasks WHERE state IN ('RUNNING','PREVIEW_READY') AND expires < ?",
                (now,),
            ).fetchall()
        for row in rows:
            events = self.events(row["task_id"])
            preview = next((event for event in events if event.get("callbackPhase") == AI_PREVIEW), None)
            if preview and preview.get("status") == "SUCCESS" and row["pattern_requested"]:
                self.record_event(
                    row["task_id"],
                    PATTERN,
                    {
                        "taskId": row["task_id"],
                        "status": "FAILED",
                        "success": False,
                        "resultKind": "AI_DESIGN_PREVIEW",
                        "provider": row["provider"],
                        "model": row["model"],
                        "durationMs": max(0, int((now - row["started"]) * 1000)),
                        "patternExperienceStatus": "UNAVAILABLE",
                        "errorCode": "PATTERN_RECOVERY_TIMEOUT",
                        "errorMessage": "体验图纸编译中断，AI 参考图仍可使用。",
                    },
                )
            elif not preview:
                self.record_event(
                    row["task_id"],
                    AI_PREVIEW,
                    {
                        "taskId": row["task_id"],
                        "status": "FAILED",
                        "success": False,
                        "resultKind": "AI_DESIGN_PREVIEW",
                        "provider": row["provider"],
                        "model": row["model"],
                        "durationMs": max(0, int((now - row["started"]) * 1000)),
                        "errorCode": "PROVIDER_SUBMIT_UNCERTAIN",
                        **({"providerCost": json.loads(row["provider_cost"])} if row["provider_cost"] else {}),
                        "errorMessage": "生成结果待核对，次数仍在预占。",
                    },
                )
