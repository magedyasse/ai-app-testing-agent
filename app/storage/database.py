"""SQLite persistence layer for asynchronous Android test jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

JobStatus = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"]
TERMINAL_JOB_STATUSES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "CANCELLED"})


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TestJob:
    """Persistent representation of an asynchronous test job."""

    __test__ = False
    id: str
    goal: str
    package_name: str
    apk_path: str | None
    status: JobStatus
    max_steps: int
    timeout_seconds: float
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    test_outcome: str | None = None
    failure_category: str | None = None
    summary: str | None = None
    result: dict[str, Any] | None = None
    error_message: str | None = None


class JobStore:
    """Thread-safe SQLite repository for test job lifecycle and result storage."""

    def __init__(self, db_path: str | Path = "ai_testing_agent.db") -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS test_jobs (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    package_name TEXT NOT NULL,
                    apk_path TEXT,
                    status TEXT NOT NULL,
                    max_steps INTEGER NOT NULL,
                    timeout_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    test_outcome TEXT,
                    failure_category TEXT,
                    summary TEXT,
                    result_json TEXT,
                    error_message TEXT
                )
                """
            )

    def create_job(self, job: TestJob) -> TestJob:
        """Insert a new PENDING job into SQLite."""
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO test_jobs (
                    id, goal, package_name, apk_path, status,
                    max_steps, timeout_seconds, created_at,
                    started_at, finished_at, test_outcome,
                    failure_category, summary, result_json, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.goal,
                    job.package_name,
                    job.apk_path,
                    job.status,
                    job.max_steps,
                    job.timeout_seconds,
                    job.created_at,
                    job.started_at,
                    job.finished_at,
                    job.test_outcome,
                    job.failure_category,
                    job.summary,
                    json.dumps(job.result) if job.result is not None else None,
                    job.error_message,
                ),
            )
        return job

    def get_job(self, job_id: str) -> TestJob | None:
        """Fetch a single job by ID, or None if it does not exist."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM test_jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(self, *, limit: int = 50) -> list[TestJob]:
        """Return the most recent jobs ordered by creation timestamp descending."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM test_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_job(row) for row in rows]

    def mark_running(self, job_id: str) -> TestJob | None:
        """Transition a PENDING job to RUNNING."""
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE test_jobs
                SET status = 'RUNNING', started_at = ?
                WHERE id = ? AND status = 'PENDING'
                """,
                (now, job_id),
            )
        return self.get_job(job_id)

    def mark_completed(
        self,
        job_id: str,
        *,
        test_outcome: str,
        failure_category: str,
        summary: str,
        result: dict[str, Any],
    ) -> TestJob | None:
        """Persist final completed test result and outcome."""
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE test_jobs
                SET status = 'COMPLETED',
                    finished_at = ?,
                    test_outcome = ?,
                    failure_category = ?,
                    summary = ?,
                    result_json = ?
                WHERE id = ?
                """,
                (now, test_outcome, failure_category, summary, json.dumps(result), job_id),
            )
        return self.get_job(job_id)

    def mark_failed(self, job_id: str, *, error_message: str) -> TestJob | None:
        """Mark a job as FAILED due to an unexpected worker/environment error."""
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE test_jobs
                SET status = 'FAILED',
                    finished_at = ?,
                    failure_category = 'environment_error',
                    error_message = ?,
                    summary = ?
                WHERE id = ?
                """,
                (now, error_message, error_message, job_id),
            )
        return self.get_job(job_id)

    def mark_cancelled(
        self,
        job_id: str,
        *,
        summary: str = "Job cancelled by user.",
        result: dict[str, Any] | None = None,
    ) -> TestJob | None:
        """Mark a PENDING or RUNNING job as CANCELLED."""
        now = utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE test_jobs
                SET status = 'CANCELLED',
                    finished_at = ?,
                    test_outcome = COALESCE(test_outcome, 'INCONCLUSIVE'),
                    failure_category = 'cancelled',
                    summary = ?,
                    result_json = COALESCE(?, result_json)
                WHERE id = ? AND status IN ('PENDING', 'RUNNING')
                """,
                (
                    now,
                    summary,
                    json.dumps(result) if result is not None else None,
                    job_id,
                ),
            )
        return self.get_job(job_id)

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> TestJob:
        raw_result = row["result_json"]
        parsed_result = json.loads(raw_result) if raw_result else None
        return TestJob(
            id=row["id"],
            goal=row["goal"],
            package_name=row["package_name"],
            apk_path=row["apk_path"],
            status=row["status"],
            max_steps=int(row["max_steps"]),
            timeout_seconds=float(row["timeout_seconds"]),
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            test_outcome=row["test_outcome"],
            failure_category=row["failure_category"],
            summary=row["summary"],
            result=parsed_result,
            error_message=row["error_message"],
        )
