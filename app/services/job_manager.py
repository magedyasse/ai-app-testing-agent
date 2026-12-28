"""Background JobManager with FIFO single-emulator execution and cancellation."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.agent.llm import create_llm_provider
from app.agent.orchestrator import TestOrchestrator, TestRunResult
from app.agent.planner import GoalPlanner
from app.agent.selector import ActionSelector
from app.android.controller import AndroidController
from app.android.observer import ScreenObserver
from app.reporting.evidence import EvidenceManager
from app.reporting.report import ReportGenerator
from app.storage.database import TERMINAL_JOB_STATUSES, JobStore, TestJob, utc_now_iso


@dataclass(frozen=True)
class JobRequest:
    """Parameters needed to enqueue an asynchronous Android test job."""

    goal: str
    package_name: str
    apk_path: str | None = None
    reset_before_run: bool = False
    stop_after_run: bool = True
    max_steps: int = 10
    timeout_seconds: float = 180.0


RunnerCallable = Callable[[str, JobRequest, threading.Event], TestRunResult]


def serialize_test_run_result(result: TestRunResult, *, run_id: str = "") -> dict[str, Any]:
    """Convert a TestRunResult into the canonical structured report dictionary."""
    return ReportGenerator().build_report_dict(result, run_id=run_id)


def default_orchestrator_runner(
    job_id: str,
    request: JobRequest,
    cancel_event: threading.Event,
    *,
    artifacts_root: str | Path = "artifacts/runs",
) -> TestRunResult:
    """Default runner that executes a real TestOrchestrator job on the local emulator."""
    controller = AndroidController()
    observer = ScreenObserver(controller)
    llm = create_llm_provider()
    evidence = EvidenceManager(artifacts_root, run_id=job_id)
    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=request.max_steps,
        max_run_seconds=request.timeout_seconds,
        evidence_manager=evidence,
    )
    return orchestrator.run(
        goal=request.goal,
        package_name=request.package_name,
        apk_path=request.apk_path,
        reset_before_run=request.reset_before_run,
        stop_after_run=request.stop_after_run,
        cancel_event=cancel_event,
    )


class JobManager:
    """Manages queued background test jobs with single-emulator FIFO execution."""

    def __init__(
        self,
        store: JobStore,
        *,
        runner: RunnerCallable | None = None,
        max_workers: int = 1,
    ) -> None:
        self.store = store
        self._runner = runner or default_orchestrator_runner
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="android-test-worker",
        )
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._futures: dict[str, Future[None]] = {}

    def submit_job(self, request: JobRequest) -> TestJob:
        """Persist a new PENDING job and schedule it on the background worker."""
        job_id = str(uuid.uuid4())
        job = TestJob(
            id=job_id,
            goal=request.goal,
            package_name=request.package_name,
            apk_path=request.apk_path,
            status="PENDING",
            max_steps=request.max_steps,
            timeout_seconds=request.timeout_seconds,
            created_at=utc_now_iso(),
        )
        self.store.create_job(job)

        cancel_event = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel_event
            future = self._executor.submit(self._execute_job, job_id, request, cancel_event)
            self._futures[job_id] = future

        return job

    def get_job(self, job_id: str) -> TestJob | None:
        return self.store.get_job(job_id)

    def list_jobs(self, *, limit: int = 50) -> list[TestJob]:
        return self.store.list_jobs(limit=limit)

    def cancel_job(self, job_id: str) -> TestJob | None:
        """Request cooperative cancellation of a PENDING or RUNNING job."""
        existing = self.store.get_job(job_id)
        if existing is None:
            return None
        if existing.status in TERMINAL_JOB_STATUSES:
            return existing

        with self._lock:
            cancel_event = self._cancel_events.get(job_id)
            future = self._futures.get(job_id)

        if cancel_event is not None:
            cancel_event.set()

        if future is not None and future.cancel():
            # Cancelled before worker started it.
            self._cleanup_tracking(job_id)
            return self.store.mark_cancelled(job_id, summary="Job cancelled while queued.")

        # If currently running, the worker checks `cancel_event` and persists CANCELLED.
        if existing.status == "PENDING":
            return self.store.mark_cancelled(job_id, summary="Job cancelled before start.")
        return self.store.get_job(job_id)

    def wait_for_job(self, job_id: str, *, timeout: float | None = None) -> TestJob | None:
        """Block until a submitted job finishes (useful for tests and CLI helpers)."""
        with self._lock:
            future = self._futures.get(job_id)
        if future is not None:
            future.result(timeout=timeout)
        return self.store.get_job(job_id)

    def shutdown(self, *, wait: bool = True) -> None:
        """Signal active jobs to stop if non-blocking and shut down the worker pool."""
        if not wait:
            with self._lock:
                for event in self._cancel_events.values():
                    event.set()
        self._executor.shutdown(wait=wait)

    def _execute_job(
        self,
        job_id: str,
        request: JobRequest,
        cancel_event: threading.Event,
    ) -> None:
        try:
            if cancel_event.is_set():
                self.store.mark_cancelled(job_id, summary="Job cancelled before execution started.")
                return

            updated = self.store.mark_running(job_id)
            if updated is None or updated.status != "RUNNING":
                return

            result = self._runner(job_id, request, cancel_event)
            serialized = serialize_test_run_result(result, run_id=job_id)

            if cancel_event.is_set() or result.failure_category == "cancelled":
                self.store.mark_cancelled(
                    job_id,
                    summary=result.summary or "Job cancelled during execution.",
                    result=serialized,
                )
            else:
                self.store.mark_completed(
                    job_id,
                    test_outcome=result.status,
                    failure_category=result.failure_category,
                    summary=result.summary,
                    result=serialized,
                )
        except Exception as exc:  # noqa: BLE001
            self.store.mark_failed(job_id, error_message=f"{type(exc).__name__}: {exc}")
        finally:
            self._cleanup_tracking(job_id)

    def _cleanup_tracking(self, job_id: str) -> None:
        with self._lock:
            self._cancel_events.pop(job_id, None)
            self._futures.pop(job_id, None)
