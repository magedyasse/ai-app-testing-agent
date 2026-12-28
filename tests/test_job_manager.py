"""Unit tests for Stage 4 JobStore (SQLite) and JobManager (background execution)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from app.agent.llm import LLMProvider, LLMResponse, LLMUsage
from app.agent.orchestrator import StepRecord, TestOrchestrator, TestRunResult
from app.agent.planner import GoalPlanner
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.agent.selector import ActionSelector
from app.android.controller import AndroidController
from app.android.observer import CrashCheckResult, ScreenObserver, StabilityResult, parse_screen
from app.services.job_manager import JobManager, JobRequest
from app.storage.database import JobStore


def _make_sample_result(
    *,
    goal: str = "Search wifi",
    package_name: str = "com.android.settings",
    status: str = "PASS",
    failure_category: str = "none",
    summary: str = "All verified.",
) -> TestRunResult:
    plan = TestPlan(
        goal=goal,
        checkpoints=[Checkpoint(id="cp1", description="Wi-Fi visible", expected_texts=["Wi-Fi"], completed=(status == "PASS"))],
    )
    step = StepRecord(
        step_number=1,
        screen_package=package_name,
        before_hash="aaa",
        after_hash="bbb",
        action=AgentAction(action="tap", element_id="e1", reason="Tap search"),
        validation_passed=True,
        validation_error="",
        executed=True,
        execution_error="",
        screen_changed=True,
        newly_verified_checkpoints=["cp1"] if status == "PASS" else [],
        usage=LLMUsage(prompt_tokens=30, completion_tokens=10, total_tokens=40),
    )
    return TestRunResult(
        goal=goal,
        package_name=package_name,
        status=status,  # type: ignore[arg-type]
        failure_category=failure_category,  # type: ignore[arg-type]
        summary=summary,
        plan=plan,
        steps=[step],
        total_steps=1,
        elapsed_seconds=1.25,
        total_prompt_tokens=30,
        total_completion_tokens=10,
        total_tokens=40,
    )


def test_job_manager_persists_completed_job_in_sqlite_across_restarts(tmp_path: Path) -> None:
    db_file = tmp_path / "jobs.db"
    store = JobStore(db_file)
    manager = JobManager(
        store,
        runner=lambda _id, req, _ev: _make_sample_result(goal=req.goal, package_name=req.package_name),
    )

    try:
        submitted = manager.submit_job(
            JobRequest(goal="Search wifi in Settings", package_name="com.android.settings")
        )
        finished = manager.wait_for_job(submitted.id, timeout=5.0)
    finally:
        manager.shutdown(wait=True)

    assert finished is not None
    assert finished.status == "COMPLETED"
    assert finished.test_outcome == "PASS"
    assert finished.failure_category == "none"
    assert finished.result is not None
    assert finished.result["usage"]["total_tokens"] == 40

    # Verify persistence by opening a brand-new JobStore against the same SQLite file.
    reopened_store = JobStore(db_file)
    reloaded = reopened_store.get_job(submitted.id)
    assert reloaded is not None
    assert reloaded.status == "COMPLETED"
    assert reloaded.goal == "Search wifi in Settings"
    assert reloaded.result == finished.result


def test_job_manager_serializes_concurrent_jobs_on_single_worker(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "fifo.db")
    active = 0
    max_concurrent = 0
    order: list[str] = []
    lock = threading.Lock()

    def slow_runner(job_id: str, req: JobRequest, _ev: threading.Event) -> TestRunResult:
        nonlocal active, max_concurrent
        with lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
            order.append(req.goal)
        time.sleep(0.08)
        with lock:
            active -= 1
        return _make_sample_result(goal=req.goal, package_name=req.package_name)

    manager = JobManager(store, runner=slow_runner, max_workers=1)
    try:
        j1 = manager.submit_job(JobRequest(goal="job-1", package_name="com.demo.app"))
        j2 = manager.submit_job(JobRequest(goal="job-2", package_name="com.demo.app"))
        manager.wait_for_job(j1.id, timeout=5.0)
        manager.wait_for_job(j2.id, timeout=5.0)
    finally:
        manager.shutdown(wait=True)

    assert max_concurrent == 1
    assert order == ["job-1", "job-2"]


def test_job_manager_cancels_running_and_queued_jobs_cleanly(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "cancel.db")
    started = threading.Event()

    def cancellable_runner(_id: str, req: JobRequest, cancel_event: threading.Event) -> TestRunResult:
        started.set()
        while not cancel_event.is_set():
            time.sleep(0.02)
        return _make_sample_result(
            goal=req.goal,
            package_name=req.package_name,
            status="INCONCLUSIVE",
            failure_category="cancelled",
            summary="Cancelled cleanly.",
        )

    manager = JobManager(store, runner=cancellable_runner, max_workers=1)
    try:
        j1 = manager.submit_job(JobRequest(goal="long-running", package_name="com.demo.app"))
        j2 = manager.submit_job(JobRequest(goal="queued-behind", package_name="com.demo.app"))

        assert started.wait(timeout=2.0)

        # Cancel queued job j2 before it ever starts, and cancel running job j1 cooperatively.
        cancelled_j2 = manager.cancel_job(j2.id)
        manager.cancel_job(j1.id)
        final_j1 = manager.wait_for_job(j1.id, timeout=5.0)
    finally:
        manager.shutdown(wait=True)

    assert cancelled_j2 is not None and cancelled_j2.status == "CANCELLED"
    assert final_j1 is not None and final_j1.status == "CANCELLED"
    assert final_j1.failure_category == "cancelled"


def test_job_manager_marks_job_failed_on_unhandled_worker_exception(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "fail.db")

    def crashing_runner(_id: str, _req: JobRequest, _ev: threading.Event) -> TestRunResult:
        raise RuntimeError("Emulator disconnected unexpectedly")

    manager = JobManager(store, runner=crashing_runner)
    try:
        j = manager.submit_job(JobRequest(goal="crash test", package_name="com.demo.app"))
        finished = manager.wait_for_job(j.id, timeout=5.0)
    finally:
        manager.shutdown(wait=True)

    assert finished is not None
    assert finished.status == "FAILED"
    assert finished.failure_category == "environment_error"
    assert finished.error_message is not None and "Emulator disconnected" in finished.error_message


def test_orchestrator_respects_cancel_event_before_step() -> None:
    class DummyLLM(LLMProvider):
        def generate_structured(self, *, system_prompt, user_prompt, response_model, temperature=0.0):
            plan = TestPlan(
                goal="Test cancel",
                checkpoints=[Checkpoint(id="cp1", description="Done", expected_texts=["Finished"])],
            )
            return LLMResponse(
                parsed=plan,
                raw_text=plan.model_dump_json(),
                model="dummy",
                usage=LLMUsage(10, 5, 15),
            )

    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    xml = (
        "<hierarchy rotation='0'><node text='Start' package='com.demo' "
        "class='android.widget.TextView' bounds='[0,0][200,100]'/></hierarchy>"
    )
    observer.wait_for_stable_screen.return_value = StabilityResult(
        state=parse_screen(xml), is_stable=True, polls=2, elapsed_seconds=0.1
    )
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    llm = DummyLLM()
    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
    )

    cancel_event = threading.Event()
    cancel_event.set()
    result = orchestrator.run(
        goal="Test cancel",
        package_name="com.demo",
        cancel_event=cancel_event,
    )

    assert result.status == "INCONCLUSIVE"
    assert result.failure_category == "cancelled"
    assert result.total_steps == 0
