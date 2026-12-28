"""Integration tests for the Stage 4 FastAPI backend using TestClient."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.agent.llm import LLMUsage
from app.agent.orchestrator import StepRecord, TestRunResult
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.api import create_app
from app.services.job_manager import JobManager, JobRequest
from app.storage.database import JobStore


def _canned_result(req: JobRequest, *, status: str = "PASS", category: str = "none") -> TestRunResult:
    plan = TestPlan(
        goal=req.goal,
        checkpoints=[
            Checkpoint(id="cp1", description="Verified", expected_texts=["Wi-Fi"], completed=(status == "PASS"))
        ],
    )
    step = StepRecord(
        step_number=1,
        screen_package=req.package_name,
        before_hash="h1",
        after_hash="h2",
        action=AgentAction(action="tap", element_id="e1", reason="Tap search"),
        validation_passed=True,
        validation_error="",
        executed=True,
        execution_error="",
        screen_changed=True,
        newly_verified_checkpoints=["cp1"] if status == "PASS" else [],
        usage=LLMUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )
    return TestRunResult(
        goal=req.goal,
        package_name=req.package_name,
        status=status,  # type: ignore[arg-type]
        failure_category=category,  # type: ignore[arg-type]
        summary="Completed cleanly.",
        plan=plan,
        steps=[step],
        total_steps=1,
        elapsed_seconds=0.5,
        total_prompt_tokens=20,
        total_completion_tokens=10,
        total_tokens=30,
    )


def test_api_submit_poll_and_fetch_result(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "api.db")
    manager = JobManager(store, runner=lambda _id, req, _ev: _canned_result(req))
    api = create_app(job_manager=manager)

    try:
        with TestClient(api) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            submit = client.post(
                "/tests",
                json={
                    "goal": "Search for wifi in Settings",
                    "package_name": "com.android.settings",
                    "max_steps": 6,
                    "timeout_seconds": 60,
                },
            )
            assert submit.status_code == 202
            job_id = submit.json()["id"]

            manager.wait_for_job(job_id, timeout=5.0)

            status_resp = client.get(f"/tests/{job_id}")
            assert status_resp.status_code == 200
            assert status_resp.json()["status"] == "COMPLETED"
            assert status_resp.json()["test_outcome"] == "PASS"

            result_resp = client.get(f"/tests/{job_id}/result")
            assert result_resp.status_code == 200
            body = result_resp.json()
            assert body["test_outcome"] == "PASS"
            assert body["result"]["usage"]["total_tokens"] == 30
            assert len(body["result"]["steps"]) == 1

            listed = client.get("/tests?limit=10")
            assert listed.status_code == 200
            assert any(item["id"] == job_id for item in listed.json())
    finally:
        manager.shutdown(wait=True)


def test_api_returns_409_while_running_and_supports_cancellation(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "cancel_api.db")
    started = threading.Event()

    def blocking_runner(_id: str, req: JobRequest, cancel_event: threading.Event) -> TestRunResult:
        started.set()
        while not cancel_event.is_set():
            time.sleep(0.02)
        return _canned_result(req, status="INCONCLUSIVE", category="cancelled")

    manager = JobManager(store, runner=blocking_runner)
    api = create_app(job_manager=manager)

    try:
        with TestClient(api) as client:
            submit = client.post(
                "/tests",
                json={"goal": "Long test", "package_name": "com.demo.app"},
            )
            assert submit.status_code == 202
            job_id = submit.json()["id"]
            assert started.wait(timeout=2.0)

            # Result is not ready yet -> 409 Conflict.
            not_ready = client.get(f"/tests/{job_id}/result")
            assert not_ready.status_code == 409

            cancel_resp = client.post(f"/tests/{job_id}/cancel")
            assert cancel_resp.status_code == 200

            manager.wait_for_job(job_id, timeout=5.0)

            final_result = client.get(f"/tests/{job_id}/result")
            assert final_result.status_code == 200
            assert final_result.json()["status"] == "CANCELLED"
            assert final_result.json()["failure_category"] == "cancelled"
    finally:
        manager.shutdown(wait=True)


def test_api_validates_inputs_and_returns_404_for_unknown_ids(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "validation_api.db")
    manager = JobManager(store, runner=lambda _id, req, _ev: _canned_result(req))
    api = create_app(job_manager=manager)

    try:
        with TestClient(api) as client:
            # Shell injection in package_name blocked with 422!
            bad_pkg = client.post(
                "/tests",
                json={"goal": "Open app", "package_name": "com.app; rm -rf /"},
            )
            assert bad_pkg.status_code == 422

            # Nonexistent APK rejected with 422!
            bad_apk = client.post(
                "/tests",
                json={
                    "goal": "Install and open",
                    "package_name": "com.demo.app",
                    "apk_path": str(tmp_path / "does_not_exist.apk"),
                },
            )
            assert bad_apk.status_code == 422

            assert client.get("/tests/nonexistent-id").status_code == 404
            assert client.get("/tests/nonexistent-id/result").status_code == 404
            assert client.post("/tests/nonexistent-id/cancel").status_code == 404
    finally:
        manager.shutdown(wait=True)
