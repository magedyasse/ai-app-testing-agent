"""Tests for the FastAPI dashboard UI and per-step screenshot/XML artifact endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.agent.llm import LLMUsage
from app.agent.orchestrator import StepRecord, TestRunResult
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.api import create_app
from app.services.job_manager import JobManager, JobRequest
from app.storage.database import JobStore


def test_dashboard_html_and_step_artifact_endpoints(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "dash.db")
    shot_file = tmp_path / "step_01.png"
    shot_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDRfake")
    xml_file = tmp_path / "step_01.xml"
    xml_file.write_text("<hierarchy rotation='0'><node text='Wi-Fi'/></hierarchy>", encoding="utf-8")

    def runner(_id: str, req: JobRequest, _ev: Any) -> TestRunResult:
        plan = TestPlan(
            goal=req.goal,
            checkpoints=[Checkpoint(id="cp1", description="Wi-Fi shown", expected_texts=["Wi-Fi"], completed=True)],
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
            newly_verified_checkpoints=["cp1"],
            usage=LLMUsage(50, 15, 65),
            screenshot_path=shot_file,
            xml_snapshot_path=xml_file,
        )
        return TestRunResult(
            goal=req.goal,
            package_name=req.package_name,
            status="PASS",
            failure_category="none",
            summary="Passed with screenshot and XML.",
            plan=plan,
            steps=[step],
            total_steps=1,
            elapsed_seconds=1.1,
            total_prompt_tokens=50,
            total_completion_tokens=15,
            total_tokens=65,
            model_name="gemini-3.5-flash-lite",
        )

    manager = JobManager(store, runner=runner)
    api = create_app(job_manager=manager)

    try:
        with TestClient(api) as client:
            home = client.get("/")
            assert home.status_code == 200
            assert "text/html" in home.headers["content-type"]
            assert "AI App Testing Agent" in home.text

            submit = client.post(
                "/tests",
                json={"goal": "Search wifi", "package_name": "com.android.settings"},
            )
            assert submit.status_code == 202
            job_id = submit.json()["id"]
            manager.wait_for_job(job_id, timeout=5.0)

            shot_resp = client.get(f"/tests/{job_id}/steps/1/screenshot")
            assert shot_resp.status_code == 200
            assert shot_resp.headers["content-type"] == "image/png"
            assert shot_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

            xml_resp = client.get(f"/tests/{job_id}/steps/1/xml")
            assert xml_resp.status_code == 200
            assert "application/xml" in xml_resp.headers["content-type"]
            assert "<hierarchy" in xml_resp.text

            # Missing step returns 404 cleanly.
            assert client.get(f"/tests/{job_id}/steps/99/screenshot").status_code == 404
            assert client.get("/tests/missing-job/steps/1/xml").status_code == 404
    finally:
        manager.shutdown(wait=True)
