"""Unit and API tests for Stage 5 EvidenceManager and ReportGenerator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.agent.llm import LLMProvider, LLMResponse, LLMUsage
from app.agent.orchestrator import StepRecord, TestOrchestrator, TestRunResult
from app.agent.planner import GoalPlanner
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.agent.selector import ActionSelector
from app.agent.verifier import VerificationRecord
from app.android.controller import AndroidController
from app.android.observer import CrashCheckResult, ScreenObserver, StabilityResult, parse_screen
from app.api import create_app
from app.reporting.evidence import EvidenceManager
from app.reporting.report import ReportGenerator, build_failure_explanation, estimate_model_cost_usd
from app.services.job_manager import JobManager, JobRequest
from app.storage.database import JobStore


def test_estimate_model_cost_usd_handles_known_and_unknown_models() -> None:
    cost = estimate_model_cost_usd("gemini-3.5-flash-lite", prompt_tokens=10_000, completion_tokens=2_000)
    assert cost is not None
    # (10k/1M)*0.10 + (2k/1M)*0.40 = 0.001 + 0.0008 = 0.0018
    assert cost == 0.0018

    assert estimate_model_cost_usd("some-custom-local-llm", 1000, 500) is None


def test_evidence_manager_saves_xml_and_sanitizes_paths(tmp_path: Path) -> None:
    evidence = EvidenceManager(tmp_path, run_id="run 01 / test")
    xml_file = evidence.save_xml_snapshot("step 01", "<hierarchy/>")

    assert xml_file.exists()
    assert xml_file.read_text(encoding="utf-8") == "<hierarchy/>"
    assert xml_file.parent == evidence.xml_dir
    assert evidence.screenshot_path("step_01").parent == evidence.screenshots_dir


def test_report_generator_writes_json_and_markdown_with_failure_explanation(tmp_path: Path) -> None:
    evidence = EvidenceManager(tmp_path, run_id="run_fail_demo")
    plan = TestPlan(
        goal="Sign in and add milk",
        checkpoints=[
            Checkpoint(id="cp1", description="Signed in", expected_texts=["Home"], completed=True),
            Checkpoint(id="cp2", description="Milk added", expected_texts=["Milk"], completed=False),
        ],
    )
    step = StepRecord(
        step_number=1,
        screen_package="com.shop.app",
        before_hash="h1",
        after_hash="h1",
        action=AgentAction(action="tap", element_id="e5", reason="Tap Add Milk"),
        validation_passed=True,
        validation_error="",
        executed=True,
        execution_error="ADB command timed out",
        screen_changed=False,
        newly_verified_checkpoints=[],
        usage=LLMUsage(prompt_tokens=500, completion_tokens=100, total_tokens=600),
        screenshot_path=evidence.screenshot_path("step_01"),
        xml_snapshot_path=evidence.xml_path("step_01"),
    )
    result = TestRunResult(
        goal="Sign in and add milk",
        package_name="com.shop.app",
        status="FAIL",
        failure_category="app_crash",
        summary="App crashed after step 1.",
        plan=plan,
        steps=[step],
        total_steps=1,
        elapsed_seconds=12.4,
        total_prompt_tokens=500,
        total_completion_tokens=100,
        total_tokens=600,
        recovery_count=1,
        verification_history=[
            VerificationRecord(
                checkpoint_id="cp1",
                verified=True,
                evidence="Verified via matched_text='Home'",
                screen_hash="h1",
                screen_package="com.shop.app",
            )
        ],
        model_name="gemini-3.5-flash-lite",
    )

    explanation = build_failure_explanation(result)
    assert explanation is not None
    assert "app_crash" in explanation
    assert "cp2" in explanation

    json_path, md_path = ReportGenerator().write_reports(result, evidence)
    assert json_path.exists() and md_path.exists()

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_json["status"] == "FAIL"
    assert parsed_json["model"]["estimated_cost_usd"] is not None
    assert parsed_json["steps"][0]["xml_snapshot_path"].endswith("step_01.xml")

    md = md_path.read_text(encoding="utf-8")
    assert "# AI App Testing Agent — Test Report (FAIL)" in md
    assert "## Failure Explanation" in md
    assert "step_01.png" in md
    assert "step_01.xml" in md


def test_orchestrator_with_evidence_manager_persists_xml_and_reports(tmp_path: Path) -> None:
    class ScriptedLLM(LLMProvider):
        model = "gemini-3.5-flash-lite"

        def __init__(self, items: list[Any]) -> None:
            self._items = list(items)

        def generate_structured(self, *, system_prompt, user_prompt, response_model, temperature=0.0):
            obj = self._items.pop(0)
            return LLMResponse(
                parsed=obj,
                raw_text=obj.model_dump_json(),
                model=self.model,
                usage=LLMUsage(100, 20, 120),
            )

    xml_start = (
        "<hierarchy rotation='0'><node text='Search' package='com.demo' "
        "class='android.widget.Button' clickable='true' enabled='true' bounds='[0,0][200,100]'/></hierarchy>"
    )
    xml_end = (
        "<hierarchy rotation='0'><node text='Milk' package='com.demo' "
        "class='android.widget.TextView' clickable='false' enabled='true' bounds='[0,0][200,100]'/></hierarchy>"
    )

    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.side_effect = [
        StabilityResult(state=parse_screen(xml_start), is_stable=True, polls=2, elapsed_seconds=0.1),
        StabilityResult(state=parse_screen(xml_end), is_stable=True, polls=2, elapsed_seconds=0.1),
    ]
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Find milk",
        checkpoints=[Checkpoint(id="cp1", description="Milk visible", expected_texts=["Milk"])],
    )
    llm = ScriptedLLM([plan, AgentAction(action="tap", element_id="e1", reason="Tap search")])
    evidence = EvidenceManager(tmp_path, run_id="orch_run_01")

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        evidence_manager=evidence,
    )
    result = orchestrator.run(goal="Find milk", package_name="com.demo")

    assert result.status == "PASS"
    assert result.report_json_path is not None and result.report_json_path.exists()
    assert result.report_markdown_path is not None and result.report_markdown_path.exists()
    assert (evidence.xml_dir / "step_00_initial.xml").exists()
    assert (evidence.xml_dir / "step_01.xml").exists()
    assert result.steps[0].xml_snapshot_path == evidence.xml_dir / "step_01.xml"


def test_api_serves_markdown_report_endpoint(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "report_api.db")

    def quick_runner(_id: str, req: JobRequest, _ev: Any) -> TestRunResult:
        plan = TestPlan(
            goal=req.goal,
            checkpoints=[Checkpoint(id="cp1", description="Done", expected_texts=["OK"], completed=True)],
        )
        return TestRunResult(
            goal=req.goal,
            package_name=req.package_name,
            status="PASS",
            failure_category="none",
            summary="Passed with evidence.",
            plan=plan,
            steps=[],
            total_steps=0,
            elapsed_seconds=0.2,
            total_prompt_tokens=100,
            total_completion_tokens=20,
            total_tokens=120,
            model_name="gemini-3.5-flash-lite",
        )

    manager = JobManager(store, runner=quick_runner)
    api = create_app(job_manager=manager)

    try:
        with TestClient(api) as client:
            submit = client.post(
                "/tests",
                json={"goal": "Verify settings", "package_name": "com.android.settings"},
            )
            job_id = submit.json()["id"]
            manager.wait_for_job(job_id, timeout=5.0)

            report_resp = client.get(f"/tests/{job_id}/report")
            assert report_resp.status_code == 200
            assert "text/markdown" in report_resp.headers["content-type"]
            assert "# AI App Testing Agent — Test Report (PASS)" in report_resp.text
            assert "gemini-3.5-flash-lite" in report_resp.text
    finally:
        manager.shutdown(wait=True)
