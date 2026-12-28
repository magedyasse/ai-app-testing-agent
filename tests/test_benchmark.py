"""Unit tests for Stage 6 BenchmarkSuite, metric calculations, and BenchmarkRunner."""

from __future__ import annotations

import json
from pathlib import Path

from app.agent.llm import LLMUsage
from app.agent.orchestrator import StepRecord, TestRunResult
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.evaluation.benchmark import (
    BenchmarkRunner,
    BenchmarkScenario,
    BenchmarkSuite,
    ScenarioRunMetric,
    compute_benchmark_metrics,
)


def test_default_benchmark_suite_meets_roadmap_requirements() -> None:
    suite_path = Path(__file__).resolve().parents[1] / "benchmarks" / "scenarios.json"
    suite = BenchmarkSuite.from_file(suite_path)

    assert suite.default_runs_per_scenario >= 3
    assert 15 <= len(suite.scenarios) <= 30

    apps = {s.package_name for s in suite.scenarios}
    assert len(apps) >= 3

    positives = [s for s in suite.scenarios if s.expected_outcome == "PASS"]
    negatives = [s for s in suite.scenarios if s.expected_outcome == "FAIL"]
    assert len(positives) >= 8
    assert len(negatives) >= 4


def test_compute_benchmark_metrics_calculates_all_ten_metrics_accurately() -> None:
    runs = [
        # Positive -> PASS (with recovery!)
        ScenarioRunMetric(
            scenario_id="p1", app_name="Settings", package_name="com.android.settings",
            run_index=1, expected_outcome="PASS", is_negative_test=False,
            actual_status="PASS", failure_category="none", total_steps=2,
            valid_actions=2, total_actions=2, recovery_count=1, elapsed_seconds=10.0,
            prompt_tokens=1000, completion_tokens=200, total_tokens=1200,
            estimated_cost_usd=0.00018, model_name="gemini-3.5-flash-lite",
        ),
        # Positive -> FAIL (false failure, recovery failed)
        ScenarioRunMetric(
            scenario_id="p2", app_name="Settings", package_name="com.android.settings",
            run_index=1, expected_outcome="PASS", is_negative_test=False,
            actual_status="FAIL", failure_category="app_failure", total_steps=4,
            valid_actions=3, total_actions=4, recovery_count=1, elapsed_seconds=20.0,
            prompt_tokens=2000, completion_tokens=400, total_tokens=2400,
            estimated_cost_usd=0.00036, model_name="gemini-3.5-flash-lite",
        ),
        # Negative -> FAIL (bug properly detected!)
        ScenarioRunMetric(
            scenario_id="n1", app_name="Clock", package_name="com.google.android.deskclock",
            run_index=1, expected_outcome="FAIL", is_negative_test=True,
            actual_status="FAIL", failure_category="app_failure", total_steps=2,
            valid_actions=2, total_actions=2, recovery_count=0, elapsed_seconds=8.0,
            prompt_tokens=1000, completion_tokens=200, total_tokens=1200,
            estimated_cost_usd=0.00018, model_name="gemini-3.5-flash-lite",
        ),
        # Negative -> INCONCLUSIVE (not a false pass, counted in inconclusive_rate)
        ScenarioRunMetric(
            scenario_id="n2", app_name="Clock", package_name="com.google.android.deskclock",
            run_index=1, expected_outcome="FAIL", is_negative_test=True,
            actual_status="INCONCLUSIVE", failure_category="max_steps", total_steps=6,
            valid_actions=5, total_actions=6, recovery_count=0, elapsed_seconds=30.0,
            prompt_tokens=3000, completion_tokens=600, total_tokens=3600,
            estimated_cost_usd=0.00054, model_name="gemini-3.5-flash-lite",
        ),
    ]

    metrics = compute_benchmark_metrics(runs)

    assert metrics.total_runs == 4
    assert metrics.goal_completion_rate == 0.5      # 1 of 2 positive passed
    assert metrics.false_pass_rate == 0.0           # 0 of 2 negative falsely passed!
    assert metrics.false_failure_rate == 0.5        # 1 of 2 positive failed
    assert metrics.bug_detection_rate == 0.5        # 1 of 2 negative returned FAIL
    assert metrics.inconclusive_rate == 0.25        # 1 of 4 total inconclusive
    assert metrics.action_validity_rate == round(12 / 14, 4)
    assert metrics.recovery_success_rate == 0.5     # 1 of 2 recovered runs matched expected
    assert metrics.avg_steps_per_test == 3.5
    assert metrics.avg_latency_seconds == 17.0
    assert metrics.total_tokens == 8400
    assert metrics.total_cost_usd == 0.00126


def test_benchmark_runner_executes_three_runs_and_writes_reports(tmp_path: Path) -> None:
    suite = BenchmarkSuite(
        name="mini-suite",
        description="Two-scenario smoke suite",
        default_runs_per_scenario=3,
        scenarios=[
            BenchmarkScenario(
                id="s1", app_name="Settings", package_name="com.android.settings",
                goal="Open display", expected_outcome="PASS",
            ),
            BenchmarkScenario(
                id="s2", app_name="Settings", package_name="com.android.settings",
                goal="Open nonexistent toggle", expected_outcome="FAIL", is_negative_test=True,
            ),
        ],
    )

    def fake_runner(scenario: BenchmarkScenario, _run_idx: int, _out: Path) -> TestRunResult:
        plan = TestPlan(
            goal=scenario.goal,
            checkpoints=[Checkpoint(id="cp1", description="Check", expected_texts=["OK"])],
        )
        step = StepRecord(
            step_number=1,
            screen_package=scenario.package_name,
            before_hash="a",
            after_hash="b",
            action=AgentAction(action="tap", element_id="e1", reason="Tap"),
            validation_passed=True,
            validation_error="",
            executed=True,
            execution_error="",
            screen_changed=True,
            newly_verified_checkpoints=["cp1"] if scenario.expected_outcome == "PASS" else [],
            usage=LLMUsage(100, 50, 150),
        )
        return TestRunResult(
            goal=scenario.goal,
            package_name=scenario.package_name,
            status=scenario.expected_outcome,
            failure_category="none" if scenario.expected_outcome == "PASS" else "app_failure",
            summary="Synthetic benchmark run.",
            plan=plan,
            steps=[step],
            total_steps=1,
            elapsed_seconds=2.0,
            total_prompt_tokens=100,
            total_completion_tokens=50,
            total_tokens=150,
            model_name="gemini-3.5-flash-lite",
        )

    runner = BenchmarkRunner(run_fn=fake_runner)
    metrics, runs, json_path, md_path = runner.run_suite(suite, output_dir=tmp_path)

    assert len(runs) == 6  # 2 scenarios * 3 runs each
    assert metrics.goal_completion_rate == 1.0
    assert metrics.false_pass_rate == 0.0
    assert metrics.bug_detection_rate == 1.0

    assert json_path.exists() and md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["runs_per_scenario"] == 3
    assert len(data["runs"]) == 6

    md = md_path.read_text(encoding="utf-8")
    assert "## Aggregate Metrics" in md
    assert "## Known Limitations" in md
    assert "False pass rate" in md
