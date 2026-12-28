"""Reproducible benchmark runner and 10-metric reliability evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.agent.llm import create_llm_provider
from app.agent.orchestrator import TestOrchestrator, TestRunResult, TestStatus
from app.agent.planner import GoalPlanner
from app.agent.selector import ActionSelector
from app.android.controller import AndroidController
from app.android.observer import ScreenObserver
from app.reporting.evidence import EvidenceManager
from app.reporting.report import estimate_model_cost_usd


class BenchmarkScenario(BaseModel):
    """Definition of one benchmark scenario with known expected outcome."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=100)
    app_name: str = Field(min_length=1, max_length=100)
    package_name: str = Field(min_length=3, max_length=255)
    goal: str = Field(min_length=3, max_length=1000)
    expected_outcome: Literal["PASS", "FAIL"]
    is_negative_test: bool = False
    max_steps: int = Field(default=8, ge=1, le=30)
    apk_path: str | None = None
    reset_before_run: bool = False
    tags: list[str] = Field(default_factory=list)


class BenchmarkSuite(BaseModel):
    """Collection of benchmark scenarios loaded from JSON."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1)
    description: str = ""
    default_runs_per_scenario: int = Field(default=3, ge=1, le=20)
    scenarios: list[BenchmarkScenario] = Field(min_length=1)

    @classmethod
    def from_file(cls, path: str | Path) -> BenchmarkSuite:
        raw = Path(path).expanduser().resolve().read_text(encoding="utf-8")
        return cls.model_validate_json(raw)


@dataclass(frozen=True)
class ScenarioRunMetric:
    """Measured telemetry for a single execution of one benchmark scenario."""

    scenario_id: str
    app_name: str
    package_name: str
    run_index: int
    expected_outcome: Literal["PASS", "FAIL"]
    is_negative_test: bool
    actual_status: TestStatus
    failure_category: str
    total_steps: int
    valid_actions: int
    total_actions: int
    recovery_count: int
    elapsed_seconds: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float | None
    model_name: str
    report_markdown_path: str | None = None


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Aggregate benchmark metrics aligned with the Stage 6 evaluation strategy."""

    total_runs: int
    positive_runs: int
    negative_runs: int
    goal_completion_rate: float | None
    false_pass_rate: float | None
    false_failure_rate: float | None
    action_validity_rate: float | None
    recovery_success_rate: float | None
    bug_detection_rate: float | None
    avg_steps_per_test: float
    avg_latency_seconds: float
    total_tokens: int
    total_cost_usd: float | None
    avg_cost_usd: float | None
    inconclusive_rate: float


def _safe_rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


def compute_benchmark_metrics(runs: list[ScenarioRunMetric]) -> BenchmarkMetrics:
    """Compute all 10 Stage 6 evaluation metrics from raw scenario run metrics."""
    total_runs = len(runs)
    positive = [r for r in runs if r.expected_outcome == "PASS"]
    negative = [r for r in runs if r.expected_outcome == "FAIL"]

    positive_passes = sum(1 for r in positive if r.actual_status == "PASS")
    false_passes = sum(1 for r in negative if r.actual_status == "PASS")
    false_failures = sum(1 for r in positive if r.actual_status == "FAIL")
    bugs_detected = sum(1 for r in negative if r.actual_status == "FAIL")
    inconclusive_count = sum(1 for r in runs if r.actual_status == "INCONCLUSIVE")

    total_valid_actions = sum(r.valid_actions for r in runs)
    total_actions = sum(r.total_actions for r in runs)

    recovered_runs = [r for r in runs if r.recovery_count > 0]
    recovery_successes = sum(
        1 for r in recovered_runs if r.actual_status == r.expected_outcome
    )

    avg_steps = round(sum(r.total_steps for r in runs) / total_runs, 2) if total_runs else 0.0
    avg_latency = (
        round(sum(r.elapsed_seconds for r in runs) / total_runs, 2) if total_runs else 0.0
    )
    total_tokens = sum(r.total_tokens for r in runs)

    known_costs = [r.estimated_cost_usd for r in runs if r.estimated_cost_usd is not None]
    total_cost = round(sum(known_costs), 6) if known_costs else None
    avg_cost = round(sum(known_costs) / len(known_costs), 6) if known_costs else None

    return BenchmarkMetrics(
        total_runs=total_runs,
        positive_runs=len(positive),
        negative_runs=len(negative),
        goal_completion_rate=_safe_rate(positive_passes, len(positive)),
        false_pass_rate=_safe_rate(false_passes, len(negative)),
        false_failure_rate=_safe_rate(false_failures, len(positive)),
        action_validity_rate=_safe_rate(total_valid_actions, total_actions),
        recovery_success_rate=_safe_rate(recovery_successes, len(recovered_runs)),
        bug_detection_rate=_safe_rate(bugs_detected, len(negative)),
        avg_steps_per_test=avg_steps,
        avg_latency_seconds=avg_latency,
        total_tokens=total_tokens,
        total_cost_usd=total_cost,
        avg_cost_usd=avg_cost,
        inconclusive_rate=round(inconclusive_count / total_runs, 4) if total_runs else 0.0,
    )


ScenarioRunnerFn = Callable[[BenchmarkScenario, int, Path], TestRunResult]


def default_live_scenario_runner(
    scenario: BenchmarkScenario,
    run_index: int,
    output_dir: Path,
) -> TestRunResult:
    """Execute one benchmark scenario against the live local Android emulator."""
    controller = AndroidController()
    observer = ScreenObserver(controller)
    llm = create_llm_provider()
    run_id = f"{scenario.id}_run{run_index}"
    evidence = EvidenceManager(output_dir / "runs", run_id=run_id)
    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=scenario.max_steps,
        evidence_manager=evidence,
    )
    return orchestrator.run(
        goal=scenario.goal,
        package_name=scenario.package_name,
        apk_path=scenario.apk_path,
        reset_before_run=scenario.reset_before_run,
        stop_after_run=True,
    )


def _format_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


class BenchmarkRunner:
    """Executes a BenchmarkSuite across repeated runs and produces reproducible reports."""

    def __init__(self, *, run_fn: ScenarioRunnerFn | None = None) -> None:
        self._run_fn = run_fn or default_live_scenario_runner

    def run_suite(
        self,
        suite: BenchmarkSuite,
        *,
        output_dir: str | Path,
        runs_per_scenario: int | None = None,
        scenario_ids: set[str] | None = None,
    ) -> tuple[BenchmarkMetrics, list[ScenarioRunMetric], Path, Path]:
        out_path = Path(output_dir).expanduser().resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        repeats = runs_per_scenario if runs_per_scenario is not None else suite.default_runs_per_scenario
        selected = [
            s for s in suite.scenarios if scenario_ids is None or s.id in scenario_ids
        ]
        if not selected:
            raise ValueError("No benchmark scenarios matched the requested filter.")

        run_metrics: list[ScenarioRunMetric] = []
        for scenario in selected:
            for run_idx in range(1, repeats + 1):
                result = self._run_fn(scenario, run_idx, out_path)
                valid_actions = sum(1 for step in result.steps if step.validation_passed)
                cost = estimate_model_cost_usd(
                    result.model_name,
                    result.total_prompt_tokens,
                    result.total_completion_tokens,
                )
                run_metrics.append(
                    ScenarioRunMetric(
                        scenario_id=scenario.id,
                        app_name=scenario.app_name,
                        package_name=scenario.package_name,
                        run_index=run_idx,
                        expected_outcome=scenario.expected_outcome,
                        is_negative_test=scenario.is_negative_test,
                        actual_status=result.status,
                        failure_category=result.failure_category,
                        total_steps=result.total_steps,
                        valid_actions=valid_actions,
                        total_actions=len(result.steps),
                        recovery_count=result.recovery_count,
                        elapsed_seconds=result.elapsed_seconds,
                        prompt_tokens=result.total_prompt_tokens,
                        completion_tokens=result.total_completion_tokens,
                        total_tokens=result.total_tokens,
                        estimated_cost_usd=cost,
                        model_name=result.model_name or "unknown",
                        report_markdown_path=(
                            str(result.report_markdown_path)
                            if result.report_markdown_path
                            else None
                        ),
                    )
                )

        metrics = compute_benchmark_metrics(run_metrics)
        json_path = out_path / "benchmark_results.json"
        md_path = out_path / "benchmark_report.md"

        payload: dict[str, Any] = {
            "suite_name": suite.name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runs_per_scenario": repeats,
            "scenario_count": len(selected),
            "metrics": asdict(metrics),
            "runs": [asdict(r) for r in run_metrics],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path.write_text(
            self.render_markdown(suite, metrics, run_metrics, repeats=repeats),
            encoding="utf-8",
        )
        return metrics, run_metrics, json_path, md_path

    @staticmethod
    def render_markdown(
        suite: BenchmarkSuite,
        metrics: BenchmarkMetrics,
        runs: list[ScenarioRunMetric],
        *,
        repeats: int,
    ) -> str:
        avg_cost_str = (
            f"${metrics.avg_cost_usd:.6f} USD" if metrics.avg_cost_usd is not None else "N/A"
        )
        total_cost_str = (
            f"${metrics.total_cost_usd:.6f} USD" if metrics.total_cost_usd is not None else "N/A"
        )

        lines = [
            f"# Benchmark Report — `{suite.name}`",
            "",
            f"- **Description:** {suite.description}",
            f"- **Runs per scenario:** {repeats}",
            f"- **Total runs:** {metrics.total_runs} (positive: {metrics.positive_runs}, negative: {metrics.negative_runs})",
            "",
            "## Aggregate Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Goal completion rate (positive -> PASS) | {_format_pct(metrics.goal_completion_rate)} |",
            f"| **False pass rate (negative -> PASS)** | **{_format_pct(metrics.false_pass_rate)}** |",
            f"| False failure rate (positive -> FAIL) | {_format_pct(metrics.false_failure_rate)} |",
            f"| Bug detection rate (negative -> FAIL) | {_format_pct(metrics.bug_detection_rate)} |",
            f"| Inconclusive rate | {_format_pct(metrics.inconclusive_rate)} |",
            f"| Action validity rate | {_format_pct(metrics.action_validity_rate)} |",
            f"| Recovery success rate | {_format_pct(metrics.recovery_success_rate)} |",
            f"| Avg steps per test | {metrics.avg_steps_per_test} |",
            f"| Avg execution latency | {metrics.avg_latency_seconds}s |",
            f"| Total tokens | {metrics.total_tokens} |",
            f"| Avg / Total estimated model cost | {avg_cost_str} / {total_cost_str} |",
            "",
            "## Per-Run Breakdown",
            "",
            "| Scenario | App | Run | Expected | Actual | Category | Steps | Latency | Tokens |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in runs:
            lines.append(
                f"| `{r.scenario_id}` | {r.app_name} | {r.run_index} | {r.expected_outcome} | "
                f"**{r.actual_status}** | `{r.failure_category}` | {r.total_steps} | "
                f"{r.elapsed_seconds}s | {r.total_tokens} |"
            )

        lines.extend(
            [
                "",
                "## Known Limitations",
                "",
                "- **XML-only observation:** Custom OpenGL/Canvas views, games, and opaque WebViews may expose incomplete UIAutomator XML.",
                "- **ASCII text input:** Standard `adb shell input text` supports printable ASCII only (non-ASCII/Arabic requires an IME extension such as ADBKeyboard).",
                "- **Checkpoint text matching:** Independent verification relies on expected text hints; overly specific or ambiguous wording from the planner can increase `INCONCLUSIVE` outcomes.",
                "- **Single local emulator:** Jobs execute sequentially on one local host emulator (`max_workers=1`).",
                "- **Estimated model cost:** Cost figures use approximate per-1M-token rates and should be cross-checked against provider billing.",
            ]
        )
        return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible AI App Testing Agent benchmarks.")
    parser.add_argument("--suite", default="benchmarks/scenarios.json", help="Path to benchmark JSON suite")
    parser.add_argument("--runs", type=int, default=None, help="Override runs per scenario (default from suite)")
    parser.add_argument("--scenarios", default=None, help="Optional comma-separated scenario IDs to run")
    parser.add_argument("--output", default="artifacts/benchmark_latest", help="Output folder for reports")
    args = parser.parse_args(argv)

    suite = BenchmarkSuite.from_file(args.suite)
    selected_ids = (
        {item.strip() for item in args.scenarios.split(",") if item.strip()}
        if args.scenarios
        else None
    )

    runner = BenchmarkRunner()
    metrics, _runs, json_path, md_path = runner.run_suite(
        suite,
        output_dir=args.output,
        runs_per_scenario=args.runs,
        scenario_ids=selected_ids,
    )

    print("\n=== BENCHMARK COMPLETE ===")
    print(f"Total runs:           {metrics.total_runs}")
    print(f"Goal completion rate: {_format_pct(metrics.goal_completion_rate)}")
    print(f"False pass rate:      {_format_pct(metrics.false_pass_rate)}")
    print(f"Bug detection rate:   {_format_pct(metrics.bug_detection_rate)}")
    print(f"Inconclusive rate:    {_format_pct(metrics.inconclusive_rate)}")
    print(f"Action validity rate: {_format_pct(metrics.action_validity_rate)}")
    print(f"Avg steps / latency:  {metrics.avg_steps_per_test} steps / {metrics.avg_latency_seconds}s")
    print(f"Markdown report:      {md_path}")
    print(f"JSON results:         {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
