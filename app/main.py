"""Local CLI entrypoint for running an autonomous Android test scenario."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from app.agent.llm import create_llm_provider
from app.agent.orchestrator import TestOrchestrator
from app.agent.planner import GoalPlanner
from app.agent.selector import ActionSelector
from app.android.controller import AndroidController
from app.android.observer import ScreenObserver
from app.reporting.evidence import EvidenceManager


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AI App Testing Agent locally.")
    parser.add_argument("--package", required=True, help="Target Android package name (e.g., com.android.settings)")
    parser.add_argument("--goal", required=True, help="Natural-language testing goal")
    parser.add_argument("--apk", default=None, help="Optional local APK path to install first")
    parser.add_argument("--reset", action="store_true", help="Clear app data before launching")
    parser.add_argument("--max-steps", type=int, default=10, help="Maximum agent steps (default: 10)")
    parser.add_argument("--timeout", type=float, default=180.0, help="Maximum run duration in seconds (default: 180)")
    parser.add_argument("--artifacts-dir", default="artifacts/runs", help="Base directory for run evidence and reports")
    parser.add_argument("--stop-after", action="store_true", help="Force-stop app when test finishes")
    args = parser.parse_args(argv)

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    evidence = EvidenceManager(args.artifacts_dir, run_id=run_id)

    controller = AndroidController()
    observer = ScreenObserver(controller)
    llm = create_llm_provider()
    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=args.max_steps,
        max_run_seconds=args.timeout,
        evidence_manager=evidence,
    )

    result = orchestrator.run(
        goal=args.goal,
        package_name=args.package,
        apk_path=args.apk,
        reset_before_run=args.reset,
        stop_after_run=args.stop_after,
    )

    print(f"\n=== TEST RESULT: {result.status} ===")
    print(f"Category: {result.failure_category}")
    print(f"Goal:     {result.goal}")
    print(f"Package:  {result.package_name}")
    print(f"Summary:  {result.summary}")
    print(
        f"Steps:    {result.total_steps} | Recoveries: {result.recovery_count} | "
        f"Time: {result.elapsed_seconds}s | Tokens: {result.total_tokens}"
    )
    if result.report_markdown_path:
        print(f"Report:   {result.report_markdown_path}")
    if result.report_json_path:
        print(f"JSON:     {result.report_json_path}")
    print("\nCheckpoints:")
    for cp in result.plan.checkpoints:
        mark = "PASS" if cp.completed else "UNVERIFIED"
        print(
            f"  - [{mark}] {cp.id}: {cp.description} "
            f"(expected_texts={cp.expected_texts}, expected_package={cp.expected_package})"
        )
    print("\nStep History:")
    for step in result.steps:
        print(
            f"  {step.step_number}. {step.action.action} "
            f"[pkg={step.screen_package}] "
            f"(valid={step.validation_passed}, executed={step.executed}, changed={step.screen_changed}) "
            f"- {step.action.reason}"
        )

    return 0 if result.status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
