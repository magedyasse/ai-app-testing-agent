"""TestOrchestrator: executes the bounded Observe->Decide->Validate->Act->Verify loop."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from app.agent.llm import LLMError, LLMUsage
from app.agent.planner import GoalPlanner
from app.agent.recovery import LoopAndStuckDetector, RecoveryAction, RecoveryManager
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.agent.selector import ActionSelector
from app.agent.validator import ActionValidator
from app.agent.verifier import FailureCategory, VerificationRecord, Verifier
from app.android.controller import ADBError, AndroidController
from app.android.observer import ScreenObserver, ScreenState
from app.reporting.evidence import EvidenceManager
from app.reporting.report import ReportGenerator

TestStatus = Literal["PASS", "FAIL", "INCONCLUSIVE"]


@dataclass(frozen=True)
class StepRecord:
    """Inspectable record of a single iteration inside the agent loop."""

    step_number: int
    screen_package: str
    before_hash: str
    after_hash: str
    action: AgentAction
    validation_passed: bool
    validation_error: str
    executed: bool
    execution_error: str
    screen_changed: bool
    newly_verified_checkpoints: list[str]
    usage: LLMUsage
    screenshot_path: Path | None = None
    xml_snapshot_path: Path | None = None
    recovery_note: str = ""


@dataclass(frozen=True)
class TestRunResult:
    """Final outcome of an autonomous test run with step-level evidence."""

    __test__ = False
    goal: str
    package_name: str
    status: TestStatus
    summary: str
    plan: TestPlan
    steps: list[StepRecord]
    total_steps: int
    elapsed_seconds: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    failure_category: FailureCategory = "none"
    recovery_count: int = 0
    verification_history: list[VerificationRecord] = field(default_factory=list)
    model_name: str = ""
    evidence_dir: Path | None = None
    report_json_path: Path | None = None
    report_markdown_path: Path | None = None


def verify_checkpoint_against_screen(checkpoint: Checkpoint, screen: ScreenState) -> bool:
    """Convenience wrapper delegating single-checkpoint verification to Verifier."""
    return Verifier().verify_checkpoint(checkpoint, screen).verified


def update_verified_checkpoints(plan: TestPlan, screen: ScreenState) -> list[str]:
    """Convenience wrapper delegating ordered plan verification to Verifier."""
    newly_verified, _ = Verifier().verify_plan(plan, screen)
    return newly_verified


class TestOrchestrator:
    """Single-agent orchestrator running Observe -> Decide -> Validate -> Act -> Verify."""

    __test__ = False

    def __init__(
        self,
        *,
        controller: AndroidController,
        observer: ScreenObserver,
        planner: GoalPlanner,
        selector: ActionSelector,
        validator: ActionValidator | None = None,
        verifier: Verifier | None = None,
        recovery_manager: RecoveryManager | None = None,
        max_steps: int = 12,
        max_run_seconds: float = 180.0,
        max_validation_retries: int = 3,
        max_premature_done: int = 2,
        max_repeated_action: int = 2,
        max_stuck_steps: int = 3,
        max_recoveries: int = 2,
        stabilize_timeout: float = 6.0,
        poll_interval: float = 0.3,
        screenshots_dir: str | Path | None = None,
        evidence_manager: EvidenceManager | None = None,
        report_generator: ReportGenerator | None = None,
    ) -> None:
        self.controller = controller
        self.observer = observer
        self.planner = planner
        self.selector = selector
        self.validator = validator or ActionValidator()
        self.verifier = verifier or Verifier()
        self.recovery_manager = recovery_manager or RecoveryManager(max_recoveries=max_recoveries)
        self.max_steps = max_steps
        self.max_run_seconds = max_run_seconds
        self.max_validation_retries = max_validation_retries
        self.max_premature_done = max_premature_done
        self.max_repeated_action = max_repeated_action
        self.max_stuck_steps = max_stuck_steps
        self.stabilize_timeout = stabilize_timeout
        self.poll_interval = poll_interval
        self.screenshots_dir = Path(screenshots_dir) if screenshots_dir is not None else None
        self.evidence_manager = evidence_manager
        self.report_generator = report_generator or ReportGenerator()

    def _step_screenshot_path(self, name: str) -> Path | None:
        if self.evidence_manager is not None:
            return self.evidence_manager.screenshot_path(name)
        if self.screenshots_dir is None:
            return None
        return self.screenshots_dir / f"{name}.png"

    def _save_xml_snapshot(self, name: str, screen: ScreenState) -> Path | None:
        if self.evidence_manager is None:
            return None
        return self.evidence_manager.save_xml_snapshot(name, screen.raw_xml)

    def run(
        self,
        *,
        goal: str,
        package_name: str,
        apk_path: str | Path | None = None,
        reset_before_run: bool = False,
        stop_after_run: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> TestRunResult:
        """Execute a complete local testing scenario end to end with recovery."""
        start_time = time.monotonic()
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        steps: list[StepRecord] = []
        history: list[str] = []
        verification_history: list[VerificationRecord] = []
        recovery_count = 0
        detector = LoopAndStuckDetector(
            max_repeated_action=self.max_repeated_action,
            max_stuck_steps=self.max_stuck_steps,
        )

        if apk_path is not None:
            self.controller.install_apk(apk_path)
        if reset_before_run:
            self.controller.reset_app(package_name)

        self.controller.launch_app(package_name)
        screen = self.observer.wait_for_stable_screen(
            timeout=self.stabilize_timeout,
            poll_interval=self.poll_interval,
            screenshot_path=self._step_screenshot_path("step_00_initial"),
        ).state
        self._save_xml_snapshot("step_00_initial", screen)

        plan, plan_usage = self.planner.create_plan(
            goal,
            app_package=package_name,
            initial_screen=screen,
        )
        prompt_tokens += plan_usage.prompt_tokens
        completion_tokens += plan_usage.completion_tokens
        total_tokens += plan_usage.total_tokens

        try:
            initial_crash = self.observer.check_app_crash(package_name, state=screen)
            if initial_crash.crashed:
                return self._build_result(
                    goal=goal,
                    package_name=package_name,
                    status="FAIL",
                    failure_category="app_crash",
                    summary=f"App crashed immediately after launch: {initial_crash.reason}",
                    plan=plan,
                    steps=steps,
                    start_time=start_time,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    recovery_count=recovery_count,
                    verification_history=verification_history,
                )

            _, initial_records = self.verifier.verify_plan(plan, screen)
            verification_history.extend(initial_records)
            if plan.current_checkpoint is None:
                return self._build_result(
                    goal=goal,
                    package_name=package_name,
                    status="PASS",
                    failure_category="none",
                    summary="All checkpoints independently verified on the initial screen.",
                    plan=plan,
                    steps=steps,
                    start_time=start_time,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    recovery_count=recovery_count,
                    verification_history=verification_history,
                )

            last_error: str | None = None
            consecutive_validation_failures = 0
            premature_done_count = 0

            for step_num in range(1, self.max_steps + 1):
                if cancel_event is not None and cancel_event.is_set():
                    return self._build_result(
                        goal=goal,
                        package_name=package_name,
                        status="INCONCLUSIVE",
                        failure_category="cancelled",
                        summary=f"Test run cancelled before step {step_num}.",
                        plan=plan,
                        steps=steps,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        recovery_count=recovery_count,
                        verification_history=verification_history,
                    )

                if (time.monotonic() - start_time) >= self.max_run_seconds:
                    return self._build_result(
                        goal=goal,
                        package_name=package_name,
                        status="INCONCLUSIVE",
                        failure_category="timeout",
                        summary=f"Test run exceeded max_run_seconds ({self.max_run_seconds}s).",
                        plan=plan,
                        steps=steps,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        recovery_count=recovery_count,
                        verification_history=verification_history,
                    )

                # Proactively handle unexpected system/permission dialogs or accidental launcher exit.
                pre_recovery = self.recovery_manager.propose_recovery(
                    screen=screen,
                    expected_package=package_name,
                    is_loop=False,
                    is_stuck=False,
                    recoveries_used=recovery_count,
                )
                if pre_recovery is not None:
                    screen = self._apply_recovery(pre_recovery, package_name, step_num)
                    recovery_count += 1
                    history.append(f"Recovery {recovery_count}: {pre_recovery.description}")
                    _, rec_records = self.verifier.verify_plan(plan, screen)
                    verification_history.extend(rec_records)
                    if plan.current_checkpoint is None:
                        return self._build_result(
                            goal=goal,
                            package_name=package_name,
                            status="PASS",
                            failure_category="none",
                            summary="All checkpoints verified after unexpected dialog recovery.",
                            plan=plan,
                            steps=steps,
                            start_time=start_time,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            recovery_count=recovery_count,
                            verification_history=verification_history,
                        )

                before_hash = screen.screen_hash
                try:
                    action, usage = self.selector.select_action(
                        plan=plan,
                        screen=screen,
                        history=history,
                        last_error=last_error,
                    )
                except LLMError as exc:
                    return self._build_result(
                        goal=goal,
                        package_name=package_name,
                        status="FAIL",
                        failure_category="environment_error",
                        summary=f"LLM provider error at step {step_num}: {exc}",
                        plan=plan,
                        steps=steps,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        recovery_count=recovery_count,
                        verification_history=verification_history,
                    )

                prompt_tokens += usage.prompt_tokens
                completion_tokens += usage.completion_tokens
                total_tokens += usage.total_tokens

                validation = self.validator.validate(action, screen)
                if not validation.is_valid:
                    consecutive_validation_failures += 1
                    last_error = validation.error
                    steps.append(
                        StepRecord(
                            step_number=step_num,
                            screen_package=screen.package_name,
                            before_hash=before_hash,
                            after_hash=before_hash,
                            action=action,
                            validation_passed=False,
                            validation_error=validation.error,
                            executed=False,
                            execution_error="",
                            screen_changed=False,
                            newly_verified_checkpoints=[],
                            usage=usage,
                        )
                    )
                    history.append(
                        f"Step {step_num}: INVALID {action.action} ({validation.error})"
                    )
                    if consecutive_validation_failures >= self.max_validation_retries:
                        return self._build_result(
                            goal=goal,
                            package_name=package_name,
                            status="FAIL",
                            failure_category="validation_failure",
                            summary=(
                                f"Stopped after {consecutive_validation_failures} consecutive "
                                f"invalid actions. Last error: {validation.error}"
                            ),
                            plan=plan,
                            steps=steps,
                            start_time=start_time,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            recovery_count=recovery_count,
                            verification_history=verification_history,
                        )
                    continue

                consecutive_validation_failures = 0

                if action.action == "fail":
                    steps.append(
                        StepRecord(
                            step_number=step_num,
                            screen_package=screen.package_name,
                            before_hash=before_hash,
                            after_hash=before_hash,
                            action=action,
                            validation_passed=True,
                            validation_error="",
                            executed=False,
                            execution_error="",
                            screen_changed=False,
                            newly_verified_checkpoints=[],
                            usage=usage,
                        )
                    )
                    return self._build_result(
                        goal=goal,
                        package_name=package_name,
                        status="FAIL",
                        failure_category="app_failure",
                        summary=f"Agent reported failure: {action.reason}",
                        plan=plan,
                        steps=steps,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        recovery_count=recovery_count,
                        verification_history=verification_history,
                    )

                if action.action == "done":
                    verified_now, done_records = self.verifier.verify_plan(plan, screen)
                    verification_history.extend(done_records)
                    if plan.current_checkpoint is None:
                        steps.append(
                            StepRecord(
                                step_number=step_num,
                                screen_package=screen.package_name,
                                before_hash=before_hash,
                                after_hash=before_hash,
                                action=action,
                                validation_passed=True,
                                validation_error="",
                                executed=False,
                                execution_error="",
                                screen_changed=False,
                                newly_verified_checkpoints=verified_now,
                                usage=usage,
                            )
                        )
                        return self._build_result(
                            goal=goal,
                            package_name=package_name,
                            status="PASS",
                            failure_category="none",
                            summary="Goal completed and independently verified across all checkpoints.",
                            plan=plan,
                            steps=steps,
                            start_time=start_time,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            recovery_count=recovery_count,
                            verification_history=verification_history,
                        )

                    # Never trust the LLM's 'done' claim without independent verification!
                    premature_done_count += 1
                    remaining = [cp.id for cp in plan.checkpoints if not cp.completed]
                    unverified_msg = (
                        f"Independent verification rejected 'done': remaining unverified "
                        f"checkpoints: {', '.join(remaining)}."
                    )
                    last_error = unverified_msg
                    steps.append(
                        StepRecord(
                            step_number=step_num,
                            screen_package=screen.package_name,
                            before_hash=before_hash,
                            after_hash=before_hash,
                            action=action,
                            validation_passed=True,
                            validation_error="",
                            executed=False,
                            execution_error=unverified_msg,
                            screen_changed=False,
                            newly_verified_checkpoints=verified_now,
                            usage=usage,
                        )
                    )
                    history.append(f"Step {step_num}: REJECTED done ({unverified_msg})")
                    if premature_done_count >= self.max_premature_done:
                        return self._build_result(
                            goal=goal,
                            package_name=package_name,
                            status="INCONCLUSIVE",
                            failure_category="inconclusive_verification",
                            summary=unverified_msg,
                            plan=plan,
                            steps=steps,
                            start_time=start_time,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            recovery_count=recovery_count,
                            verification_history=verification_history,
                        )
                    continue

                # Execute validated action via AndroidController.
                execution_error = ""
                executed = False
                try:
                    self._execute_action(action, validation.resolved_element)
                    executed = True
                except (ADBError, ValueError) as exc:
                    execution_error = str(exc)

                new_screen = self.observer.wait_for_stable_screen(
                    timeout=self.stabilize_timeout,
                    poll_interval=self.poll_interval,
                    screenshot_path=self._step_screenshot_path(f"step_{step_num:02d}"),
                ).state
                xml_snap_path = self._save_xml_snapshot(f"step_{step_num:02d}", new_screen)
                after_hash = new_screen.screen_hash
                screen_changed = before_hash != after_hash
                verified_now, step_records = self.verifier.verify_plan(plan, new_screen)
                verification_history.extend(step_records)

                is_loop, is_stuck = detector.record(
                    before_hash=before_hash,
                    after_hash=after_hash,
                    action=action,
                )

                recovery_note = ""
                screen = new_screen

                crash = self.observer.check_app_crash(package_name, state=screen)
                if crash.crashed:
                    steps.append(
                        StepRecord(
                            step_number=step_num,
                            screen_package=screen.package_name,
                            before_hash=before_hash,
                            after_hash=after_hash,
                            action=action,
                            validation_passed=True,
                            validation_error="",
                            executed=executed,
                            execution_error=execution_error,
                            screen_changed=screen_changed,
                            newly_verified_checkpoints=verified_now,
                            usage=usage,
                            screenshot_path=screen.screenshot_path,
                            xml_snapshot_path=xml_snap_path,
                        )
                    )
                    return self._build_result(
                        goal=goal,
                        package_name=package_name,
                        status="FAIL",
                        failure_category="app_crash",
                        summary=f"App crash detected after step {step_num}: {crash.reason}",
                        plan=plan,
                        steps=steps,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        recovery_count=recovery_count,
                        verification_history=verification_history,
                    )

                if plan.current_checkpoint is None:
                    steps.append(
                        StepRecord(
                            step_number=step_num,
                            screen_package=screen.package_name,
                            before_hash=before_hash,
                            after_hash=after_hash,
                            action=action,
                            validation_passed=True,
                            validation_error="",
                            executed=executed,
                            execution_error=execution_error,
                            screen_changed=screen_changed,
                            newly_verified_checkpoints=verified_now,
                            usage=usage,
                            screenshot_path=screen.screenshot_path,
                            xml_snapshot_path=xml_snap_path,
                        )
                    )
                    return self._build_result(
                        goal=goal,
                        package_name=package_name,
                        status="PASS",
                        failure_category="none",
                        summary=(
                            f"All {len(plan.checkpoints)} checkpoints independently verified "
                            f"in {step_num} step(s)."
                        ),
                        plan=plan,
                        steps=steps,
                        start_time=start_time,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        recovery_count=recovery_count,
                        verification_history=verification_history,
                    )

                if is_loop or is_stuck:
                    post_recovery = self.recovery_manager.propose_recovery(
                        screen=screen,
                        expected_package=package_name,
                        is_loop=is_loop,
                        is_stuck=is_stuck,
                        recoveries_used=recovery_count,
                    )
                    if post_recovery is not None:
                        screen = self._apply_recovery(post_recovery, package_name, step_num)
                        recovery_count += 1
                        recovery_note = post_recovery.description
                        detector.reset_stuck_counter()
                        last_error = (
                            f"Detected {'loop' if is_loop else 'stuck state'}. "
                            f"Recovery applied: {post_recovery.description}. Try a different path."
                        )
                    else:
                        category: FailureCategory = "agent_loop" if is_loop else "agent_stuck"
                        steps.append(
                            StepRecord(
                                step_number=step_num,
                                screen_package=screen.package_name,
                                before_hash=before_hash,
                                after_hash=after_hash,
                                action=action,
                                validation_passed=True,
                                validation_error="",
                                executed=executed,
                                execution_error=execution_error,
                                screen_changed=screen_changed,
                                newly_verified_checkpoints=verified_now,
                                usage=usage,
                                screenshot_path=screen.screenshot_path,
                                xml_snapshot_path=xml_snap_path,
                            )
                        )
                        return self._build_result(
                            goal=goal,
                            package_name=package_name,
                            status="INCONCLUSIVE",
                            failure_category=category,
                            summary=(
                                f"Stopped at step {step_num} due to unrecoverable "
                                f"{'repeated action loop' if is_loop else 'stuck screen state'} "
                                f"(recoveries used: {recovery_count})."
                            ),
                            plan=plan,
                            steps=steps,
                            start_time=start_time,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                            recovery_count=recovery_count,
                            verification_history=verification_history,
                        )
                else:
                    last_error = execution_error or None

                steps.append(
                    StepRecord(
                        step_number=step_num,
                        screen_package=new_screen.package_name,
                        before_hash=before_hash,
                        after_hash=after_hash,
                        action=action,
                        validation_passed=True,
                        validation_error="",
                        executed=executed,
                        execution_error=execution_error,
                        screen_changed=screen_changed,
                        newly_verified_checkpoints=verified_now,
                        usage=usage,
                        screenshot_path=new_screen.screenshot_path,
                        xml_snapshot_path=xml_snap_path,
                        recovery_note=recovery_note,
                    )
                )

                target_desc = (
                    action.element_id
                    or action.direction
                    or action.key
                    or (f"{action.wait_seconds}s" if action.wait_seconds else "")
                )
                history.append(
                    f"Step {step_num}: {action.action}({target_desc}) -> "
                    f"{'changed' if screen_changed else 'no screen change'}"
                )

            remaining = [cp.id for cp in plan.checkpoints if not cp.completed]
            return self._build_result(
                goal=goal,
                package_name=package_name,
                status="INCONCLUSIVE",
                failure_category="max_steps",
                summary=(
                    f"Reached max_steps ({self.max_steps}) without verifying all checkpoints. "
                    f"Remaining: {', '.join(remaining)}."
                ),
                plan=plan,
                steps=steps,
                start_time=start_time,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                recovery_count=recovery_count,
                verification_history=verification_history,
            )
        finally:
            if stop_after_run:
                try:
                    self.controller.stop_app(package_name)
                except ADBError:
                    pass

    def _apply_recovery(
        self,
        recovery: RecoveryAction,
        package_name: str,
        step_num: int,
    ) -> ScreenState:
        if recovery.kind == "dismiss_dialog" and recovery.element is not None:
            self.controller.tap(*recovery.element.center)
        elif recovery.kind == "relaunch_app":
            self.controller.launch_app(package_name)
        elif recovery.kind == "press_back":
            self.controller.press_key("back")

        state = self.observer.wait_for_stable_screen(
            timeout=self.stabilize_timeout,
            poll_interval=self.poll_interval,
            screenshot_path=self._step_screenshot_path(f"step_{step_num:02d}_recovery"),
        ).state
        self._save_xml_snapshot(f"step_{step_num:02d}_recovery", state)
        return state

    def _execute_action(self, action: AgentAction, element: object | None) -> None:
        if action.action == "tap":
            assert element is not None
            self.controller.tap(*element.center)  # type: ignore[attr-defined]
        elif action.action == "type_text":
            assert element is not None and action.text is not None
            if not getattr(element, "focused", False):
                self.controller.tap(*element.center)  # type: ignore[attr-defined]
                time.sleep(0.3)
            self.controller.type_text(action.text)
        elif action.action == "scroll":
            assert action.direction is not None
            self.controller.scroll(action.direction)
        elif action.action == "press_key":
            assert action.key is not None
            self.controller.press_key(action.key)
        elif action.action == "wait":
            assert action.wait_seconds is not None
            time.sleep(action.wait_seconds)

    def _build_result(
        self,
        *,
        goal: str,
        package_name: str,
        status: TestStatus,
        failure_category: FailureCategory,
        summary: str,
        plan: TestPlan,
        steps: list[StepRecord],
        start_time: float,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        recovery_count: int,
        verification_history: list[VerificationRecord],
    ) -> TestRunResult:
        model_name = str(getattr(self.selector.llm, "model", "") or "")
        preliminary = TestRunResult(
            goal=goal,
            package_name=package_name,
            status=status,
            failure_category=failure_category,
            summary=summary,
            plan=plan,
            steps=steps,
            total_steps=len(steps),
            elapsed_seconds=round(time.monotonic() - start_time, 2),
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            recovery_count=recovery_count,
            verification_history=verification_history,
            model_name=model_name,
            evidence_dir=self.evidence_manager.run_dir if self.evidence_manager else None,
        )
        if self.evidence_manager is None:
            return preliminary

        json_path, md_path = self.report_generator.write_reports(
            preliminary,
            self.evidence_manager,
            model_name=model_name,
        )
        return TestRunResult(
            goal=preliminary.goal,
            package_name=preliminary.package_name,
            status=preliminary.status,
            failure_category=preliminary.failure_category,
            summary=preliminary.summary,
            plan=preliminary.plan,
            steps=preliminary.steps,
            total_steps=preliminary.total_steps,
            elapsed_seconds=preliminary.elapsed_seconds,
            total_prompt_tokens=preliminary.total_prompt_tokens,
            total_completion_tokens=preliminary.total_completion_tokens,
            total_tokens=preliminary.total_tokens,
            recovery_count=preliminary.recovery_count,
            verification_history=preliminary.verification_history,
            model_name=preliminary.model_name,
            evidence_dir=self.evidence_manager.run_dir,
            report_json_path=json_path,
            report_markdown_path=md_path,
        )
