"""Unit tests for Stage 3: Verifier, LoopAndStuckDetector, RecoveryManager, and Orchestrator."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from app.agent.llm import LLMProvider, LLMResponse, LLMUsage
from app.agent.orchestrator import TestOrchestrator
from app.agent.planner import GoalPlanner
from app.agent.recovery import LoopAndStuckDetector, RecoveryManager
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.agent.selector import ActionSelector
from app.agent.verifier import Verifier
from app.android.controller import AndroidController
from app.android.observer import CrashCheckResult, ScreenObserver, StabilityResult, parse_screen

PERMISSION_DIALOG_XML = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node text="Allow Demo App to send you notifications?"
        resource-id="com.android.permissioncontroller:id/permission_message"
        class="android.widget.TextView" package="com.google.android.permissioncontroller"
        clickable="false" enabled="true" bounds="[100,800][980,920]" />
  <node text="Allow" resource-id="com.android.permissioncontroller:id/permission_allow_button"
        class="android.widget.Button" package="com.google.android.permissioncontroller"
        clickable="true" enabled="true" bounds="[100,960][980,1080]" />
  <node text="Don't allow" resource-id="com.android.permissioncontroller:id/permission_deny_button"
        class="android.widget.Button" package="com.google.android.permissioncontroller"
        clickable="true" enabled="true" bounds="[100,1100][980,1220]" />
</hierarchy>"""

APP_HOME_XML = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node text="Shopping List" resource-id="com.shop:id/title"
        class="android.widget.TextView" package="com.shop"
        clickable="false" enabled="true" bounds="[50,100][500,180]" />
  <node text="Add Item" resource-id="com.shop:id/btn_add"
        class="android.widget.Button" package="com.shop"
        clickable="true" enabled="true" bounds="[50,250][500,370]" />
</hierarchy>"""

APP_MILK_ADDED_XML = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node text="Shopping List" resource-id="com.shop:id/title"
        class="android.widget.TextView" package="com.shop"
        clickable="false" enabled="true" bounds="[50,100][500,180]" />
  <node text="Milk" resource-id="com.shop:id/item_1"
        class="android.widget.TextView" package="com.shop"
        clickable="false" enabled="true" bounds="[50,250][500,350]" />
</hierarchy>"""


class ScriptedLLM(LLMProvider):
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        temperature: float = 0.0,
    ) -> LLMResponse[Any]:
        obj = self._responses.pop(0)
        return LLMResponse(
            parsed=obj,
            raw_text=obj.model_dump_json(),
            model="scripted-stage3",
            usage=LLMUsage(prompt_tokens=40, completion_tokens=10, total_tokens=50),
        )


def _stable(xml: str) -> StabilityResult:
    return StabilityResult(state=parse_screen(xml), is_stable=True, polls=2, elapsed_seconds=0.2)


def test_verifier_produces_evidence_and_rejects_empty_criteria() -> None:
    verifier = Verifier()
    screen = parse_screen(APP_MILK_ADDED_XML)

    ok = verifier.verify_checkpoint(
        Checkpoint(id="cp1", description="Milk visible", expected_texts=["milk"]),
        screen,
    )
    assert ok.verified is True
    assert "Milk" in ok.evidence

    missing = verifier.verify_checkpoint(
        Checkpoint(id="cp2", description="Bread visible", expected_texts=["bread"]),
        screen,
    )
    assert missing.verified is False
    assert "bread" in missing.evidence

    no_criteria = verifier.verify_checkpoint(
        Checkpoint(id="cp3", description="Vague checkpoint", expected_texts=[]),
        screen,
    )
    assert no_criteria.verified is False


def test_verifier_prevents_edittext_self_echo_false_pass() -> None:
    # Search box contains the typed query "Quantum Teleportation", but results say "No results"!
    search_no_results_xml = """<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="Quantum Teleportation" resource-id="com.android.settings:id/search_src_text"
            class="android.widget.EditText" package="com.google.android.settings.intelligence"
            clickable="true" focusable="true" focused="true" enabled="true"
            bounds="[50,100][950,220]" />
      <node text="No results" resource-id="com.android.settings:id/no_results"
            class="android.widget.TextView" package="com.google.android.settings.intelligence"
            clickable="false" enabled="true" bounds="[100,400][900,500]" />
    </hierarchy>"""
    screen = parse_screen(search_no_results_xml)
    verifier = Verifier()

    # Pure typing checkpoint can verify against EditText...
    typing_cp = Checkpoint(
        id="cp2",
        description="Type 'Quantum Teleportation' in the search field",
        expected_texts=["Quantum Teleportation"],
    )
    assert verifier.verify_checkpoint(typing_cp, screen).verified is True

    # ...but an outcome/toggle checkpoint MUST NOT falsely pass from the EditText echo!
    toggle_cp = Checkpoint(
        id="cp3",
        description="Locate and toggle the Quantum Teleportation setting to enabled",
        expected_texts=["Quantum Teleportation"],
    )
    res = verifier.verify_checkpoint(toggle_cp, screen)
    assert res.verified is False
    assert "non-input UI elements" in res.evidence

    # Also must NOT falsely pass on "No results for Quantum Teleportation"!
    no_results_echo_xml = """<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="No results for Quantum Teleportation"
            resource-id="com.google.android.settings.intelligence:id/no_results_text"
            class="android.widget.TextView" package="com.google.android.settings.intelligence"
            clickable="false" enabled="true" bounds="[0,702][1080,753]" />
    </hierarchy>"""
    res_echo = verifier.verify_checkpoint(toggle_cp, parse_screen(no_results_echo_xml))
    assert res_echo.verified is False


def test_loop_and_stuck_detector() -> None:
    detector = LoopAndStuckDetector(max_repeated_action=2, max_stuck_steps=3)
    tap_e2 = AgentAction(action="tap", element_id="e2", reason="Tap button")
    scroll_down = AgentAction(action="scroll", direction="down", reason="Scroll")

    is_loop, is_stuck = detector.record(before_hash="h1", after_hash="h1", action=tap_e2)
    assert (is_loop, is_stuck) == (False, False)

    # Same action on same screen again -> loop!
    is_loop, is_stuck = detector.record(before_hash="h1", after_hash="h1", action=tap_e2)
    assert is_loop is True
    assert is_stuck is False

    # Third consecutive no-change step (even with a different action) -> stuck!
    is_loop, is_stuck = detector.record(before_hash="h1", after_hash="h1", action=scroll_down)
    assert is_loop is False
    assert is_stuck is True

    # Screen changes -> resets stuck counter.
    is_loop, is_stuck = detector.record(before_hash="h1", after_hash="h2", action=scroll_down)
    assert is_stuck is False
    assert detector.consecutive_no_change == 0


def test_recovery_manager_detects_permission_dialog_and_ignores_in_app_buttons() -> None:
    manager = RecoveryManager(max_recoveries=2)

    perm_btn = manager.detect_unexpected_dialog(parse_screen(PERMISSION_DIALOG_XML))
    assert perm_btn is not None
    assert perm_btn.text == "Allow"

    # Normal in-app button named "Allow" must NOT be hijacked as a system dialog!
    in_app_allow = """<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="Allow" package="com.shop" class="android.widget.Button"
            clickable="true" enabled="true" bounds="[100,100][400,200]" />
    </hierarchy>"""
    assert manager.detect_unexpected_dialog(parse_screen(in_app_allow)) is None

    # Respects max_recoveries bound.
    assert (
        manager.propose_recovery(
            screen=parse_screen(PERMISSION_DIALOG_XML),
            expected_package="com.shop",
            is_loop=False,
            is_stuck=False,
            recoveries_used=2,
        )
        is None
    )


def test_orchestrator_auto_dismisses_unexpected_permission_dialog_and_passes() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.side_effect = [
        _stable(PERMISSION_DIALOG_XML),  # Initial screen blocked by permission popup!
        _stable(APP_HOME_XML),           # After RecoveryManager taps "Allow"
        _stable(APP_MILK_ADDED_XML),     # After Agent taps "Add Item"
    ]
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Add milk to shopping list",
        checkpoints=[
            Checkpoint(id="cp1", description="Milk added", expected_texts=["Milk"]),
        ],
    )
    llm = ScriptedLLM(
        [
            plan,
            AgentAction(action="tap", element_id="e2", reason="Tap Add Item"),
        ]
    )

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=5,
        max_recoveries=2,
    )

    result = orchestrator.run(goal="Add milk to shopping list", package_name="com.shop")

    assert result.status == "PASS"
    assert result.failure_category == "none"
    assert result.recovery_count == 1
    assert len(result.verification_history) >= 1
    # First tap dismissed permission dialog ("Allow" center=(540, 1020)), second tapped "Add Item" (275, 310).
    assert controller.tap.call_args_list[0].args == (540, 1020)
    assert controller.tap.call_args_list[1].args == (275, 310)


def test_orchestrator_stops_with_agent_loop_after_exhausting_recovery() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.return_value = _stable(APP_HOME_XML)
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Add milk",
        checkpoints=[Checkpoint(id="cp1", description="Milk visible", expected_texts=["Milk"])],
    )
    repeated_tap = AgentAction(action="tap", element_id="e2", reason="Tap broken Add button")
    llm = ScriptedLLM([plan, repeated_tap, repeated_tap, repeated_tap])

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=8,
        max_repeated_action=2,
        max_recoveries=1,
    )

    result = orchestrator.run(goal="Add milk", package_name="com.shop")

    assert result.status == "INCONCLUSIVE"
    assert result.failure_category == "agent_loop"
    assert result.recovery_count == 1
    controller.press_key.assert_called_once_with("back")


def test_orchestrator_stops_cleanly_on_run_timeout() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.return_value = _stable(APP_HOME_XML)
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Add milk",
        checkpoints=[Checkpoint(id="cp1", description="Milk visible", expected_texts=["Milk"])],
    )
    llm = ScriptedLLM([plan])

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=5,
        max_run_seconds=10.0,
    )

    # First monotonic() call records start_time=0.0, second checks elapsed=15.0 >= 10.0!
    ticks = iter([0.0, 15.0, 15.1])
    with patch("app.agent.orchestrator.time.monotonic", side_effect=lambda: next(ticks)):
        result = orchestrator.run(goal="Add milk", package_name="com.shop")

    assert result.status == "INCONCLUSIVE"
    assert result.failure_category == "timeout"
    assert result.total_steps == 0
