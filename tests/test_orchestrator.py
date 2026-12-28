"""Unit tests for TestOrchestrator (Observe->Decide->Validate->Act->Verify loop)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from app.agent.llm import LLMProvider, LLMResponse, LLMUsage
from app.agent.orchestrator import TestOrchestrator
from app.agent.planner import GoalPlanner
from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.agent.selector import ActionSelector
from app.android.controller import AndroidController
from app.android.observer import CrashCheckResult, ScreenObserver, StabilityResult, parse_screen

SCREEN_HOME_XML = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node text="Settings" resource-id="com.android.settings:id/title"
        class="android.widget.TextView" package="com.android.settings"
        clickable="false" enabled="true" bounds="[50,100][500,180]" />
  <node text="Search settings" resource-id="com.android.settings:id/search_bar"
        class="android.widget.EditText" package="com.android.settings"
        clickable="true" focusable="true" focused="false" enabled="true"
        bounds="[50,220][950,340]" />
</hierarchy>"""

SCREEN_RESULTS_XML = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node text="wifi" resource-id="com.android.settings:id/search_src_text"
        class="android.widget.EditText" package="com.android.settings"
        clickable="true" focusable="true" focused="true" enabled="true"
        bounds="[50,100][950,220]" />
  <node text="Wi-Fi Preferences" resource-id="com.android.settings:id/result_1"
        class="android.widget.TextView" package="com.android.settings"
        clickable="true" enabled="true" bounds="[50,280][950,400]" />
</hierarchy>"""


class ScriptedLLMProvider(LLMProvider):
    """Returns a scripted sequence of structured responses for deterministic loop tests."""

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
            model="scripted-test-model",
            usage=LLMUsage(prompt_tokens=50, completion_tokens=15, total_tokens=65),
        )


def _stable(xml: str) -> StabilityResult:
    return StabilityResult(state=parse_screen(xml), is_stable=True, polls=2, elapsed_seconds=0.3)


def test_orchestrator_completes_scenario_with_independent_verification() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.side_effect = [
        _stable(SCREEN_HOME_XML),
        _stable(SCREEN_RESULTS_XML),
    ]
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Search for wifi in Settings",
        checkpoints=[
            Checkpoint(id="cp1", description="Settings opened", expected_texts=["Settings"]),
            Checkpoint(id="cp2", description="Wi-Fi results shown", expected_texts=["Wi-Fi"]),
        ],
    )
    llm = ScriptedLLMProvider(
        [
            plan,
            AgentAction(action="type_text", element_id="e2", text="wifi", reason="Type wifi in search"),
        ]
    )

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=5,
    )

    with patch("app.agent.orchestrator.time.sleep"):
        result = orchestrator.run(goal="Search for wifi in Settings", package_name="com.android.settings")

    assert result.status == "PASS"
    assert result.total_steps == 1
    assert all(cp.completed for cp in result.plan.checkpoints)
    # Focused was False on e2, so orchestrator tapped center before typing!
    controller.tap.assert_called_once_with(500, 280)
    controller.type_text.assert_called_once_with("wifi")
    assert result.total_tokens == 130  # 65 for plan + 65 for 1 action


def test_orchestrator_never_trusts_premature_done_without_evidence() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.return_value = _stable(SCREEN_HOME_XML)
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Search for wifi in Settings",
        checkpoints=[
            Checkpoint(id="cp1", description="Wi-Fi results shown", expected_texts=["Wi-Fi Preferences"]),
        ],
    )
    # LLM falsely claims "done" twice even though "Wi-Fi Preferences" is NOT on screen!
    llm = ScriptedLLMProvider(
        [
            plan,
            AgentAction(action="done", reason="I think it succeeded"),
            AgentAction(action="done", reason="Definitely done"),
        ]
    )

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=5,
        max_premature_done=2,
    )

    result = orchestrator.run(goal="Search for wifi in Settings", package_name="com.android.settings")

    assert result.status == "INCONCLUSIVE"
    assert result.plan.checkpoints[0].completed is False
    assert "rejected 'done'" in result.summary


def test_orchestrator_recovers_from_invalid_action_then_succeeds() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.side_effect = [
        _stable(SCREEN_HOME_XML),
        _stable(SCREEN_RESULTS_XML),
    ]
    observer.check_app_crash.return_value = CrashCheckResult(crashed=False, reason="", crash_type=None)

    plan = TestPlan(
        goal="Search wifi",
        checkpoints=[Checkpoint(id="cp1", description="Wi-Fi shown", expected_texts=["Wi-Fi"])],
    )
    llm = ScriptedLLMProvider(
        [
            plan,
            # First action hallucinates e99 -> ActionValidator blocks it without hitting ADB!
            AgentAction(action="tap", element_id="e99", reason="Hallucinated button"),
            # Second action corrects itself and succeeds!
            AgentAction(action="type_text", element_id="e2", text="wifi", reason="Type wifi"),
        ]
    )

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=5,
    )

    with patch("app.agent.orchestrator.time.sleep"):
        result = orchestrator.run(goal="Search wifi", package_name="com.android.settings")

    assert result.status == "PASS"
    assert result.total_steps == 2
    assert result.steps[0].validation_passed is False
    assert result.steps[0].executed is False
    assert result.steps[1].validation_passed is True
    assert result.steps[1].executed is True


def test_orchestrator_stops_with_fail_when_app_crashes() -> None:
    controller = MagicMock(spec=AndroidController)
    observer = MagicMock(spec=ScreenObserver)
    observer.wait_for_stable_screen.side_effect = [
        _stable(SCREEN_HOME_XML),
        _stable(SCREEN_HOME_XML),
    ]
    observer.check_app_crash.side_effect = [
        CrashCheckResult(crashed=False, reason="", crash_type=None),
        CrashCheckResult(crashed=True, reason="App keeps stopping", crash_type="crash_dialog"),
    ]

    plan = TestPlan(
        goal="Tap search",
        checkpoints=[Checkpoint(id="cp1", description="Results", expected_texts=["Wi-Fi"])],
    )
    llm = ScriptedLLMProvider(
        [
            plan,
            AgentAction(action="tap", element_id="e2", reason="Tap search"),
        ]
    )

    orchestrator = TestOrchestrator(
        controller=controller,
        observer=observer,
        planner=GoalPlanner(llm),
        selector=ActionSelector(llm),
        max_steps=5,
    )

    result = orchestrator.run(goal="Tap search", package_name="com.android.settings")

    assert result.status == "FAIL"
    assert "crash" in result.summary.lower()
