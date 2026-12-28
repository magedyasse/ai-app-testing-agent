"""Unit tests for Stage 2 AgentAction schemas, TestPlan, and ActionValidator."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.agent.schemas import AgentAction, Checkpoint, TestPlan
from app.agent.validator import ActionValidator
from app.android.observer import parse_screen

SAMPLE_SCREEN_XML = """<?xml version='1.0' encoding='UTF-8'?>
<hierarchy rotation="0">
  <node text="Welcome" resource-id="com.demo:id/header" class="android.widget.TextView"
        package="com.demo" clickable="false" focusable="false" enabled="true"
        bounds="[50,100][500,180]" />
  <node text="" hint="Search items" resource-id="com.demo:id/search_input"
        class="android.widget.EditText" package="com.demo" clickable="true"
        focusable="true" enabled="true" bounds="[50,220][950,340]" />
  <node text="Submit" resource-id="com.demo:id/btn_submit"
        class="android.widget.Button" package="com.demo" clickable="true"
        focusable="true" enabled="true" bounds="[50,400][950,520]" />
  <node text="Disabled Action" resource-id="com.demo:id/btn_disabled"
        class="android.widget.Button" package="com.demo" clickable="true"
        focusable="true" enabled="false" bounds="[50,560][950,680]" />
</hierarchy>
"""


def test_agent_action_enforces_strict_allowlist_and_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AgentAction(action="shell", reason="try arbitrary command")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        AgentAction(
            action="tap",
            element_id="e3",
            reason="tap submit",
            raw_command="rm -rf /",  # type: ignore[call-arg]
        )


def test_agent_action_validates_required_arguments_per_action_type() -> None:
    with pytest.raises(ValidationError, match="requires 'element_id'"):
        AgentAction(action="tap", reason="missing target")

    with pytest.raises(ValidationError, match="requires non-empty 'text'"):
        AgentAction(action="type_text", element_id="e2", reason="missing text")

    with pytest.raises(ValidationError, match="requires 'direction'"):
        AgentAction(action="scroll", reason="missing direction")

    with pytest.raises(ValidationError, match="requires 'key'"):
        AgentAction(action="press_key", reason="missing key")

    with pytest.raises(ValidationError):
        AgentAction(action="wait", wait_seconds=30.0, reason="exceeds max bound")

    valid = AgentAction(action="wait", wait_seconds=2.0, reason="wait for network load")
    assert valid.wait_seconds == 2.0


def test_test_plan_tracks_current_incomplete_checkpoint() -> None:
    plan = TestPlan(
        goal="Open settings and search wifi",
        checkpoints=[
            Checkpoint(id="cp1", description="Settings opened", expected_texts=["Settings"], completed=True),
            Checkpoint(id="cp2", description="Search results shown", expected_texts=["Wi-Fi"]),
        ],
    )

    assert plan.current_checkpoint is not None
    assert plan.current_checkpoint.id == "cp2"

    plan.checkpoints[1].completed = True
    assert plan.current_checkpoint is None


def test_action_validator_approves_valid_tap_and_type_text() -> None:
    screen = parse_screen(SAMPLE_SCREEN_XML)
    validator = ActionValidator()

    tap_result = validator.validate(
        AgentAction(action="tap", element_id="e3", reason="Tap Submit button"),
        screen,
    )
    assert tap_result.is_valid is True
    assert tap_result.resolved_element is not None
    assert tap_result.resolved_element.text == "Submit"

    type_result = validator.validate(
        AgentAction(action="type_text", element_id="e2", text="milk", reason="Search for milk"),
        screen,
    )
    assert type_result.is_valid is True
    assert type_result.resolved_element is not None
    assert type_result.resolved_element.element_id == "e2"


def test_action_validator_blocks_hallucinated_disabled_and_non_editable_targets() -> None:
    screen = parse_screen(SAMPLE_SCREEN_XML)
    validator = ActionValidator()

    # Hallucinated / stale element ID
    stale = validator.validate(
        AgentAction(action="tap", element_id="e99", reason="Tap invented button"),
        screen,
    )
    assert stale.is_valid is False
    assert "does not exist" in stale.error

    # Disabled button (e4)
    disabled = validator.validate(
        AgentAction(action="tap", element_id="e4", reason="Tap disabled button"),
        screen,
    )
    assert disabled.is_valid is False
    assert "disabled" in disabled.error

    # Non-interactive TextView (e1) cannot receive type_text
    non_editable = validator.validate(
        AgentAction(action="type_text", element_id="e1", text="milk", reason="Type into title"),
        screen,
    )
    assert non_editable.is_valid is False
    assert "neither editable" in non_editable.error

    # Non-ASCII text caught before hitting ADB
    non_ascii = validator.validate(
        AgentAction(action="type_text", element_id="e2", text="حليب", reason="Type Arabic"),
        screen,
    )
    assert non_ascii.is_valid is False
    assert "printable ASCII" in non_ascii.error


def test_action_validator_allows_non_targeted_actions() -> None:
    screen = parse_screen(SAMPLE_SCREEN_XML)
    validator = ActionValidator()

    for action in (
        AgentAction(action="scroll", direction="down", reason="Find item below"),
        AgentAction(action="press_key", key="back", reason="Return to previous screen"),
        AgentAction(action="wait", wait_seconds=1.5, reason="Wait for list update"),
        AgentAction(action="done", reason="Goal appears satisfied"),
        AgentAction(action="fail", reason="Required button missing"),
    ):
        result = validator.validate(action, screen)
        assert result.is_valid is True
