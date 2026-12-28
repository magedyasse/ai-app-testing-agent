"""Typed Pydantic schemas for LLM inputs/outputs and internal execution results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.android.observer import UIElement

ActionType = Literal[
    "tap",
    "type_text",
    "scroll",
    "press_key",
    "wait",
    "done",
    "fail",
]
ScrollDirection = Literal["down", "up", "left", "right"]
KeyName = Literal["back", "home", "enter", "delete", "tab", "escape"]


class AgentAction(BaseModel):
    """Single structured action proposed by the LLM from the strict allowlist."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: ActionType
    element_id: str | None = Field(
        default=None,
        description="Short element ID from the current ScreenState (e.g., 'e3').",
    )
    text: str | None = Field(
        default=None,
        description="Text to type when action is 'type_text'.",
    )
    direction: ScrollDirection | None = Field(
        default=None,
        description="Scroll direction when action is 'scroll'.",
    )
    key: KeyName | None = Field(
        default=None,
        description="Allowlisted Android system key when action is 'press_key'.",
    )
    wait_seconds: float | None = Field(
        default=None,
        ge=0.5,
        le=10.0,
        description="Bounded wait duration in seconds when action is 'wait'.",
    )
    reason: str = Field(
        min_length=1,
        max_length=500,
        description="Brief explanation of why this action advances the current checkpoint.",
    )

    @model_validator(mode="after")
    def _validate_action_arguments(self) -> AgentAction:
        if self.action == "tap":
            if not self.element_id:
                raise ValueError("Action 'tap' requires 'element_id'.")
        elif self.action == "type_text":
            if not self.element_id:
                raise ValueError("Action 'type_text' requires 'element_id'.")
            if not self.text:
                raise ValueError("Action 'type_text' requires non-empty 'text'.")
        elif self.action == "scroll":
            if not self.direction:
                raise ValueError("Action 'scroll' requires 'direction'.")
        elif self.action == "press_key":
            if not self.key:
                raise ValueError("Action 'press_key' requires 'key'.")
        elif self.action == "wait":
            if self.wait_seconds is None:
                raise ValueError("Action 'wait' requires 'wait_seconds'.")
        return self


class Checkpoint(BaseModel):
    """One verifiable milestone in a testing plan."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=300)
    expected_texts: list[str] = Field(
        default_factory=list,
        description="Observable text hints expected on screen when this checkpoint succeeds.",
    )
    expected_package: str | None = Field(
        default=None,
        description="Optional expected Android foreground package name.",
    )
    completed: bool = False


class TestPlan(BaseModel):
    """Structured sequence of checkpoints derived from a natural-language goal."""

    __test__ = False  # Prevent pytest from treating this schema class as a test suite.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    goal: str = Field(min_length=1, max_length=1000)
    checkpoints: list[Checkpoint] = Field(min_length=1, max_length=15)

    @property
    def current_checkpoint(self) -> Checkpoint | None:
        """Return the first incomplete checkpoint, or None if all are completed."""
        for checkpoint in self.checkpoints:
            if not checkpoint.completed:
                return checkpoint
        return None


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating an AgentAction against the current ScreenState."""

    is_valid: bool
    error: str = ""
    resolved_element: UIElement | None = None


@dataclass(frozen=True)
class ActionResult:
    """Observable outcome of executing a single validated AgentAction."""

    action: AgentAction
    executed: bool
    success: bool
    before_hash: str
    after_hash: str
    error: str = ""

    @property
    def screen_changed(self) -> bool:
        return self.before_hash != self.after_hash
