"""Pre-execution safety and target validator for AI-proposed actions."""

from __future__ import annotations

from app.agent.schemas import AgentAction, ValidationResult
from app.android.controller import AndroidController
from app.android.observer import ScreenState


class ActionValidator:
    """Validates an AgentAction against the live ScreenState before execution."""

    def validate(self, action: AgentAction, screen: ScreenState) -> ValidationResult:
        """Return ValidationResult indicating whether `action` can safely run on `screen`."""
        if action.action == "tap":
            return self._validate_tap(action, screen)
        if action.action == "type_text":
            return self._validate_type_text(action, screen)
        if action.action in ("scroll", "press_key", "wait", "done", "fail"):
            return ValidationResult(is_valid=True)

        return ValidationResult(
            is_valid=False,
            error=f"Unsupported action type: '{action.action}'.",
        )

    def _validate_tap(self, action: AgentAction, screen: ScreenState) -> ValidationResult:
        assert action.element_id is not None
        element = screen.get_by_id(action.element_id)
        if element is None:
            return ValidationResult(
                is_valid=False,
                error=(
                    f"Element '{action.element_id}' does not exist in the current ScreenState "
                    f"(stale or hallucinated target)."
                ),
            )
        if not element.enabled:
            return ValidationResult(
                is_valid=False,
                error=f"Element '{action.element_id}' ({element.display_label!r}) is disabled.",
            )
        if not element.bounds.is_valid:
            return ValidationResult(
                is_valid=False,
                error=f"Element '{action.element_id}' has invalid zero-area bounds.",
            )
        return ValidationResult(is_valid=True, resolved_element=element)

    def _validate_type_text(self, action: AgentAction, screen: ScreenState) -> ValidationResult:
        assert action.element_id is not None
        assert action.text is not None

        element = screen.get_by_id(action.element_id)
        if element is None:
            return ValidationResult(
                is_valid=False,
                error=(
                    f"Input target '{action.element_id}' does not exist in the current ScreenState."
                ),
            )
        if not element.enabled:
            return ValidationResult(
                is_valid=False,
                error=f"Input target '{action.element_id}' is disabled.",
            )
        if not (element.is_editable or element.clickable or element.focusable):
            return ValidationResult(
                is_valid=False,
                error=(
                    f"Element '{action.element_id}' ({element.class_name}) is neither editable "
                    "nor focusable/clickable for text input."
                ),
            )

        try:
            AndroidController._escape_adb_input_text(action.text)
        except ValueError as exc:
            return ValidationResult(is_valid=False, error=str(exc))

        return ValidationResult(is_valid=True, resolved_element=element)
