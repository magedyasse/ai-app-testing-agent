"""Loop detection, stuck-state detection, and bounded recovery strategies."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from app.agent.schemas import AgentAction
from app.android.observer import ScreenState, UIElement

RecoveryKind = Literal["dismiss_dialog", "press_back", "relaunch_app"]

_SYSTEM_DIALOG_PACKAGE_MARKERS = (
    "permissioncontroller",
    "packageinstaller",
    "com.google.android.gms",
)
_LAUNCHER_PACKAGE_MARKERS = (
    "launcher",
    "trebuchet",
)
_PERMISSION_ALLOW_LABELS = (
    "while using the app",
    "allow",
    "only this time",
    "allow all",
    "continue",
    "ok",
    "got it",
    "dismiss",
    "not now",
)


@dataclass(frozen=True)
class RecoveryAction:
    """A single bounded recovery step proposed by RecoveryManager."""

    kind: RecoveryKind
    description: str
    element: UIElement | None = None


def action_signature(action: AgentAction) -> str:
    """Build a canonical signature for loop detection on `(screen_hash, action)`."""
    if action.action == "tap":
        return f"tap:{action.element_id}"
    if action.action == "type_text":
        return f"type_text:{action.element_id}:{action.text}"
    if action.action == "scroll":
        return f"scroll:{action.direction}"
    if action.action == "press_key":
        return f"press_key:{action.key}"
    if action.action == "wait":
        return f"wait:{action.wait_seconds}"
    return action.action


class LoopAndStuckDetector:
    """Detects repeated `(screen_hash, action)` loops and consecutive no-op steps."""

    def __init__(
        self,
        *,
        max_repeated_action: int = 2,
        max_stuck_steps: int = 3,
    ) -> None:
        if max_repeated_action < 2:
            raise ValueError("max_repeated_action must be at least 2.")
        if max_stuck_steps < 2:
            raise ValueError("max_stuck_steps must be at least 2.")
        self.max_repeated_action = max_repeated_action
        self.max_stuck_steps = max_stuck_steps
        self._state_action_counts: Counter[tuple[str, str]] = Counter()
        self._consecutive_no_change: int = 0

    @property
    def consecutive_no_change(self) -> int:
        return self._consecutive_no_change

    def record(
        self,
        *,
        before_hash: str,
        after_hash: str,
        action: AgentAction,
    ) -> tuple[bool, bool]:
        """Record a step and return `(is_loop, is_stuck)`."""
        key = (before_hash, action_signature(action))
        self._state_action_counts[key] += 1
        is_loop = self._state_action_counts[key] >= self.max_repeated_action

        if before_hash == after_hash:
            self._consecutive_no_change += 1
        else:
            self._consecutive_no_change = 0

        is_stuck = self._consecutive_no_change >= self.max_stuck_steps
        return is_loop, is_stuck

    def reset_stuck_counter(self) -> None:
        """Reset consecutive no-change count after a successful recovery step."""
        self._consecutive_no_change = 0


class RecoveryManager:
    """Proposes bounded recovery actions for dialogs, accidental exits, and loops."""

    def __init__(self, *, max_recoveries: int = 2) -> None:
        self.max_recoveries = max(0, max_recoveries)

    def detect_unexpected_dialog(self, screen: ScreenState) -> UIElement | None:
        """Return a safe button to dismiss an unexpected Android system/permission dialog."""
        pkg = screen.package_name.lower()
        is_system_dialog_pkg = pkg == "android" or any(
            marker in pkg for marker in _SYSTEM_DIALOG_PACKAGE_MARKERS
        )
        if not is_system_dialog_pkg:
            return None

        clickable_enabled = [el for el in screen.elements if el.clickable and el.enabled]
        for preferred in _PERMISSION_ALLOW_LABELS:
            for el in clickable_enabled:
                label = (el.text or el.content_desc).strip().lower()
                if label == preferred or preferred in label:
                    return el
        return None

    @staticmethod
    def is_on_home_launcher(screen: ScreenState, expected_package: str) -> bool:
        """Return True if the device unexpectedly navigated to the Android Home launcher."""
        pkg = screen.package_name.lower()
        if not pkg or pkg == expected_package.lower():
            return False
        return any(marker in pkg for marker in _LAUNCHER_PACKAGE_MARKERS)

    def propose_recovery(
        self,
        *,
        screen: ScreenState,
        expected_package: str,
        is_loop: bool,
        is_stuck: bool,
        recoveries_used: int,
    ) -> RecoveryAction | None:
        """Return the next bounded RecoveryAction, or None if no recovery applies/remains."""
        if recoveries_used >= self.max_recoveries:
            return None

        dialog_button = self.detect_unexpected_dialog(screen)
        if dialog_button is not None:
            return RecoveryAction(
                kind="dismiss_dialog",
                description=(
                    f"Dismissed unexpected system dialog ({screen.package_name}) "
                    f"by tapping {dialog_button.display_label!r}."
                ),
                element=dialog_button,
            )

        if self.is_on_home_launcher(screen, expected_package):
            return RecoveryAction(
                kind="relaunch_app",
                description=(
                    f"Device exited to launcher ({screen.package_name}); "
                    f"relaunching '{expected_package}'."
                ),
            )

        if is_loop or is_stuck:
            reason = "repeated action loop" if is_loop else "stuck screen state"
            return RecoveryAction(
                kind="press_back",
                description=f"Attempting recovery from {reason} via KEYCODE_BACK.",
            )

        return None
