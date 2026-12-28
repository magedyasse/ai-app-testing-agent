"""Screen observation, UIAutomator XML parsing, and UI element identification."""

from __future__ import annotations

import hashlib
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.android.controller import (
    ADBError,
    ADBNotFoundError,
    AndroidController,
    DeviceNotFoundError,
)

_BOUNDS_RE = re.compile(r"^\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]$")
_SYSTEM_UI_PACKAGE = "com.android.systemui"
_ANDROID_SYSTEM_PACKAGE = "android"
_OVERLAY_PACKAGE_MARKERS = ("inputmethod", "keyboard", "gboard")
_CRASH_RESOURCE_IDS = frozenset({"aerr_close", "aerr_restart", "aerr_report"})
_ANR_RESOURCE_IDS = frozenset({"aerr_wait"})
_CRASH_PHRASES = ("keeps stopping", "has stopped")
_ANR_PHRASES = ("isn't responding", "is not responding")


class UIParseError(Exception):
    """Raised when UIAutomator XML is malformed or missing expected structure."""


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned bounding box in screen pixel coordinates."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    @property
    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0

    @property
    def center_x(self) -> int:
        return (self.left + self.right) // 2

    @property
    def center_y(self) -> int:
        return (self.top + self.bottom) // 2

    @property
    def center(self) -> tuple[int, int]:
        return (self.center_x, self.center_y)


@dataclass(frozen=True)
class UIElement:
    """A single meaningful UI element extracted from a UIAutomator XML dump."""

    element_id: str
    text: str
    content_desc: str
    hint: str
    resource_id: str
    class_name: str
    package: str
    bounds: Bounds
    clickable: bool
    enabled: bool
    focusable: bool
    focused: bool
    scrollable: bool
    checkable: bool
    checked: bool
    long_clickable: bool
    password: bool

    @property
    def center(self) -> tuple[int, int]:
        return self.bounds.center

    @property
    def is_editable(self) -> bool:
        return "EditText" in self.class_name

    @property
    def is_interactive(self) -> bool:
        return (
            self.clickable
            or self.long_clickable
            or self.scrollable
            or self.checkable
            or self.is_editable
        )

    @property
    def display_label(self) -> str:
        """Return the best human-readable label for this element."""
        if self.password and self.text:
            return "[REDACTED]"
        return self.text or self.content_desc or self.hint or self.short_resource_id

    @property
    def short_resource_id(self) -> str:
        """Return the local part of resource-id after '/' if present."""
        if "/" in self.resource_id:
            return self.resource_id.rsplit("/", maxsplit=1)[-1]
        return self.resource_id


@dataclass(frozen=True)
class ScreenState:
    """Structured snapshot of the current Android screen."""

    package_name: str
    rotation: int
    elements: tuple[UIElement, ...]
    screen_hash: str
    raw_xml: str
    screenshot_path: Path | None = None

    @property
    def interactive_elements(self) -> list[UIElement]:
        """Return enabled elements that a user or agent can interact with."""
        return [el for el in self.elements if el.is_interactive and el.enabled]

    @property
    def visible_texts(self) -> list[str]:
        """Return ordered unique visible text/content-desc labels (passwords redacted)."""
        return self._collect_texts(exclude_editable=False)

    @property
    def non_input_texts(self) -> list[str]:
        """Return visible texts excluding EditText inputs (prevents typed-query self-echo)."""
        return self._collect_texts(exclude_editable=True)

    def _collect_texts(self, *, exclude_editable: bool) -> list[str]:
        seen: set[str] = set()
        texts: list[str] = []
        for el in self.elements:
            if exclude_editable and el.is_editable:
                continue
            for candidate in (
                "[REDACTED]" if (el.password and el.text) else el.text,
                el.content_desc,
            ):
                cleaned = candidate.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    texts.append(cleaned)
        return texts

    def get_by_id(self, element_id: str) -> UIElement | None:
        """Look up a single element by its assigned short ID (e.g., 'e3')."""
        for el in self.elements:
            if el.element_id == element_id:
                return el
        return None

    def find_elements(
        self,
        *,
        text: str | None = None,
        content_desc: str | None = None,
        resource_id: str | None = None,
        class_name: str | None = None,
        clickable_only: bool = False,
        enabled_only: bool = True,
        exact: bool = False,
    ) -> list[UIElement]:
        """Find all elements matching the provided filter criteria."""
        matches: list[UIElement] = []
        for el in self.elements:
            if enabled_only and not el.enabled:
                continue
            if clickable_only and not el.clickable:
                continue
            if text is not None and not _matches(el.text, text, exact=exact):
                continue
            if content_desc is not None and not _matches(el.content_desc, content_desc, exact=exact):
                continue
            if resource_id is not None and not _matches(el.resource_id, resource_id, exact=exact):
                continue
            if class_name is not None and not _matches(el.class_name, class_name, exact=exact):
                continue
            matches.append(el)
        return matches

    def find_element(
        self,
        *,
        text: str | None = None,
        content_desc: str | None = None,
        resource_id: str | None = None,
        class_name: str | None = None,
        clickable_only: bool = False,
        enabled_only: bool = True,
        exact: bool = False,
    ) -> UIElement | None:
        """Return the first element matching the criteria, or None if not found."""
        matches = self.find_elements(
            text=text,
            content_desc=content_desc,
            resource_id=resource_id,
            class_name=class_name,
            clickable_only=clickable_only,
            enabled_only=enabled_only,
            exact=exact,
        )
        return matches[0] if matches else None

    def to_compact_summary(self, max_elements: int = 60) -> str:
        """Format a compact, readable summary of screen elements for logs or prompts."""
        lines = [
            f"Package: {self.package_name or 'unknown'} | "
            f"Elements: {len(self.elements)} | Hash: {self.screen_hash[:12]}"
        ]
        for el in self.elements[:max_elements]:
            flags: list[str] = []
            if el.clickable:
                flags.append("clickable")
            if el.is_editable:
                flags.append("editable")
            if el.scrollable:
                flags.append("scrollable")
            if el.checkable:
                flags.append("checked" if el.checked else "unchecked")
            if not el.enabled:
                flags.append("disabled")

            short_class = el.class_name.rsplit(".", maxsplit=1)[-1] or "View"
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            label = el.display_label or "(no label)"
            lines.append(
                f"{el.element_id}: {short_class} | {label!r}{flag_str} | "
                f"center=({el.bounds.center_x},{el.bounds.center_y})"
            )

        if len(self.elements) > max_elements:
            lines.append(f"... ({len(self.elements) - max_elements} more elements omitted)")
        return "\n".join(lines)


def _parse_bool(value: str | None) -> bool:
    return (value or "").strip().lower() == "true"


def _matches(actual: str, query: str, *, exact: bool) -> bool:
    if exact:
        return actual.strip().lower() == query.strip().lower()
    return query.strip().lower() in actual.strip().lower()


def parse_bounds(bounds_str: str) -> Bounds:
    """Parse an Android UIAutomator bounds string like '[0,74][1080,200]'."""
    match = _BOUNDS_RE.match(bounds_str.strip())
    if not match:
        raise UIParseError(f"Invalid bounds string: '{bounds_str}'")
    left, top, right, bottom = (int(group) for group in match.groups())
    return Bounds(left=left, top=top, right=right, bottom=bottom)


def _is_meaningful_node(
    *,
    text: str,
    content_desc: str,
    hint: str,
    clickable: bool,
    long_clickable: bool,
    scrollable: bool,
    checkable: bool,
    class_name: str,
) -> bool:
    """Filter out empty non-interactive layout wrapper nodes."""
    has_label = bool(text or content_desc or hint)
    is_interactive = (
        clickable
        or long_clickable
        or scrollable
        or checkable
        or ("EditText" in class_name)
    )
    return has_label or is_interactive


def _compute_screen_hash(package_name: str, elements: list[UIElement]) -> str:
    """Compute a deterministic hash representing the meaningful state of the screen."""
    hasher = hashlib.sha256()
    hasher.update(package_name.encode("utf-8"))
    for el in elements:
        signature = (
            f"|{el.package}|{el.class_name}|{el.resource_id}|"
            f"{el.text}|{el.content_desc}|{el.bounds.left},{el.bounds.top},"
            f"{el.bounds.right},{el.bounds.bottom}|"
            f"{int(el.enabled)}{int(el.checked)}{int(el.focused)}"
        )
        hasher.update(signature.encode("utf-8"))
    return hasher.hexdigest()


def _is_overlay_package(package_name: str) -> bool:
    lowered = package_name.lower()
    return lowered == _SYSTEM_UI_PACKAGE or any(
        marker in lowered for marker in _OVERLAY_PACKAGE_MARKERS
    )


def _detect_primary_package(all_packages: list[str]) -> str:
    """Identify the active app package, preferring non-SystemUI and non-IME windows."""
    non_empty = [pkg for pkg in all_packages if pkg]
    if not non_empty:
        return ""
    app_packages = [pkg for pkg in non_empty if not _is_overlay_package(pkg)]
    candidates = app_packages or non_empty
    return Counter(candidates).most_common(1)[0][0]


def parse_screen(
    xml_content: str,
    *,
    screenshot_path: str | Path | None = None,
) -> ScreenState:
    """Parse raw UIAutomator XML into a structured ScreenState."""
    cleaned_xml = xml_content.strip()
    if not cleaned_xml:
        raise UIParseError("Cannot parse empty UI XML content.")

    try:
        root = ET.fromstring(cleaned_xml)
    except ET.ParseError as exc:
        raise UIParseError(f"Malformed UIAutomator XML: {exc}") from exc

    if root.tag != "hierarchy":
        raise UIParseError(f"Expected root tag <hierarchy>, got <{root.tag}>.")

    try:
        rotation = int(root.attrib.get("rotation", "0"))
    except ValueError:
        rotation = 0

    elements: list[UIElement] = []
    all_packages: list[str] = []

    for node in root.iter("node"):
        package = node.attrib.get("package", "").strip()
        if package:
            all_packages.append(package)

        bounds_raw = node.attrib.get("bounds", "").strip()
        if not bounds_raw:
            continue
        try:
            bounds = parse_bounds(bounds_raw)
        except UIParseError:
            continue
        if not bounds.is_valid:
            continue

        text = node.attrib.get("text", "").strip()
        content_desc = node.attrib.get("content-desc", "").strip()
        hint = node.attrib.get("hint", "").strip()
        resource_id = node.attrib.get("resource-id", "").strip()
        class_name = node.attrib.get("class", "").strip()
        clickable = _parse_bool(node.attrib.get("clickable"))
        enabled = _parse_bool(node.attrib.get("enabled", "true"))
        focusable = _parse_bool(node.attrib.get("focusable"))
        focused = _parse_bool(node.attrib.get("focused"))
        scrollable = _parse_bool(node.attrib.get("scrollable"))
        checkable = _parse_bool(node.attrib.get("checkable"))
        checked = _parse_bool(node.attrib.get("checked"))
        long_clickable = _parse_bool(node.attrib.get("long-clickable"))
        password = _parse_bool(node.attrib.get("password"))

        if not _is_meaningful_node(
            text=text,
            content_desc=content_desc,
            hint=hint,
            clickable=clickable,
            long_clickable=long_clickable,
            scrollable=scrollable,
            checkable=checkable,
            class_name=class_name,
        ):
            continue

        element_id = f"e{len(elements) + 1}"
        elements.append(
            UIElement(
                element_id=element_id,
                text=text,
                content_desc=content_desc,
                hint=hint,
                resource_id=resource_id,
                class_name=class_name,
                package=package,
                bounds=bounds,
                clickable=clickable,
                enabled=enabled,
                focusable=focusable,
                focused=focused,
                scrollable=scrollable,
                checkable=checkable,
                checked=checked,
                long_clickable=long_clickable,
                password=password,
            )
        )

    package_name = _detect_primary_package(all_packages)
    screen_hash = _compute_screen_hash(package_name, elements)
    saved_screenshot = Path(screenshot_path).resolve() if screenshot_path is not None else None

    return ScreenState(
        package_name=package_name,
        rotation=rotation,
        elements=tuple(elements),
        screen_hash=screen_hash,
        raw_xml=cleaned_xml,
        screenshot_path=saved_screenshot,
    )


class ScreenObserver:
    """Observes the live Android device via AndroidController and produces ScreenState."""

    def __init__(self, controller: AndroidController) -> None:
        self.controller = controller

    def observe(
        self,
        *,
        screenshot_path: str | Path | None = None,
        xml_output_path: str | Path | None = None,
        compressed: bool = False,
    ) -> ScreenState:
        """Capture the current UI hierarchy (and optional screenshot) into a ScreenState."""
        xml_content = self.controller.dump_ui_xml(
            output_path=xml_output_path,
            compressed=compressed,
        )
        saved_screenshot: Path | None = None
        if screenshot_path is not None:
            saved_screenshot = self.controller.capture_screenshot(screenshot_path)

        return parse_screen(xml_content, screenshot_path=saved_screenshot)

    def wait_for_stable_screen(
        self,
        *,
        timeout: float = 10.0,
        poll_interval: float = 0.4,
        stable_checks: int = 2,
        screenshot_path: str | Path | None = None,
        xml_output_path: str | Path | None = None,
        compressed: bool = False,
    ) -> StabilityResult:
        """Poll UI state until `screen_hash` stays identical for `stable_checks` reads."""
        if timeout <= 0:
            raise ValueError(f"timeout must be positive, got: {timeout}")
        if poll_interval < 0:
            raise ValueError(f"poll_interval must be non-negative, got: {poll_interval}")
        if stable_checks < 2:
            raise ValueError(f"stable_checks must be at least 2, got: {stable_checks}")

        start_time = time.monotonic()
        deadline = start_time + timeout
        last_state: ScreenState | None = None
        last_error: ADBError | None = None
        consecutive_matches = 0
        polls = 0

        while True:
            polls += 1
            try:
                current_state = self.observe(compressed=compressed)
                last_error = None
            except (ADBNotFoundError, DeviceNotFoundError):
                raise
            except ADBError as exc:
                # Transient dump errors (e.g., "could not get idle state") can happen mid-animation.
                last_error = exc
                consecutive_matches = 0
            else:
                if last_state is not None and current_state.screen_hash == last_state.screen_hash:
                    consecutive_matches += 1
                else:
                    consecutive_matches = 1
                last_state = current_state

                if consecutive_matches >= stable_checks:
                    final_state = self._attach_artifacts(
                        last_state,
                        screenshot_path=screenshot_path,
                        xml_output_path=xml_output_path,
                    )
                    return StabilityResult(
                        state=final_state,
                        is_stable=True,
                        polls=polls,
                        elapsed_seconds=time.monotonic() - start_time,
                    )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_interval, remaining))

        if last_state is None:
            if last_error is not None:
                raise last_error
            raise ADBError("wait_for_stable_screen finished without capturing any screen state.")

        final_state = self._attach_artifacts(
            last_state,
            screenshot_path=screenshot_path,
            xml_output_path=xml_output_path,
        )
        return StabilityResult(
            state=final_state,
            is_stable=False,
            polls=polls,
            elapsed_seconds=time.monotonic() - start_time,
        )

    def _attach_artifacts(
        self,
        state: ScreenState,
        *,
        screenshot_path: str | Path | None,
        xml_output_path: str | Path | None,
    ) -> ScreenState:
        """Save optional XML/screenshot snapshots once stabilization finishes."""
        if xml_output_path is not None:
            xml_dest = Path(xml_output_path).expanduser().resolve()
            xml_dest.parent.mkdir(parents=True, exist_ok=True)
            xml_dest.write_text(state.raw_xml, encoding="utf-8")

        if screenshot_path is None:
            return state

        saved_shot = self.controller.capture_screenshot(screenshot_path)
        return ScreenState(
            package_name=state.package_name,
            rotation=state.rotation,
            elements=state.elements,
            screen_hash=state.screen_hash,
            raw_xml=state.raw_xml,
            screenshot_path=saved_shot,
        )

    def check_app_crash(
        self,
        expected_package: str,
        *,
        state: ScreenState | None = None,
    ) -> CrashCheckResult:
        """Check for Android crash/ANR dialogs or a terminated app process."""
        current_state = state if state is not None else self.observe()
        dialog_result = detect_crash_dialog(current_state)
        if dialog_result.crashed:
            return dialog_result

        if not self.controller.is_app_running(expected_package):
            return CrashCheckResult(
                crashed=True,
                crash_type="process_not_running",
                reason=(
                    f"Target app process '{expected_package}' is not running "
                    f"(foreground package: '{current_state.package_name or 'unknown'}')."
                ),
            )

        return CrashCheckResult(crashed=False, reason="", crash_type=None)


@dataclass(frozen=True)
class CrashCheckResult:
    """Outcome of a basic app crash / ANR check."""

    crashed: bool
    reason: str
    crash_type: str | None = None


@dataclass(frozen=True)
class StabilityResult:
    """Outcome of waiting for the Android UI hierarchy to stabilize."""

    state: ScreenState
    is_stable: bool
    polls: int
    elapsed_seconds: float


def detect_crash_dialog(state: ScreenState) -> CrashCheckResult:
    """Inspect a ScreenState for Android system crash or ANR dialogs."""
    system_elements = [el for el in state.elements if el.package == _ANDROID_SYSTEM_PACKAGE]
    if not system_elements:
        return CrashCheckResult(crashed=False, reason="", crash_type=None)

    for el in system_elements:
        short_id = el.short_resource_id
        lowered_text = f"{el.text} {el.content_desc}".strip().lower()

        if short_id in _ANR_RESOURCE_IDS or any(p in lowered_text for p in _ANR_PHRASES):
            label = el.display_label or short_id
            return CrashCheckResult(
                crashed=True,
                crash_type="anr_dialog",
                reason=f"Android ANR dialog detected: '{label}'.",
            )

        if short_id in _CRASH_RESOURCE_IDS or any(p in lowered_text for p in _CRASH_PHRASES):
            label = el.display_label or short_id
            return CrashCheckResult(
                crashed=True,
                crash_type="crash_dialog",
                reason=f"Android crash dialog detected: '{label}'.",
            )

    return CrashCheckResult(crashed=False, reason="", crash_type=None)
