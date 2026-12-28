"""Low-level Android automation controller built on top of ADB."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+$")
_ACTIVITY_NAME_RE = re.compile(r"^\.?[A-Za-z][A-Za-z0-9_.$]*$")
_WM_SIZE_RE = re.compile(r"(Physical|Override)\s+size:\s*(\d+)x(\d+)")
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_DEFAULT_REMOTE_UI_XML = "/sdcard/ai_agent_ui_dump.xml"
_SHELL_ESCAPE_CHARS = frozenset(r"""&|;<>()$`\"'*?#~![]{}=%""")
_ALLOWED_KEYEVENTS: dict[str, str] = {
    "back": "KEYCODE_BACK",
    "home": "KEYCODE_HOME",
    "enter": "KEYCODE_ENTER",
    "delete": "KEYCODE_DEL",
    "tab": "KEYCODE_TAB",
    "escape": "KEYCODE_ESCAPE",
    "app_switch": "KEYCODE_APP_SWITCH",
}
_ALLOWED_SCROLL_DIRECTIONS = frozenset({"down", "up", "left", "right"})


class ADBError(Exception):
    """Base exception for ADB command failures."""

    def __init__(
        self,
        message: str,
        *,
        command: Sequence[str] | None = None,
        returncode: int | None = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.command = list(command) if command is not None else []
        self.returncode = returncode
        self.stderr = stderr


class ADBNotFoundError(ADBError):
    """Raised when the adb executable cannot be found."""


class ADBTimeoutError(ADBError):
    """Raised when an adb command does not finish before its timeout."""


class DeviceNotFoundError(ADBError):
    """Raised when no usable Android device matches the requested target."""


@dataclass(frozen=True)
class AndroidDevice:
    """Represents a single device line reported by `adb devices`."""

    serial: str
    status: str

    @property
    def is_ready(self) -> bool:
        """Return True only when ADB reports the device as online and ready."""
        return self.status == "device"


class AndroidController:
    """Executes safe, bounded ADB commands against a target Android device."""

    def __init__(
        self,
        device_id: str | None = None,
        adb_path: str | None = None,
        default_timeout: float = 30.0,
    ) -> None:
        self.device_id = device_id or os.getenv("ANDROID_DEVICE_ID")
        self.adb_path: str = adb_path or os.getenv("ADB_PATH") or "adb"
        self.default_timeout = default_timeout

    def _build_adb_command(self, args: Sequence[str], *, use_device: bool = True) -> list[str]:
        """Build the argument list for an ADB invocation."""
        cmd: list[str] = [self.adb_path]
        if use_device:
            target_serial = self.device_id or self.resolve_device()
            cmd.extend(["-s", target_serial])
        cmd.extend(args)
        return cmd

    def _run_adb(
        self,
        args: Sequence[str],
        *,
        use_device: bool = True,
        timeout: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """Run an ADB command safely without invoking a system shell."""
        cmd = self._build_adb_command(args, use_device=use_device)
        effective_timeout = self.default_timeout if timeout is None else timeout

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=effective_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ADBNotFoundError(
                f"ADB executable not found at '{self.adb_path}'. "
                "Ensure Android platform-tools is on PATH or set ADB_PATH.",
                command=cmd,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ADBTimeoutError(
                f"ADB command timed out after {effective_timeout}s: {' '.join(cmd)}",
                command=cmd,
            ) from exc

        if check and result.returncode != 0:
            details = result.stderr.strip() or result.stdout.strip() or "No error output"
            raise ADBError(
                f"ADB command failed (exit code {result.returncode}): {details}",
                command=cmd,
                returncode=result.returncode,
                stderr=result.stderr.strip(),
            )

        return result

    def _run_adb_bytes(
        self,
        args: Sequence[str],
        *,
        use_device: bool = True,
        timeout: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run an ADB command returning raw binary stdout (e.g., PNG screenshots)."""
        cmd = self._build_adb_command(args, use_device=use_device)
        effective_timeout = self.default_timeout if timeout is None else timeout

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=False,
                timeout=effective_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise ADBNotFoundError(
                f"ADB executable not found at '{self.adb_path}'. "
                "Ensure Android platform-tools is on PATH or set ADB_PATH.",
                command=cmd,
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise ADBTimeoutError(
                f"ADB command timed out after {effective_timeout}s: {' '.join(cmd)}",
                command=cmd,
            ) from exc

        if check and result.returncode != 0:
            stderr_text = result.stderr.decode("utf-8", errors="replace").strip()
            stdout_text = result.stdout.decode("utf-8", errors="replace").strip()
            details = stderr_text or stdout_text or "No error output"
            raise ADBError(
                f"ADB command failed (exit code {result.returncode}): {details}",
                command=cmd,
                returncode=result.returncode,
                stderr=stderr_text,
            )

        return result

    def list_devices(self) -> list[AndroidDevice]:
        """Return all devices currently visible to `adb devices`."""
        result = self._run_adb(["devices"], use_device=False)
        devices: list[AndroidDevice] = []

        for raw_line in result.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("List of devices attached"):
                continue
            if line.startswith("*"):
                # Ignore ADB server startup notices (e.g., "* daemon started successfully").
                continue

            parts = line.split()
            if len(parts) >= 2:
                devices.append(AndroidDevice(serial=parts[0], status=parts[1]))

        return devices

    def resolve_device(self) -> str:
        """Resolve and validate the target device serial to use for ADB commands."""
        devices = self.list_devices()

        if self.device_id:
            for device in devices:
                if device.serial == self.device_id:
                    if not device.is_ready:
                        raise DeviceNotFoundError(
                            f"Target device '{self.device_id}' is present but not ready "
                            f"(status: '{device.status}')."
                        )
                    return device.serial
            raise DeviceNotFoundError(
                f"Target device '{self.device_id}' was not found in `adb devices`."
            )

        ready_devices = [device for device in devices if device.is_ready]
        if not ready_devices:
            raise DeviceNotFoundError(
                "No ready Android devices found. Start an emulator or connect a device."
            )
        if len(ready_devices) > 1:
            serials = ", ".join(device.serial for device in ready_devices)
            raise DeviceNotFoundError(
                f"Multiple ready Android devices found ({serials}). "
                "Pass `device_id` or set ANDROID_DEVICE_ID to choose one."
            )

        return ready_devices[0].serial

    def is_device_connected(self) -> bool:
        """Return True if a usable target device is currently connected."""
        try:
            self.resolve_device()
            return True
        except DeviceNotFoundError:
            return False

    def get_device_info(self) -> dict[str, str]:
        """Read basic Android properties from the target device to verify shell communication."""
        serial = self.device_id or self.resolve_device()
        props = {
            "android_version": "ro.build.version.release",
            "api_level": "ro.build.version.sdk",
            "model": "ro.product.model",
        }
        info: dict[str, str] = {"serial": serial}
        for key, prop_name in props.items():
            result = self._run_adb(["shell", "getprop", prop_name], use_device=True)
            info[key] = result.stdout.strip()
        return info

    @staticmethod
    def _validate_package_name(package_name: str) -> str:
        """Validate an Android package name to prevent invalid or unsafe shell arguments."""
        cleaned = package_name.strip()
        if not _PACKAGE_NAME_RE.match(cleaned):
            raise ValueError(
                f"Invalid Android package name: '{package_name}'. "
                "Expected format like 'com.example.app'."
            )
        return cleaned

    @staticmethod
    def _validate_activity_name(activity: str) -> str:
        """Validate an Android activity name (relative like '.MainActivity' or full class)."""
        cleaned = activity.strip()
        if not _ACTIVITY_NAME_RE.match(cleaned):
            raise ValueError(
                f"Invalid Android activity name: '{activity}'. "
                "Expected format like '.MainActivity' or 'com.example.app.MainActivity'."
            )
        return cleaned

    def is_app_installed(self, package_name: str) -> bool:
        """Return True if the exact Android package is installed on the target device."""
        pkg = self._validate_package_name(package_name)
        result = self._run_adb(["shell", "pm", "list", "packages", pkg], use_device=True)
        expected_line = f"package:{pkg}"
        return any(line.strip() == expected_line for line in result.stdout.splitlines())

    def install_apk(
        self,
        apk_path: str | Path,
        *,
        replace: bool = True,
        grant_permissions: bool = True,
        timeout: float = 120.0,
    ) -> None:
        """Install a local APK file onto the target Android device."""
        path = Path(apk_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"APK file not found: '{path}'")
        if not path.is_file() or path.suffix.lower() != ".apk":
            raise ValueError(f"Expected a valid .apk file path, got: '{path}'")

        args: list[str] = ["install"]
        if replace:
            args.append("-r")
        if grant_permissions:
            args.append("-g")
        args.append(str(path))

        result = self._run_adb(args, use_device=True, timeout=timeout)
        combined = f"{result.stdout}\n{result.stderr}".strip()
        if "Success" not in result.stdout:
            raise ADBError(
                f"APK installation did not report Success for '{path.name}': {combined}",
                command=[self.adb_path, *args],
                returncode=result.returncode,
                stderr=result.stderr.strip(),
            )

    def resolve_launcher_activity(self, package_name: str) -> str:
        """Resolve the default launcher component ('pkg/activity') for an installed package."""
        pkg = self._validate_package_name(package_name)
        result = self._run_adb(
            ["shell", "cmd", "package", "resolve-activity", "--brief", pkg],
            use_device=True,
        )
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not lines or "/" not in lines[-1]:
            details = result.stdout.strip() or "No launcher activity returned"
            raise ADBError(
                f"Could not resolve launcher activity for '{pkg}': {details}",
                returncode=result.returncode,
                stderr=result.stderr.strip(),
            )
        return lines[-1]

    def launch_app(self, package_name: str, activity: str | None = None) -> str:
        """Launch an installed Android app and return the launched component name."""
        pkg = self._validate_package_name(package_name)
        if activity is not None:
            valid_activity = self._validate_activity_name(activity)
            component = f"{pkg}/{valid_activity}"
        else:
            component = self.resolve_launcher_activity(pkg)

        result = self._run_adb(
            ["shell", "am", "start", "-W", "-n", component],
            use_device=True,
        )
        combined = f"{result.stdout}\n{result.stderr}"
        if "Error:" in combined or "Error type" in combined or "Exception" in combined:
            raise ADBError(
                f"Failed to launch '{component}': {combined.strip()}",
                returncode=result.returncode,
                stderr=result.stderr.strip(),
            )
        return component

    def stop_app(self, package_name: str) -> None:
        """Force-stop a running Android application."""
        pkg = self._validate_package_name(package_name)
        self._run_adb(["shell", "am", "force-stop", pkg], use_device=True)

    def is_app_running(self, package_name: str) -> bool:
        """Return True if at least one live OS process exists for the given package."""
        pkg = self._validate_package_name(package_name)
        result = self._run_adb(["shell", "pidof", pkg], use_device=True, check=False)
        if result.returncode != 0:
            return False
        tokens = result.stdout.strip().split()
        return bool(tokens) and all(token.isdigit() for token in tokens)

    def reset_app(self, package_name: str) -> None:
        """Clear all user data and cache for an installed Android application."""
        pkg = self._validate_package_name(package_name)
        result = self._run_adb(["shell", "pm", "clear", pkg], use_device=True)
        if "Success" not in result.stdout:
            details = result.stdout.strip() or result.stderr.strip() or "Unknown failure"
            raise ADBError(
                f"Failed to reset app '{pkg}': {details}",
                returncode=result.returncode,
                stderr=result.stderr.strip(),
            )

    def capture_screenshot_bytes(self, *, timeout: float = 20.0) -> bytes:
        """Capture the current device screen as validated raw PNG bytes."""
        result = self._run_adb_bytes(
            ["exec-out", "screencap", "-p"],
            use_device=True,
            timeout=timeout,
        )
        png_bytes = result.stdout
        if not png_bytes.startswith(_PNG_SIGNATURE):
            preview = png_bytes[:80].decode("utf-8", errors="replace").strip()
            raise ADBError(
                f"Invalid PNG data returned by screencap ({len(png_bytes)} bytes): {preview}",
                returncode=result.returncode,
            )
        return png_bytes

    def capture_screenshot(self, output_path: str | Path, *, timeout: float = 20.0) -> Path:
        """Capture the current device screen and write it to a local PNG file."""
        png_bytes = self.capture_screenshot_bytes(timeout=timeout)
        destination = Path(output_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png_bytes)
        return destination

    def dump_ui_xml(
        self,
        output_path: str | Path | None = None,
        *,
        compressed: bool = False,
        timeout: float = 20.0,
    ) -> str:
        """Extract the current UIAutomator XML hierarchy from the device."""
        dump_args = ["shell", "uiautomator", "dump"]
        if compressed:
            dump_args.append("--compressed")
        dump_args.append(_DEFAULT_REMOTE_UI_XML)

        try:
            dump_result = self._run_adb(dump_args, use_device=True, timeout=timeout)
            combined = f"{dump_result.stdout}\n{dump_result.stderr}"
            if "ERROR:" in combined:
                raise ADBError(
                    f"UIAutomator dump failed: {combined.strip()}",
                    returncode=dump_result.returncode,
                    stderr=dump_result.stderr.strip(),
                )

            cat_result = self._run_adb(
                ["exec-out", "cat", _DEFAULT_REMOTE_UI_XML],
                use_device=True,
                timeout=timeout,
            )
            xml_content = cat_result.stdout.strip()
            if "<hierarchy" not in xml_content:
                preview = xml_content[:120] or "Empty output"
                raise ADBError(
                    f"Extracted UI dump does not contain a valid <hierarchy> root: {preview}",
                    returncode=cat_result.returncode,
                )
        finally:
            try:
                self._run_adb(
                    ["shell", "rm", "-f", _DEFAULT_REMOTE_UI_XML],
                    use_device=True,
                    timeout=10.0,
                    check=False,
                )
            except ADBError:
                pass

        if output_path is not None:
            destination = Path(output_path).expanduser().resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(xml_content, encoding="utf-8")

        return xml_content

    @staticmethod
    def _validate_coordinate(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Coordinate '{name}' must be a non-negative integer, got: {value!r}")
        return value

    @staticmethod
    def _escape_adb_input_text(text: str) -> str:
        """Validate and escape printable ASCII text for `adb shell input text`."""
        if not text:
            raise ValueError("Text to type cannot be empty.")

        escaped_chars: list[str] = []
        for ch in text:
            code = ord(ch)
            if ch in ("\n", "\r"):
                raise ValueError(
                    "Newline characters are not supported in type_text(); "
                    "call press_key('enter') separately."
                )
            if code < 0x20 or code > 0x7E:
                raise ValueError(
                    f"Unsupported non-ASCII or control character {ch!r} in type_text(). "
                    "Standard `adb shell input text` only supports printable ASCII."
                )
            if ch == " ":
                escaped_chars.append("%s")
            elif ch in _SHELL_ESCAPE_CHARS:
                escaped_chars.append(f"\\{ch}")
            else:
                escaped_chars.append(ch)
        return "".join(escaped_chars)

    def get_screen_size(self) -> tuple[int, int]:
        """Return the active display `(width, height)` in pixels via `wm size`."""
        result = self._run_adb(["shell", "wm", "size"], use_device=True)
        sizes: dict[str, tuple[int, int]] = {}
        for match in _WM_SIZE_RE.finditer(result.stdout):
            kind, width_str, height_str = match.groups()
            sizes[kind] = (int(width_str), int(height_str))

        if "Override" in sizes:
            return sizes["Override"]
        if "Physical" in sizes:
            return sizes["Physical"]

        raise ADBError(
            f"Could not parse screen size from `wm size` output: {result.stdout.strip()}",
            returncode=result.returncode,
        )

    def tap(self, x: int, y: int) -> None:
        """Tap a screen coordinate `(x, y)`."""
        vx = self._validate_coordinate("x", x)
        vy = self._validate_coordinate("y", y)
        self._run_adb(["shell", "input", "tap", str(vx), str(vy)], use_device=True)

    def type_text(self, text: str) -> None:
        """Type printable ASCII text into the currently focused Android input field."""
        encoded = self._escape_adb_input_text(text)
        self._run_adb(["shell", "input", "text", encoded], use_device=True)

    def swipe(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        *,
        duration_ms: int = 300,
    ) -> None:
        """Swipe from `(start_x, start_y)` to `(end_x, end_y)` over `duration_ms`."""
        sx = self._validate_coordinate("start_x", start_x)
        sy = self._validate_coordinate("start_y", start_y)
        ex = self._validate_coordinate("end_x", end_x)
        ey = self._validate_coordinate("end_y", end_y)
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or duration_ms <= 0:
            raise ValueError(f"duration_ms must be a positive integer, got: {duration_ms!r}")

        self._run_adb(
            ["shell", "input", "swipe", str(sx), str(sy), str(ex), str(ey), str(duration_ms)],
            use_device=True,
        )

    def scroll(
        self,
        direction: str,
        *,
        distance_ratio: float = 0.5,
        duration_ms: int = 350,
    ) -> None:
        """Scroll the viewport in the requested reading direction ('down', 'up', 'left', 'right')."""
        normalized = direction.strip().lower()
        if normalized not in _ALLOWED_SCROLL_DIRECTIONS:
            allowed = ", ".join(sorted(_ALLOWED_SCROLL_DIRECTIONS))
            raise ValueError(f"Invalid scroll direction '{direction}'. Allowed: {allowed}")
        if not (0.1 <= distance_ratio <= 0.9):
            raise ValueError(f"distance_ratio must be between 0.1 and 0.9, got: {distance_ratio}")

        width, height = self.get_screen_size()
        center_x = width // 2
        center_y = height // 2
        half_dx = int((width * distance_ratio) / 2)
        half_dy = int((height * distance_ratio) / 2)

        if normalized == "down":
            # Swipe finger upward to move content down into view.
            self.swipe(center_x, center_y + half_dy, center_x, center_y - half_dy, duration_ms=duration_ms)
        elif normalized == "up":
            self.swipe(center_x, center_y - half_dy, center_x, center_y + half_dy, duration_ms=duration_ms)
        elif normalized == "right":
            self.swipe(center_x + half_dx, center_y, center_x - half_dx, center_y, duration_ms=duration_ms)
        else:  # "left"
            self.swipe(center_x - half_dx, center_y, center_x + half_dx, center_y, duration_ms=duration_ms)

    def press_key(self, key: str) -> None:
        """Press an allowlisted Android system key (e.g., 'back', 'home', 'enter')."""
        normalized = key.strip().lower()
        keycode = _ALLOWED_KEYEVENTS.get(normalized)
        if keycode is None:
            allowed = ", ".join(sorted(_ALLOWED_KEYEVENTS))
            raise ValueError(f"Unsupported key '{key}'. Allowed keys: {allowed}")
        self._run_adb(["shell", "input", "keyevent", keycode], use_device=True)
