"""Unit and live integration tests for the Android automation foundation."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from app.android.controller import (
    ADBError,
    ADBNotFoundError,
    ADBTimeoutError,
    AndroidController,
    AndroidDevice,
    DeviceNotFoundError,
)


def _completed_process(
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
    args: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=args or ["adb"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _completed_bytes_process(
    stdout: bytes = b"",
    stderr: bytes = b"",
    returncode: int = 0,
    args: list[str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        args=args or ["adb"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


# ---------------------------------------------------------------------------
# Unit tests (offline, mocked subprocess — no emulator required)
# ---------------------------------------------------------------------------


def test_list_devices_parses_statuses_and_ignores_daemon_noise() -> None:
    sample_output = (
        "* daemon not running; starting now at tcp:5037\n"
        "* daemon started successfully\n"
        "List of devices attached\n"
        "emulator-5554\tdevice\n"
        "emulator-5556\toffline\n"
        "R58M123456A\tunauthorized\n"
        "\n"
    )
    controller = AndroidController()

    with patch("subprocess.run", return_value=_completed_process(stdout=sample_output)) as mock_run:
        devices = controller.list_devices()

    assert devices == [
        AndroidDevice(serial="emulator-5554", status="device"),
        AndroidDevice(serial="emulator-5556", status="offline"),
        AndroidDevice(serial="R58M123456A", status="unauthorized"),
    ]
    assert devices[0].is_ready is True
    assert devices[1].is_ready is False
    assert devices[2].is_ready is False
    mock_run.assert_called_once()
    assert mock_run.call_args.args[0] == ["adb", "devices"]


def test_list_devices_returns_empty_list_when_none_attached() -> None:
    controller = AndroidController()
    output = "List of devices attached\n\n"

    with patch("subprocess.run", return_value=_completed_process(stdout=output)):
        assert controller.list_devices() == []


def test_resolve_device_auto_selects_single_ready_device() -> None:
    controller = AndroidController()
    output = (
        "List of devices attached\n"
        "emulator-5554\tdevice\n"
        "emulator-5556\toffline\n"
    )

    with patch("subprocess.run", return_value=_completed_process(stdout=output)):
        assert controller.resolve_device() == "emulator-5554"


def test_resolve_device_raises_when_no_ready_devices() -> None:
    controller = AndroidController()
    output = "List of devices attached\nemulator-5556\toffline\n"

    with patch("subprocess.run", return_value=_completed_process(stdout=output)):
        with pytest.raises(DeviceNotFoundError, match="No ready Android devices"):
            controller.resolve_device()


def test_resolve_device_raises_when_multiple_ready_devices_without_id() -> None:
    controller = AndroidController()
    output = (
        "List of devices attached\n"
        "emulator-5554\tdevice\n"
        "emulator-5556\tdevice\n"
    )

    with patch("subprocess.run", return_value=_completed_process(stdout=output)):
        with pytest.raises(DeviceNotFoundError, match="Multiple ready Android devices"):
            controller.resolve_device()


def test_resolve_device_raises_when_explicit_device_not_ready() -> None:
    controller = AndroidController(device_id="emulator-5554")
    output = "List of devices attached\nemulator-5554\tunauthorized\n"

    with patch("subprocess.run", return_value=_completed_process(stdout=output)):
        with pytest.raises(DeviceNotFoundError, match="unauthorized"):
            controller.resolve_device()


def test_run_adb_raises_not_found_error() -> None:
    controller = AndroidController(adb_path="missing-adb")

    with patch("subprocess.run", side_effect=FileNotFoundError):
        with pytest.raises(ADBNotFoundError, match="missing-adb"):
            controller.list_devices()


def test_run_adb_raises_timeout_error() -> None:
    controller = AndroidController(default_timeout=1.5)

    with patch(
        "subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd=["adb", "devices"], timeout=1.5),
    ):
        with pytest.raises(ADBTimeoutError, match="timed out"):
            controller.list_devices()


def test_run_adb_raises_adb_error_on_nonzero_exit() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch(
        "subprocess.run",
        return_value=_completed_process(returncode=1, stderr="error: device offline"),
    ):
        with pytest.raises(ADBError, match="device offline") as exc_info:
            controller._run_adb(["shell", "echo", "hi"])

    assert exc_info.value.returncode == 1


def test_get_device_info_returns_expected_properties() -> None:
    controller = AndroidController(device_id="emulator-5554")
    responses = [
        _completed_process(stdout="17\n"),
        _completed_process(stdout="37\n"),
        _completed_process(stdout="sdk_gphone64_x86_64\n"),
    ]

    with patch("subprocess.run", side_effect=responses) as mock_run:
        info = controller.get_device_info()

    assert info == {
        "serial": "emulator-5554",
        "android_version": "17",
        "api_level": "37",
        "model": "sdk_gphone64_x86_64",
    }
    assert mock_run.call_count == 3
    first_cmd = mock_run.call_args_list[0].args[0]
    assert first_cmd == ["adb", "-s", "emulator-5554", "shell", "getprop", "ro.build.version.release"]


def test_is_app_installed_uses_exact_match_not_substring() -> None:
    controller = AndroidController(device_id="emulator-5554")
    output = (
        "package:com.android.settings.auto_generated_rro_product__\n"
        "package:com.android.settings\n"
    )

    with patch("subprocess.run", return_value=_completed_process(stdout=output)):
        assert controller.is_app_installed("com.android.settings") is True

    only_prefix_output = "package:com.android.settings.auto_generated_rro_product__\n"
    with patch("subprocess.run", return_value=_completed_process(stdout=only_prefix_output)):
        assert controller.is_app_installed("com.android.settings") is False


def test_package_name_validation_blocks_device_shell_injection() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with pytest.raises(ValueError, match="Invalid Android package name"):
        controller.reset_app("com.example.app; rm -rf /sdcard/*")

    with pytest.raises(ValueError, match="Invalid Android package name"):
        controller.is_app_installed("not_a_package")


def test_install_apk_validates_file_and_runs_adb_install(tmp_path: Path) -> None:
    apk_file = tmp_path / "demo.apk"
    apk_file.write_bytes(b"fake-apk-content")
    controller = AndroidController(device_id="emulator-5554")

    with patch(
        "subprocess.run",
        return_value=_completed_process(stdout="Performing Streamed Install\nSuccess\n"),
    ) as mock_run:
        controller.install_apk(apk_file)

    called_cmd = mock_run.call_args.args[0]
    assert called_cmd == ["adb", "-s", "emulator-5554", "install", "-r", "-g", str(apk_file.resolve())]
    assert mock_run.call_args.kwargs["timeout"] == 120.0


def test_install_apk_raises_when_missing_or_wrong_extension(tmp_path: Path) -> None:
    controller = AndroidController(device_id="emulator-5554")

    with pytest.raises(FileNotFoundError):
        controller.install_apk(tmp_path / "missing.apk")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.apk"):
        controller.install_apk(txt_file)


def test_install_apk_raises_adb_error_when_success_not_reported(tmp_path: Path) -> None:
    apk_file = tmp_path / "broken.apk"
    apk_file.write_bytes(b"bad")
    controller = AndroidController(device_id="emulator-5554")

    with patch(
        "subprocess.run",
        return_value=_completed_process(stdout="Failure [INSTALL_FAILED_INVALID_APK]\n", returncode=0),
    ):
        with pytest.raises(ADBError, match="INSTALL_FAILED_INVALID_APK"):
            controller.install_apk(apk_file)


def test_launch_app_resolves_activity_and_starts_app() -> None:
    controller = AndroidController(device_id="emulator-5554")
    responses = [
        _completed_process(
            stdout="priority=0 preferredOrder=0\ncom.android.settings/.Settings\n"
        ),
        _completed_process(
            stdout="Starting: Intent { cmp=com.android.settings/.Settings }\nStatus: ok\nComplete\n"
        ),
    ]

    with patch("subprocess.run", side_effect=responses) as mock_run:
        component = controller.launch_app("com.android.settings")

    assert component == "com.android.settings/.Settings"
    assert mock_run.call_args_list[0].args[0] == [
        "adb", "-s", "emulator-5554", "shell", "cmd", "package", "resolve-activity", "--brief", "com.android.settings",
    ]
    assert mock_run.call_args_list[1].args[0] == [
        "adb", "-s", "emulator-5554", "shell", "am", "start", "-W", "-n", "com.android.settings/.Settings",
    ]


def test_launch_app_detects_am_start_error_even_with_exit_code_zero() -> None:
    controller = AndroidController(device_id="emulator-5554")
    error_output = "Error type 3\nError: Activity class {com.example.app/.Missing} does not exist.\n"

    with patch(
        "subprocess.run",
        return_value=_completed_process(stdout=error_output, returncode=0),
    ):
        with pytest.raises(ADBError, match="does not exist"):
            controller.launch_app("com.example.app", activity=".Missing")


def test_stop_app_and_reset_app() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch("subprocess.run", return_value=_completed_process(stdout="")) as mock_run:
        controller.stop_app("com.example.app")
    assert mock_run.call_args.args[0] == [
        "adb", "-s", "emulator-5554", "shell", "am", "force-stop", "com.example.app",
    ]

    with patch("subprocess.run", return_value=_completed_process(stdout="Success\n")) as mock_run:
        controller.reset_app("com.example.app")
    assert mock_run.call_args.args[0] == [
        "adb", "-s", "emulator-5554", "shell", "pm", "clear", "com.example.app",
    ]

    with patch("subprocess.run", return_value=_completed_process(stdout="Failed\n")):
        with pytest.raises(ADBError, match="Failed to reset app"):
            controller.reset_app("com.example.app")


def test_is_app_running_checks_pidof_output() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch("subprocess.run", return_value=_completed_process(stdout="1265\n", returncode=0)) as mock_run:
        assert controller.is_app_running("com.example.app") is True
    assert mock_run.call_args.args[0] == ["adb", "-s", "emulator-5554", "shell", "pidof", "com.example.app"]

    with patch("subprocess.run", return_value=_completed_process(stdout="", returncode=1)):
        assert controller.is_app_running("com.example.app") is False


def test_capture_screenshot_validates_png_and_writes_file(tmp_path: Path) -> None:
    controller = AndroidController(device_id="emulator-5554")
    fake_png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDRfake"
    out_file = tmp_path / "nested" / "screen.png"

    with patch(
        "subprocess.run",
        return_value=_completed_bytes_process(stdout=fake_png),
    ) as mock_run:
        saved_path = controller.capture_screenshot(out_file)

    assert saved_path == out_file.resolve()
    assert saved_path.read_bytes() == fake_png
    assert mock_run.call_args.args[0] == ["adb", "-s", "emulator-5554", "exec-out", "screencap", "-p"]
    assert mock_run.call_args.kwargs["text"] is False


def test_capture_screenshot_rejects_corrupted_png_output() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch(
        "subprocess.run",
        return_value=_completed_bytes_process(stdout=b"not a png error message"),
    ):
        with pytest.raises(ADBError, match="Invalid PNG data"):
            controller.capture_screenshot_bytes()


def test_dump_ui_xml_extracts_saves_and_cleans_up(tmp_path: Path) -> None:
    controller = AndroidController(device_id="emulator-5554")
    sample_xml = "<?xml version='1.0' encoding='UTF-8'?><hierarchy rotation=\"0\"><node text=\"OK\"/></hierarchy>"
    out_file = tmp_path / "snapshots" / "ui.xml"
    responses = [
        _completed_process(stdout="UI hierchary dumped to: /sdcard/ai_agent_ui_dump.xml\n"),
        _completed_process(stdout=sample_xml),
        _completed_process(stdout=""),
    ]

    with patch("subprocess.run", side_effect=responses) as mock_run:
        xml = controller.dump_ui_xml(output_path=out_file, compressed=True)

    assert xml == sample_xml
    assert out_file.read_text(encoding="utf-8") == sample_xml
    assert mock_run.call_count == 3
    assert mock_run.call_args_list[0].args[0] == [
        "adb", "-s", "emulator-5554", "shell", "uiautomator", "dump", "--compressed", "/sdcard/ai_agent_ui_dump.xml",
    ]
    assert mock_run.call_args_list[1].args[0] == [
        "adb", "-s", "emulator-5554", "exec-out", "cat", "/sdcard/ai_agent_ui_dump.xml",
    ]
    assert mock_run.call_args_list[2].args[0] == [
        "adb", "-s", "emulator-5554", "shell", "rm", "-f", "/sdcard/ai_agent_ui_dump.xml",
    ]


def test_dump_ui_xml_detects_uiautomator_error_and_still_cleans_up() -> None:
    controller = AndroidController(device_id="emulator-5554")
    responses = [
        _completed_process(stdout="ERROR: could not get idle state.\n", returncode=0),
        _completed_process(stdout=""),
    ]

    with patch("subprocess.run", side_effect=responses) as mock_run:
        with pytest.raises(ADBError, match="could not get idle state"):
            controller.dump_ui_xml()

    assert mock_run.call_count == 2
    assert mock_run.call_args_list[1].args[0][-2:] == ["-f", "/sdcard/ai_agent_ui_dump.xml"]


def test_tap_validates_coordinates_and_runs_input_tap() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch("subprocess.run", return_value=_completed_process()) as mock_run:
        controller.tap(476, 137)

    assert mock_run.call_args.args[0] == ["adb", "-s", "emulator-5554", "shell", "input", "tap", "476", "137"]

    with pytest.raises(ValueError, match="non-negative integer"):
        controller.tap(-10, 50)

    with pytest.raises(ValueError, match="non-negative integer"):
        controller.tap(True, 50)


def test_type_text_escapes_spaces_and_shell_metacharacters() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch("subprocess.run", return_value=_completed_process()) as mock_run:
        controller.type_text("hello world;a&b")

    assert mock_run.call_args.args[0] == [
        "adb", "-s", "emulator-5554", "shell", "input", "text", r"hello%sworld\;a\&b",
    ]


def test_type_text_rejects_empty_newlines_and_non_ascii() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with pytest.raises(ValueError, match="empty"):
        controller.type_text("")

    with pytest.raises(ValueError, match="press_key"):
        controller.type_text("line1\nline2")

    with pytest.raises(ValueError, match="printable ASCII"):
        controller.type_text("حليب")


def test_get_screen_size_prefers_override_over_physical() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch(
        "subprocess.run",
        return_value=_completed_process(stdout="Physical size: 1080x2400\n"),
    ):
        assert controller.get_screen_size() == (1080, 2400)

    with patch(
        "subprocess.run",
        return_value=_completed_process(
            stdout="Physical size: 1080x2400\nOverride size: 720x1600\n"
        ),
    ):
        assert controller.get_screen_size() == (720, 1600)


def test_scroll_down_swipes_finger_upward_using_screen_size() -> None:
    controller = AndroidController(device_id="emulator-5554")
    responses = [
        _completed_process(stdout="Physical size: 1080x2400\n"),
        _completed_process(stdout=""),
    ]

    with patch("subprocess.run", side_effect=responses) as mock_run:
        controller.scroll("down", distance_ratio=0.5, duration_ms=300)

    swipe_cmd = mock_run.call_args_list[1].args[0]
    # Center X=540, Center Y=1200, half_dy=600 -> swipe from y=1800 to y=600
    assert swipe_cmd == [
        "adb", "-s", "emulator-5554", "shell", "input", "swipe", "540", "1800", "540", "600", "300",
    ]

    with pytest.raises(ValueError, match="Invalid scroll direction"):
        controller.scroll("diagonal")


def test_press_key_enforces_allowlist() -> None:
    controller = AndroidController(device_id="emulator-5554")

    with patch("subprocess.run", return_value=_completed_process()) as mock_run:
        controller.press_key("back")

    assert mock_run.call_args.args[0] == [
        "adb", "-s", "emulator-5554", "shell", "input", "keyevent", "KEYCODE_BACK",
    ]

    with pytest.raises(ValueError, match="Unsupported key"):
        controller.press_key("KEYCODE_POWER; rm -rf /")


# ---------------------------------------------------------------------------
# Live integration tests (requires running emulator / connected device)
# ---------------------------------------------------------------------------


def test_live_emulator_connection_and_device_info() -> None:
    controller = AndroidController()
    if not controller.is_device_connected():
        pytest.skip("No live Android device/emulator connected.")

    devices = controller.list_devices()
    assert any(device.is_ready for device in devices)

    info = controller.get_device_info()
    assert info["serial"]
    assert info["android_version"]
    assert info["api_level"].isdigit()
    assert info["model"]


def test_live_app_lifecycle_with_android_settings() -> None:
    controller = AndroidController()
    if not controller.is_device_connected():
        pytest.skip("No live Android device/emulator connected.")

    assert controller.is_app_installed("com.android.settings") is True
    assert controller.is_app_installed("com.nonexistent.fake.app.xyz") is False

    component = controller.launch_app("com.android.settings")
    assert component.startswith("com.android.settings/")

    controller.stop_app("com.android.settings")


def test_live_capture_screenshot_and_dump_ui_xml(tmp_path: Path) -> None:
    controller = AndroidController()
    if not controller.is_device_connected():
        pytest.skip("No live Android device/emulator connected.")

    screenshot_file = controller.capture_screenshot(tmp_path / "live_screen.png")
    assert screenshot_file.exists()
    assert screenshot_file.stat().st_size > 1024
    assert screenshot_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    xml_file = tmp_path / "live_ui.xml"
    xml = controller.dump_ui_xml(output_path=xml_file)
    assert "<hierarchy" in xml
    assert "<node" in xml
    assert xml_file.read_text(encoding="utf-8") == xml


def test_live_ui_interactions_in_settings() -> None:
    from app.android.observer import ScreenObserver

    controller = AndroidController()
    if not controller.is_device_connected():
        pytest.skip("No live Android device/emulator connected.")

    observer = ScreenObserver(controller)
    width, height = controller.get_screen_size()
    assert width > 0 and height > 0

    try:
        controller.launch_app("com.android.settings")
        initial_result = observer.wait_for_stable_screen(timeout=8.0, poll_interval=0.3)
        initial_state = initial_result.state
        assert initial_state.package_name == "com.android.settings"

        crash_status = observer.check_app_crash("com.android.settings", state=initial_state)
        assert crash_status.crashed is False

        # Scroll down and wait for UI stabilization instead of fixed sleeps.
        controller.scroll("down")
        scrolled_state = observer.wait_for_stable_screen(timeout=8.0, poll_interval=0.3).state
        assert scrolled_state.screen_hash != initial_state.screen_hash

        # Scroll back up and test tap + type_text in Settings Search if present.
        controller.scroll("up")
        top_state = observer.wait_for_stable_screen(timeout=8.0, poll_interval=0.3).state
        search_el = top_state.find_element(text="Search")
        if search_el is not None:
            controller.tap(*search_el.center)
            observer.wait_for_stable_screen(timeout=6.0, poll_interval=0.3)
            controller.type_text("wifi test")
            typed_state = observer.wait_for_stable_screen(timeout=6.0, poll_interval=0.3).state
            assert any("wifi test" in txt.lower() for txt in typed_state.visible_texts)
            controller.press_key("back")
    finally:
        controller.stop_app("com.android.settings")
