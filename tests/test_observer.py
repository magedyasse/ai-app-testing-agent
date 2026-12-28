"""Unit and live integration tests for UI XML parsing and ScreenObserver."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.android.controller import ADBError, AndroidController
from app.android.observer import (
    Bounds,
    ScreenObserver,
    UIParseError,
    detect_crash_dialog,
    parse_bounds,
    parse_screen,
)

SAMPLE_LOGIN_XML = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout"
        package="com.android.systemui" content-desc="" clickable="false"
        enabled="true" bounds="[0,0][1080,63]" />
  <node index="1" text="" resource-id="" class="android.widget.LinearLayout"
        package="com.shop.demo" content-desc="" clickable="false"
        enabled="true" bounds="[0,63][1080,2400]">
    <node index="0" text="Sign in" resource-id="com.shop.demo:id/title"
          class="android.widget.TextView" package="com.shop.demo"
          content-desc="" clickable="false" enabled="true"
          bounds="[100,200][500,280]" />
    <node index="1" text="" resource-id="com.shop.demo:id/email_input"
          class="android.widget.EditText" package="com.shop.demo"
          content-desc="" hint="Email address" clickable="true" enabled="true"
          focusable="true" focused="true" bounds="[100,320][980,440]" />
    <node index="2" text="SuperSecret123" resource-id="com.shop.demo:id/password_input"
          class="android.widget.EditText" package="com.shop.demo"
          content-desc="" hint="Password" clickable="true" enabled="true"
          password="true" bounds="[100,480][980,600]" />
    <node index="3" text="Login" resource-id="com.shop.demo:id/btn_login"
          class="android.widget.Button" package="com.shop.demo"
          content-desc="Submit login" clickable="true" enabled="true"
          bounds="[100,660][980,780]" />
    <node index="4" text="Hidden" resource-id="com.shop.demo:id/zero_area"
          class="android.widget.TextView" package="com.shop.demo"
          content-desc="" clickable="true" enabled="true"
          bounds="[0,0][0,0]" />
  </node>
</hierarchy>
"""


def test_parse_bounds_computes_dimensions_and_center() -> None:
    bounds = parse_bounds("[100,200][500,300]")

    assert bounds == Bounds(left=100, top=200, right=500, bottom=300)
    assert bounds.width == 400
    assert bounds.height == 100
    assert bounds.center == (300, 250)
    assert bounds.is_valid is True


def test_parse_bounds_rejects_malformed_string() -> None:
    with pytest.raises(UIParseError, match="Invalid bounds"):
        parse_bounds("100,200,300,400")


def test_parse_screen_filters_wrappers_and_zero_area_nodes() -> None:
    state = parse_screen(SAMPLE_LOGIN_XML)

    assert state.package_name == "com.shop.demo"
    assert state.rotation == 0
    # Layout wrappers and zero-area node are excluded -> 4 meaningful elements remain.
    assert len(state.elements) == 4
    assert [el.element_id for el in state.elements] == ["e1", "e2", "e3", "e4"]


def test_parse_screen_redacts_password_in_summary_and_visible_texts() -> None:
    state = parse_screen(SAMPLE_LOGIN_XML)

    summary = state.to_compact_summary()
    assert "SuperSecret123" not in summary
    assert "[REDACTED]" in summary
    assert "SuperSecret123" not in state.visible_texts
    assert "[REDACTED]" in state.visible_texts


def test_screen_state_element_search_methods() -> None:
    state = parse_screen(SAMPLE_LOGIN_XML)

    login_btn = state.find_element(text="login", clickable_only=True)
    assert login_btn is not None
    assert login_btn.element_id == "e4"
    assert login_btn.center == (540, 720)
    assert login_btn.short_resource_id == "btn_login"

    by_id = state.get_by_id("e2")
    assert by_id is not None
    assert by_id.is_editable is True
    assert by_id.hint == "Email address"

    by_res = state.find_element(resource_id="btn_login")
    assert by_res == login_btn

    by_desc = state.find_element(content_desc="Submit login", exact=True)
    assert by_desc == login_btn

    assert state.find_element(text="Nonexistent") is None
    assert len(state.interactive_elements) == 3


def test_screen_hash_changes_when_screen_content_changes() -> None:
    state_a = parse_screen(SAMPLE_LOGIN_XML)
    state_b = parse_screen(SAMPLE_LOGIN_XML)
    modified_xml = SAMPLE_LOGIN_XML.replace('text="Login"', 'text="Sign Out"')
    state_c = parse_screen(modified_xml)

    assert state_a.screen_hash == state_b.screen_hash
    assert state_a.screen_hash != state_c.screen_hash


def test_parse_screen_rejects_empty_and_invalid_xml() -> None:
    with pytest.raises(UIParseError, match="empty"):
        parse_screen("   ")

    with pytest.raises(UIParseError, match="Malformed"):
        parse_screen("<hierarchy><unclosed></hierarchy>")

    with pytest.raises(UIParseError, match="Expected root tag"):
        parse_screen("<other></other>")


def test_parse_real_captured_ui_xml_file_if_present() -> None:
    ui_xml_path = Path(__file__).resolve().parents[1] / "ui.xml"
    if not ui_xml_path.exists():
        pytest.skip("Root ui.xml fixture not present.")

    xml_text = ui_xml_path.read_text(encoding="utf-8")
    state = parse_screen(xml_text)

    assert state.package_name == "com.google.android.googlequicksearchbox"
    assert len(state.elements) > 5
    search_box = state.find_element(resource_id="googleapp_search_box")
    assert search_box is not None
    assert search_box.is_editable is True
    assert search_box.center == (476, 137)


def test_screen_observer_delegates_to_controller_with_mock(tmp_path: Path) -> None:
    mock_controller = MagicMock(spec=AndroidController)
    mock_controller.dump_ui_xml.return_value = SAMPLE_LOGIN_XML
    shot_file = tmp_path / "step_1.png"
    mock_controller.capture_screenshot.return_value = shot_file

    observer = ScreenObserver(mock_controller)
    state = observer.observe(screenshot_path=shot_file)

    mock_controller.dump_ui_xml.assert_called_once_with(output_path=None, compressed=False)
    mock_controller.capture_screenshot.assert_called_once_with(shot_file)
    assert state.package_name == "com.shop.demo"
    assert state.screenshot_path == shot_file.resolve()


def test_live_screen_observer_reads_running_emulator(tmp_path: Path) -> None:
    controller = AndroidController()
    if not controller.is_device_connected():
        pytest.skip("No live Android device/emulator connected.")

    observer = ScreenObserver(controller)
    state = observer.observe(screenshot_path=tmp_path / "live_obs.png")

    assert state.package_name != ""
    assert len(state.elements) > 0
    assert state.screenshot_path is not None and state.screenshot_path.exists()
    assert len(state.screen_hash) == 64


def test_detect_crash_dialog_identifies_crash_and_anr_without_false_positives() -> None:
    crash_xml = """<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="Shopping App keeps stopping" resource-id="android:id/alertTitle"
            class="android.widget.TextView" package="android" clickable="false"
            enabled="true" bounds="[100,800][980,900]" />
      <node text="Close app" resource-id="android:id/aerr_close"
            class="android.widget.Button" package="android" clickable="true"
            enabled="true" bounds="[100,920][980,1040]" />
    </hierarchy>"""
    crash_result = detect_crash_dialog(parse_screen(crash_xml))
    assert crash_result.crashed is True
    assert crash_result.crash_type == "crash_dialog"

    anr_xml = """<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="Shopping App isn't responding" resource-id="android:id/alertTitle"
            class="android.widget.TextView" package="android" clickable="false"
            enabled="true" bounds="[100,800][980,900]" />
      <node text="Wait" resource-id="android:id/aerr_wait"
            class="android.widget.Button" package="android" clickable="true"
            enabled="true" bounds="[100,920][980,1040]" />
    </hierarchy>"""
    anr_result = detect_crash_dialog(parse_screen(anr_xml))
    assert anr_result.crashed is True
    assert anr_result.crash_type == "anr_dialog"

    # Normal in-app article text mentioning "keeps stopping" must NOT trigger a false positive.
    article_xml = """<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="Why my old phone keeps stopping randomly" resource-id="com.news.app:id/headline"
            class="android.widget.TextView" package="com.news.app" clickable="false"
            enabled="true" bounds="[50,200][900,320]" />
    </hierarchy>"""
    normal_result = detect_crash_dialog(parse_screen(article_xml))
    assert normal_result.crashed is False
    assert normal_result.crash_type is None


def test_check_app_crash_detects_dead_process() -> None:
    mock_controller = MagicMock(spec=AndroidController)
    mock_controller.is_app_running.return_value = False
    observer = ScreenObserver(mock_controller)

    result = observer.check_app_crash("com.shop.demo", state=parse_screen(SAMPLE_LOGIN_XML))

    assert result.crashed is True
    assert result.crash_type == "process_not_running"
    assert "com.shop.demo" in result.reason


def test_wait_for_stable_screen_waits_for_two_matching_hashes_and_recovers_from_dump_error(
    tmp_path: Path,
) -> None:
    mock_controller = MagicMock(spec=AndroidController)
    loading_xml = SAMPLE_LOGIN_XML.replace('text="Login"', 'text="Loading..."')
    mock_controller.dump_ui_xml.side_effect = [
        ADBError("UIAutomator dump failed: ERROR: could not get idle state."),
        loading_xml,
        SAMPLE_LOGIN_XML,
        SAMPLE_LOGIN_XML,
    ]
    shot_file = tmp_path / "stable.png"
    mock_controller.capture_screenshot.return_value = shot_file

    observer = ScreenObserver(mock_controller)
    with patch("app.android.observer.time.sleep"):
        result = observer.wait_for_stable_screen(
            timeout=5.0,
            poll_interval=0.1,
            stable_checks=2,
            screenshot_path=shot_file,
        )

    assert result.is_stable is True
    assert result.polls == 4
    assert result.state.find_element(text="Login") is not None
    assert result.state.screenshot_path == shot_file
    # Screenshot should only be taken ONCE after stabilization, not on every poll.
    mock_controller.capture_screenshot.assert_called_once_with(shot_file)


def test_wait_for_stable_screen_returns_unstable_on_timeout_when_screen_keeps_changing() -> None:
    mock_controller = MagicMock(spec=AndroidController)
    mock_controller.dump_ui_xml.side_effect = [
        SAMPLE_LOGIN_XML.replace('text="Login"', f'text="Tick {i}"') for i in range(1, 20)
    ]
    observer = ScreenObserver(mock_controller)

    # Simulate advancing monotonic clock so the test finishes instantly without real waiting.
    ticks = iter([0.0, 0.2, 0.4, 0.6, 0.8, 1.1, 1.2])
    with patch("app.android.observer.time.monotonic", side_effect=lambda: next(ticks)), patch(
        "app.android.observer.time.sleep"
    ):
        result = observer.wait_for_stable_screen(timeout=1.0, poll_interval=0.2, stable_checks=2)

    assert result.is_stable is False
    assert result.polls >= 2
    assert result.state is not None


def test_parse_screen_ignores_ime_keyboard_overlay_when_detecting_primary_package() -> None:
    keys = "\n".join(
        f'<node text="{ch}" package="com.google.android.inputmethod.latin" '
        f'class="android.widget.Button" clickable="true" enabled="true" bounds="[{i*30},1600][{(i+1)*30},1700]" />'
        for i, ch in enumerate("qwertyuiopasdfghjkl")
    )
    xml = f"""<?xml version='1.0' encoding='UTF-8'?>
    <hierarchy rotation="0">
      <node text="Use Wi-Fi" package="com.google.android.settings.intelligence"
            class="android.widget.TextView" clickable="false" enabled="true" bounds="[50,200][500,300]" />
      {keys}
    </hierarchy>"""

    state = parse_screen(xml)
    assert state.package_name == "com.google.android.settings.intelligence"
