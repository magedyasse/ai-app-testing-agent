"""EvidenceManager: organizes per-run screenshots, UI XML snapshots, and reports."""

from __future__ import annotations

import re
from pathlib import Path

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_label(label: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", label.strip()).strip("._")
    return cleaned or "artifact"


class EvidenceManager:
    """Manages structured on-disk evidence artifacts for a single test run."""

    def __init__(self, base_dir: str | Path, run_id: str) -> None:
        safe_run_id = _sanitize_label(run_id)
        self.run_id = safe_run_id
        self.run_dir = (Path(base_dir).expanduser().resolve() / safe_run_id)
        self.screenshots_dir = self.run_dir / "screenshots"
        self.xml_dir = self.run_dir / "xml"
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def screenshot_path(self, label: str) -> Path:
        """Return the destination path for a step screenshot PNG."""
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        return self.screenshots_dir / f"{_sanitize_label(label)}.png"

    def xml_path(self, label: str) -> Path:
        """Return the destination path for a step UIAutomator XML snapshot."""
        self.xml_dir.mkdir(parents=True, exist_ok=True)
        return self.xml_dir / f"{_sanitize_label(label)}.xml"

    def save_xml_snapshot(self, label: str, xml_content: str) -> Path:
        """Write raw UIAutomator XML content to the run's `xml/` folder."""
        dest = self.xml_path(label)
        dest.write_text(xml_content, encoding="utf-8")
        return dest

    @property
    def report_json_path(self) -> Path:
        return self.run_dir / "report.json"

    @property
    def report_markdown_path(self) -> Path:
        return self.run_dir / "report.md"
