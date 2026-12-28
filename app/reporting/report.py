"""ReportGenerator: builds inspectable JSON and Markdown test reports with evidence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.reporting.evidence import EvidenceManager

if TYPE_CHECKING:
    from app.agent.orchestrator import TestRunResult

# Approximate USD rates per 1,000,000 tokens (prompt_usd_per_1m, completion_usd_per_1m).
# Kept configurable/transparent; unknown models return None instead of guessing.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "llama-3.3-70b-versatile": (0.59, 0.79),
}


def estimate_model_cost_usd(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float | None:
    """Return estimated USD cost for known models, or None when pricing is unknown."""
    rates = MODEL_PRICING_PER_1M_USD.get(model_name.strip().lower())
    if rates is None:
        return None
    prompt_rate, completion_rate = rates
    cost = (prompt_tokens / 1_000_000.0) * prompt_rate + (
        completion_tokens / 1_000_000.0
    ) * completion_rate
    return round(cost, 6)


def build_failure_explanation(result: TestRunResult) -> str | None:
    """Produce a concise, actionable failure explanation for FAIL / INCONCLUSIVE runs."""
    if result.status == "PASS":
        return None

    parts = [f"Category: `{result.failure_category}` — {result.summary}"]

    unverified = [cp for cp in result.plan.checkpoints if not cp.completed]
    if unverified:
        cp_desc = "; ".join(
            f"{cp.id} ({cp.description}, expected={cp.expected_texts})" for cp in unverified
        )
        parts.append(f"Unverified checkpoints: {cp_desc}.")

    if result.steps:
        last_step = result.steps[-1]
        if last_step.validation_error:
            parts.append(f"Last step validation error: {last_step.validation_error}")
        elif last_step.execution_error:
            parts.append(f"Last step execution error: {last_step.execution_error}")

    return " ".join(parts)


class ReportGenerator:
    """Generates machine-readable JSON and human-readable Markdown test reports."""

    def build_report_dict(
        self,
        result: TestRunResult,
        *,
        run_id: str = "",
        model_name: str = "",
    ) -> dict[str, Any]:
        """Build the canonical structured report dictionary from a TestRunResult."""
        resolved_model = model_name or result.model_name
        estimated_cost = estimate_model_cost_usd(
            resolved_model,
            result.total_prompt_tokens,
            result.total_completion_tokens,
        )
        failure_explanation = build_failure_explanation(result)

        return {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "goal": result.goal,
            "package_name": result.package_name,
            "status": result.status,
            "failure_category": result.failure_category,
            "summary": result.summary,
            "failure_explanation": failure_explanation,
            "metrics": {
                "total_steps": result.total_steps,
                "recovery_count": result.recovery_count,
                "elapsed_seconds": result.elapsed_seconds,
            },
            "model": {
                "name": resolved_model or "unknown",
                "prompt_tokens": result.total_prompt_tokens,
                "completion_tokens": result.total_completion_tokens,
                "total_tokens": result.total_tokens,
                "estimated_cost_usd": estimated_cost,
            },
            # Keep top-level `usage` for backwards compatibility with Stage 4 consumers.
            "usage": {
                "prompt_tokens": result.total_prompt_tokens,
                "completion_tokens": result.total_completion_tokens,
                "total_tokens": result.total_tokens,
                "estimated_cost_usd": estimated_cost,
            },
            "artifacts": {
                "evidence_dir": str(result.evidence_dir) if result.evidence_dir else None,
                "report_json_path": str(result.report_json_path) if result.report_json_path else None,
                "report_markdown_path": (
                    str(result.report_markdown_path) if result.report_markdown_path else None
                ),
            },
            "plan": result.plan.model_dump(),
            "verification_history": [
                {
                    "checkpoint_id": rec.checkpoint_id,
                    "verified": rec.verified,
                    "evidence": rec.evidence,
                    "screen_hash": rec.screen_hash,
                    "screen_package": rec.screen_package,
                }
                for rec in result.verification_history
            ],
            "steps": [
                {
                    "step_number": step.step_number,
                    "screen_package": step.screen_package,
                    "before_hash": step.before_hash,
                    "after_hash": step.after_hash,
                    "action": step.action.model_dump(),
                    "validation_passed": step.validation_passed,
                    "validation_error": step.validation_error,
                    "executed": step.executed,
                    "execution_error": step.execution_error,
                    "screen_changed": step.screen_changed,
                    "newly_verified_checkpoints": list(step.newly_verified_checkpoints),
                    "recovery_note": step.recovery_note,
                    "screenshot_path": str(step.screenshot_path) if step.screenshot_path else None,
                    "xml_snapshot_path": (
                        str(step.xml_snapshot_path) if step.xml_snapshot_path else None
                    ),
                    "usage": {
                        "prompt_tokens": step.usage.prompt_tokens,
                        "completion_tokens": step.usage.completion_tokens,
                        "total_tokens": step.usage.total_tokens,
                    },
                }
                for step in result.steps
            ],
        }

    def render_markdown(self, report: dict[str, Any]) -> str:
        """Render a structured report dictionary into a readable Markdown report."""
        metrics = report.get("metrics") or {}
        model = report.get("model") or report.get("usage") or {}
        cost = model.get("estimated_cost_usd")
        cost_str = f"${cost:.6f} USD (est.)" if isinstance(cost, (int, float)) else "N/A"

        lines: list[str] = [
            f"# AI App Testing Agent — Test Report ({report.get('status', 'UNKNOWN')})",
            "",
            "## Summary",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Run ID | `{report.get('run_id') or 'local'}` |",
            f"| Status | **{report.get('status', 'UNKNOWN')}** |",
            f"| Failure Category | `{report.get('failure_category', 'none')}` |",
            f"| Package | `{report.get('package_name', '')}` |",
            f"| Goal | {report.get('goal', '')} |",
            f"| Steps | {metrics.get('total_steps', len(report.get('steps') or []))} |",
            f"| Recoveries | {metrics.get('recovery_count', 0)} |",
            f"| Elapsed Time | {metrics.get('elapsed_seconds', 0)}s |",
            f"| Model | `{model.get('name', 'unknown')}` |",
            f"| Tokens (prompt / completion / total) | {model.get('prompt_tokens', 0)} / {model.get('completion_tokens', 0)} / {model.get('total_tokens', 0)} |",
            f"| Estimated Cost | {cost_str} |",
            "",
            f"**Outcome Summary:** {report.get('summary', '')}",
        ]

        failure_explanation = report.get("failure_explanation")
        if failure_explanation:
            lines.extend(["", "## Failure Explanation", "", failure_explanation])

        checkpoints = (report.get("plan") or {}).get("checkpoints") or []
        lines.extend(
            [
                "",
                "## Checkpoints",
                "",
                "| ID | Status | Description | Expected Texts |",
                "|---|---|---|---|",
            ]
        )
        for cp in checkpoints:
            cp_status = "PASS" if cp.get("completed") else "UNVERIFIED"
            expected = ", ".join(cp.get("expected_texts") or []) or "-"
            lines.append(f"| `{cp.get('id')}` | {cp_status} | {cp.get('description')} | {expected} |")

        verifications = report.get("verification_history") or []
        if verifications:
            lines.extend(
                [
                    "",
                    "## Verification History",
                    "",
                    "| Checkpoint | Verified | Package | Evidence |",
                    "|---|---|---|---|",
                ]
            )
            for rec in verifications:
                lines.append(
                    f"| `{rec.get('checkpoint_id')}` | {rec.get('verified')} | "
                    f"`{rec.get('screen_package')}` | {rec.get('evidence')} |"
                )

        steps = report.get("steps") or []
        lines.extend(
            [
                "",
                "## Action History & Evidence",
                "",
                "| Step | Action | Valid | Executed | Changed | Screenshot | XML Snapshot | Reason |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for step in steps:
            action = step.get("action") or {}
            action_label = action.get("action", "")
            target = (
                action.get("element_id")
                or action.get("direction")
                or action.get("key")
                or ""
            )
            if target:
                action_label = f"`{action_label}({target})`"
            else:
                action_label = f"`{action_label}`"
            shot = Path(step["screenshot_path"]).name if step.get("screenshot_path") else "-"
            xml_snap = Path(step["xml_snapshot_path"]).name if step.get("xml_snapshot_path") else "-"
            reason = str(action.get("reason", "")).replace("|", "\\|")
            lines.append(
                f"| {step.get('step_number')} | {action_label} | "
                f"{step.get('validation_passed')} | {step.get('executed')} | "
                f"{step.get('screen_changed')} | `{shot}` | `{xml_snap}` | {reason} |"
            )

        return "\n".join(lines) + "\n"

    def write_reports(
        self,
        result: TestRunResult,
        evidence: EvidenceManager,
        *,
        run_id: str | None = None,
        model_name: str = "",
    ) -> tuple[Path, Path]:
        """Write both `report.json` and `report.md` into the EvidenceManager run directory."""
        effective_run_id = run_id or evidence.run_id
        report_dict = self.build_report_dict(
            result,
            run_id=effective_run_id,
            model_name=model_name,
        )
        report_dict["artifacts"]["evidence_dir"] = str(evidence.run_dir)
        report_dict["artifacts"]["report_json_path"] = str(evidence.report_json_path)
        report_dict["artifacts"]["report_markdown_path"] = str(evidence.report_markdown_path)

        evidence.report_json_path.write_text(
            json.dumps(report_dict, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        markdown = self.render_markdown(report_dict)
        evidence.report_markdown_path.write_text(markdown, encoding="utf-8")
        return evidence.report_json_path, evidence.report_markdown_path
