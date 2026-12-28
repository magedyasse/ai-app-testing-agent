"""Independent checkpoint verification and failure categorization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.agent.schemas import Checkpoint, TestPlan
from app.android.observer import ScreenState

FailureCategory = Literal[
    "none",
    "app_crash",
    "app_failure",
    "agent_loop",
    "agent_stuck",
    "validation_failure",
    "environment_error",
    "timeout",
    "max_steps",
    "inconclusive_verification",
    "cancelled",
]


@dataclass(frozen=True)
class VerificationRecord:
    """Inspectable evidence record for a single checkpoint verification attempt."""

    checkpoint_id: str
    verified: bool
    evidence: str
    screen_hash: str
    screen_package: str


_INPUT_STEP_KEYWORDS = ("type ", "enter ", "input ", "fill ", "search box", "search field", "search bar")
_NEGATIVE_RESULT_PHRASES = (
    "no results",
    "no matches",
    "nothing found",
    "not found",
    "couldn't find",
    "could not find",
    "0 results",
    "no items",
    "doesn't exist",
    "does not exist",
)


def _is_negative_result_text(visible_lower: str, needle_lower: str) -> bool:
    """Return True if `visible_lower` is an empty/not-found message echoing `needle_lower`."""
    for phrase in _NEGATIVE_RESULT_PHRASES:
        if phrase in visible_lower and phrase not in needle_lower:
            return True
    return False


def _is_input_typing_checkpoint(checkpoint: Checkpoint) -> bool:
    """Return True if a checkpoint specifically verifies typing into an input field."""
    desc = checkpoint.description.lower()
    # If the checkpoint also asks to verify results/toggle/open/enable, require non-input proof!
    outcome_keywords = ("result", "toggle", "enable", "disable", "open", "locate", "appear", "exist")
    if any(word in desc for word in outcome_keywords):
        return False
    return any(word in desc for word in _INPUT_STEP_KEYWORDS)


class Verifier:
    """Independently verifies checkpoints against observed Android ScreenState."""

    def verify_checkpoint(
        self,
        checkpoint: Checkpoint,
        screen: ScreenState,
    ) -> VerificationRecord:
        """Check whether observable UI evidence satisfies `checkpoint`."""
        if not checkpoint.expected_texts and not checkpoint.expected_package:
            return VerificationRecord(
                checkpoint_id=checkpoint.id,
                verified=False,
                evidence="Checkpoint has no observable expected_texts or expected_package criteria.",
                screen_hash=screen.screen_hash,
                screen_package=screen.package_name,
            )

        if checkpoint.expected_package and screen.package_name != checkpoint.expected_package:
            return VerificationRecord(
                checkpoint_id=checkpoint.id,
                verified=False,
                evidence=(
                    f"Expected package '{checkpoint.expected_package}', "
                    f"observed '{screen.package_name or 'unknown'}'."
                ),
                screen_hash=screen.screen_hash,
                screen_package=screen.package_name,
            )

        matched_text: str | None = None
        if checkpoint.expected_texts:
            # Prevent false passes where typed search text inside an EditText satisfies a result/toggle checkpoint.
            allow_editable = _is_input_typing_checkpoint(checkpoint)
            candidate_texts = screen.visible_texts if allow_editable else screen.non_input_texts
            for expected in checkpoint.expected_texts:
                needle = expected.strip().lower()
                if not needle:
                    continue
                for visible in candidate_texts:
                    visible_lower = visible.lower()
                    if needle in visible_lower and not _is_negative_result_text(visible_lower, needle):
                        matched_text = visible
                        break
                if matched_text is not None:
                    break

            if matched_text is None:
                scope = "any visible text" if allow_editable else "non-input UI elements"
                return VerificationRecord(
                    checkpoint_id=checkpoint.id,
                    verified=False,
                    evidence=(
                        f"None of expected_texts {checkpoint.expected_texts} "
                        f"were found in {scope} (package='{screen.package_name or 'unknown'}')."
                    ),
                    screen_hash=screen.screen_hash,
                    screen_package=screen.package_name,
                )

        evidence_parts: list[str] = []
        if checkpoint.expected_package:
            evidence_parts.append(f"package='{screen.package_name}'")
        if matched_text is not None:
            evidence_parts.append(f"matched_text={matched_text!r}")

        return VerificationRecord(
            checkpoint_id=checkpoint.id,
            verified=True,
            evidence="Verified via " + ", ".join(evidence_parts),
            screen_hash=screen.screen_hash,
            screen_package=screen.package_name,
        )

    def verify_plan(
        self,
        plan: TestPlan,
        screen: ScreenState,
    ) -> tuple[list[str], list[VerificationRecord]]:
        """Verify incomplete checkpoints in order and return newly verified IDs + records."""
        newly_verified: list[str] = []
        records: list[VerificationRecord] = []

        for cp in plan.checkpoints:
            if cp.completed:
                continue
            record = self.verify_checkpoint(cp, screen)
            records.append(record)
            if record.verified:
                cp.completed = True
                newly_verified.append(cp.id)
            else:
                # Enforce ordered checkpoint verification.
                break

        return newly_verified, records
