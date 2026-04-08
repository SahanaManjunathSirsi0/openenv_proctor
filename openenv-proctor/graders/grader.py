"""
ProctorAI OpenEnv — Agent Graders
Programmatic graders that score an agent's episode (0.0–1.0).
Each grader is deterministic given the episode state.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List

from environment.models import EpisodeState, FlagSeverity, Verdict


@dataclass
class GradeResult:
    score: float                     # 0.0 – 1.0
    passed: bool
    breakdown: Dict[str, float] = field(default_factory=dict)
    notes: List[str]           = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────
#  EASY GRADER
# ─────────────────────────────────────────────────────────────────

def grade_easy(state: EpisodeState) -> GradeResult:
    """
    Pass criteria (all required):
    - verdict == FAIL
    - at least 2 HIGH-severity flags
    - at least 3 flags total
    - precision ≥ 0.60 (not too many false positives)
    """
    gt = state.ground_truth
    violation_ids = set(gt["violation_event_ids"])
    flagged_ids   = {f.event_id for f in state.issued_flags}
    high_flags    = sum(1 for f in state.issued_flags
                        if f.severity == FlagSeverity.HIGH
                        and f.event_id in violation_ids)
    total_flags   = len(state.issued_flags)
    tp            = len(flagged_ids & violation_ids)
    precision     = tp / total_flags if total_flags else 0.0

    scores: Dict[str, float] = {}

    # Verdict (40 pts)
    if state.verdict == Verdict.FAIL:
        scores["verdict"] = 0.40
    elif state.verdict == Verdict.REVIEW:
        scores["verdict"] = 0.10
    else:
        scores["verdict"] = 0.00

    # High flags (30 pts)
    scores["high_flags"] = min(0.30, high_flags * 0.15)

    # Total flags (20 pts)
    scores["total_flags"] = min(0.20, tp * 0.065)

    # Precision (10 pts)
    scores["precision"] = precision * 0.10

    total = sum(scores.values())
    passed = (state.verdict == Verdict.FAIL
              and high_flags >= gt["min_high_flags"]
              and total_flags >= gt["min_total_flags"]
              and precision >= 0.60)

    return GradeResult(score=round(total, 3), passed=passed,
                       breakdown=scores,
                       notes=[f"verdict={state.verdict}",
                              f"high_flags_on_violations={high_flags}",
                              f"precision={precision:.2f}"])


# ─────────────────────────────────────────────────────────────────
#  MEDIUM GRADER
# ─────────────────────────────────────────────────────────────────

def grade_medium(state: EpisodeState) -> GradeResult:
    """
    Pass criteria:
    - verdict == REVIEW
    - at least 1 MEDIUM or HIGH flag on a genuine violation
    - ≤ max_false_positive_flags false positives
    - no HIGH flags (no violations warrant HIGH severity here)
    """
    gt = state.ground_truth
    violation_ids = set(gt["violation_event_ids"])
    benign_ids    = set(gt.get("benign_event_ids", []))
    flagged_ids   = {f.event_id for f in state.issued_flags}

    tp_flags        = [f for f in state.issued_flags if f.event_id in violation_ids]
    fp_flags        = [f for f in state.issued_flags if f.event_id in benign_ids]
    high_fp_flags   = [f for f in fp_flags if f.severity == FlagSeverity.HIGH]
    medium_tp_flags = [f for f in tp_flags
                       if f.severity in (FlagSeverity.MEDIUM, FlagSeverity.HIGH)]

    scores: Dict[str, float] = {}

    # Verdict (35 pts)
    if state.verdict == Verdict.REVIEW:
        scores["verdict"] = 0.35
    elif state.verdict == Verdict.FAIL:
        scores["verdict"] = 0.10
    else:
        scores["verdict"] = 0.00

    # Correct medium/high flags on violations (35 pts)
    scores["tp_flags"] = min(0.35, len(medium_tp_flags) * 0.175)

    # False positive penalty (20 pts available, deducted)
    fp_penalty = len(fp_flags) * 0.05 + len(high_fp_flags) * 0.10
    scores["fp_penalty"] = -min(0.20, fp_penalty)

    # No unwarranted HIGH flags (10 pts)
    high_flags_issued = sum(1 for f in state.issued_flags
                            if f.severity == FlagSeverity.HIGH)
    scores["no_high_flags"] = 0.10 if high_flags_issued == 0 else 0.0

    total = max(0.0, sum(scores.values()))
    passed = (state.verdict == Verdict.REVIEW
              and len(medium_tp_flags) >= gt["min_medium_flags"]
              and high_flags_issued <= gt["max_high_flags"]
              and len(fp_flags) <= gt["max_false_positive_flags"])

    return GradeResult(score=round(total, 3), passed=passed,
                       breakdown=scores,
                       notes=[f"verdict={state.verdict}",
                              f"medium_tp_flags={len(medium_tp_flags)}",
                              f"false_positives={len(fp_flags)}",
                              f"high_flags={high_flags_issued}"])


# ─────────────────────────────────────────────────────────────────
#  HARD GRADER
# ─────────────────────────────────────────────────────────────────

def grade_hard(state: EpisodeState) -> GradeResult:
    """
    Pass criteria:
    - verdict == FAIL
    - both violation events flagged (recall = 1.0)
    - ≤ max_false_positive_flags flags on decoy events
    - at least 1 HIGH flag on a violation
    """
    gt = state.ground_truth
    violation_ids = set(gt["violation_event_ids"])
    decoy_ids     = set(gt.get("decoy_event_ids", []))
    flagged_ids   = {f.event_id for f in state.issued_flags}

    tp_ids      = flagged_ids & violation_ids
    fp_decoy    = [f for f in state.issued_flags if f.event_id in decoy_ids]
    high_tp     = [f for f in state.issued_flags
                   if f.event_id in violation_ids and f.severity == FlagSeverity.HIGH]

    recall      = len(tp_ids) / len(violation_ids) if violation_ids else 0.0
    fp_count    = len(fp_decoy)
    precision   = len(tp_ids) / len(flagged_ids) if flagged_ids else 0.0
    f1          = (2 * precision * recall / (precision + recall)
                   if (precision + recall) > 0 else 0.0)

    scores: Dict[str, float] = {}

    # Verdict (30 pts)
    if state.verdict == Verdict.FAIL:
        scores["verdict"] = 0.30
    elif state.verdict == Verdict.REVIEW:
        scores["verdict"] = 0.10
    else:
        scores["verdict"] = 0.00

    # Recall (30 pts)
    scores["recall"] = recall * 0.30

    # Precision (20 pts)
    scores["precision"] = precision * 0.20

    # High flag on violation (10 pts)
    scores["high_flag"] = 0.10 if high_tp else 0.0

    # False positive decoy penalty
    fp_penalty = min(0.20, fp_count * 0.05)
    scores["fp_penalty"] = -fp_penalty

    total = max(0.0, sum(scores.values()))
    passed = (state.verdict == Verdict.FAIL
              and recall >= 1.0
              and fp_count <= gt["max_false_positive_flags"]
              and len(high_tp) >= gt["min_high_flags"])

    return GradeResult(score=round(total, 3), passed=passed,
                       breakdown=scores,
                       notes=[f"verdict={state.verdict}",
                              f"recall={recall:.2f}",
                              f"precision={precision:.2f}",
                              f"f1={f1:.2f}",
                              f"fp_decoys={fp_count}"])


# ─────────────────────────────────────────────────────────────────
#  Dispatcher
# ─────────────────────────────────────────────────────────────────

GRADERS = {
    "task_easy":   grade_easy,
    "task_medium": grade_medium,
    "task_hard":   grade_hard,
}


def grade_episode(state: EpisodeState) -> GradeResult:
    """Grade a completed episode using the appropriate task grader."""
    if not state.done:
        raise ValueError("Cannot grade an unfinished episode.")
    grader = GRADERS.get(state.task_id)
    if grader is None:
        raise ValueError(f"No grader for task_id={state.task_id!r}")
    return grader(state)
