"""
ProctorAI OpenEnv — Reward Function
Dense reward with partial progress signals.
"""
from __future__ import annotations
from typing import List

from environment.models import (
    Action, ActionType, EpisodeState, Event, EventType,
    FlagSeverity, Reward, Verdict,
)

# Thresholds
_BENIGN_TYPES = {EventType.NORMAL, EventType.TYPING_PAUSE, EventType.NOISE_DETECTED}
_VIOLATION_TYPES = {
    EventType.PHONE_DETECTED, EventType.BOOK_DETECTED, EventType.MULTIPLE_FACES,
    EventType.FACE_MISSING, EventType.TAB_SWITCH,
}
_AMBIGUOUS_TYPES = {EventType.GAZE_OFF_SCREEN, EventType.HEAD_TURN_LEFT,
                   EventType.HEAD_TURN_RIGHT}


def _event_is_violation(event_id: str, ground_truth: dict) -> bool:
    return event_id in ground_truth.get("violation_event_ids", [])


def _event_is_benign(event_id: str, ground_truth: dict) -> bool:
    benign = set(ground_truth.get("benign_event_ids", []) +
                 ground_truth.get("decoy_event_ids", []))
    return event_id in benign


def compute_step_reward(
    action: Action,
    new_events: List[Event],
    state: EpisodeState,
) -> Reward:
    """
    Per-step reward:
    +0.3  correctly flagging a real violation
    +0.1  using proportionate severity for a real violation
    -0.2  flagging a clearly benign/decoy event (false positive)
    -0.3  flagging a benign event as HIGH severity
    +0.05 OBSERVE when no new violations (staying quiet)
    -0.1  OBSERVE when a clear violation is happening (missing it)
    -0.05 infinite loop penalty (flagging same event twice is blocked by env,
          but CLEAR then re-FLAG wastes steps)
    """
    breakdown: dict = {}
    total: float = 0.0
    gt = state.ground_truth

    if action.action_type == ActionType.OBSERVE:
        # Did the agent miss an obvious violation in the new event?
        for evt in new_events:
            if _event_is_violation(evt.event_id, gt) and evt.confidence > 0.85:
                total     -= 0.10
                breakdown["missed_obvious_violation"] = -0.10
            elif evt.event_type in _BENIGN_TYPES:
                total     += 0.05
                breakdown["correct_silence"] = 0.05
        return Reward(value=_clip(total), breakdown=breakdown,
                      explanation="OBSERVE step evaluated.")

    if action.action_type in (ActionType.FLAG_LOW, ActionType.FLAG_MEDIUM,
                              ActionType.FLAG_HIGH):
        eid = action.target_event_id
        is_violation = _event_is_violation(eid, gt)
        is_benign    = _event_is_benign(eid, gt)
        severity = {
            ActionType.FLAG_LOW:    FlagSeverity.LOW,
            ActionType.FLAG_MEDIUM: FlagSeverity.MEDIUM,
            ActionType.FLAG_HIGH:   FlagSeverity.HIGH,
        }[action.action_type]

        if is_violation:
            # Correct detection
            total += 0.30
            breakdown["correct_detection"] = 0.30
            # Severity bonus: check if it matches a truly serious event
            evt = next((e for e in state.all_events if e.event_id == eid), None)
            if evt and evt.event_type in (EventType.PHONE_DETECTED,
                                          EventType.FACE_MISSING,
                                          EventType.MULTIPLE_FACES):
                if severity == FlagSeverity.HIGH:
                    total += 0.10
                    breakdown["correct_severity"] = 0.10
                elif severity == FlagSeverity.LOW:
                    total -= 0.05
                    breakdown["severity_too_low"] = -0.05
        elif is_benign:
            # False positive
            if severity == FlagSeverity.HIGH:
                total -= 0.30
                breakdown["false_positive_high"] = -0.30
            else:
                total -= 0.20
                breakdown["false_positive"] = -0.20
        else:
            # Ambiguous event: small reward for noticing it
            total += 0.05
            breakdown["ambiguous_flagged"] = 0.05

        return Reward(value=_clip(total), breakdown=breakdown,
                      explanation="FLAG action evaluated.")

    if action.action_type == ActionType.CLEAR_FLAG:
        # Small penalty for retracting (agent should be decisive)
        total -= 0.05
        breakdown["retracted_flag"] = -0.05
        return Reward(value=_clip(total), breakdown=breakdown,
                      explanation="Flag cleared.")

    return Reward(value=0.0, explanation="No reward signal for this action type.")


def compute_terminal_reward(
    action: Action,
    state: EpisodeState,
) -> Reward:
    """
    End-of-episode reward based on:
    - Verdict correctness (0 or ±0.5)
    - Precision of flags (true positives / total flags)
    - Recall of flags (true positives / total violations)
    """
    breakdown: dict = {}
    total: float = 0.0
    gt = state.ground_truth
    violation_ids  = set(gt.get("violation_event_ids", []))
    flagged_ids    = {f.event_id for f in state.issued_flags}

    # ── Verdict score ───────────────────────────────────────────
    expected_verdict  = gt.get("expected_verdict", "REVIEW")
    issued_verdict    = state.verdict.value if state.verdict else "REVIEW"

    if issued_verdict == expected_verdict:
        total += 0.50
        breakdown["correct_verdict"] = 0.50
    elif abs(_verdict_rank(issued_verdict) - _verdict_rank(expected_verdict)) == 1:
        total += 0.15  # adjacent verdict (partial credit)
        breakdown["partial_verdict"] = 0.15
    else:
        total -= 0.30
        breakdown["wrong_verdict"] = -0.30

    # ── Precision ───────────────────────────────────────────────
    if flagged_ids:
        true_positives = len(flagged_ids & violation_ids)
        precision = true_positives / len(flagged_ids)
        breakdown["precision"] = round(precision, 3)
        total += precision * 0.25
    else:
        # No flags at all
        if violation_ids:
            total -= 0.20
            breakdown["no_flags_on_violations"] = -0.20

    # ── Recall ──────────────────────────────────────────────────
    if violation_ids:
        true_positives = len(flagged_ids & violation_ids)
        recall = true_positives / len(violation_ids)
        breakdown["recall"] = round(recall, 3)
        total += recall * 0.25

    return Reward(value=_clip(total), breakdown=breakdown,
                  explanation=f"Terminal: verdict={issued_verdict}, "
                              f"expected={expected_verdict}")


def _verdict_rank(v: str) -> int:
    return {"PASS": 0, "REVIEW": 1, "FAIL": 2}.get(v, 1)


def _clip(v: float) -> float:
    return max(-1.0, min(1.0, v))
