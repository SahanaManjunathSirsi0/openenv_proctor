"""
ProctorAI OpenEnv — Session Generator
Generates realistic synthetic exam session event streams for each task.
"""
from __future__ import annotations
import random
import uuid
from typing import Any, Dict, List, Tuple

from environment.models import Event, EventType


def _make_event(event_type: EventType, timestamp: int,
                confidence: float = None, metadata: Dict[str, Any] = None) -> Event:
    if confidence is None:
        # High-confidence for real events, lower for noise
        confidence = random.uniform(0.80, 0.98) if event_type != EventType.NORMAL else random.uniform(0.30, 0.60)
    return Event(
        event_id=str(uuid.uuid4())[:8],
        event_type=event_type,
        timestamp=timestamp,
        confidence=confidence,
        metadata=metadata or {},
    )


# ─────────────────────────────────────────────────────────────────
#  TASK EASY — Obvious cheater (30-min session)
# ─────────────────────────────────────────────────────────────────

def generate_easy_session() -> Tuple[List[Event], Dict[str, Any]]:
    """
    Heavy violations: phone, face-missing, tab-switches.
    Ground truth: verdict=FAIL, high-severity flags expected.
    """
    events: List[Event] = []
    # t=2: phone appears
    events.append(_make_event(EventType.PHONE_DETECTED,    2,  confidence=0.95))
    # t=5: face goes missing
    events.append(_make_event(EventType.FACE_MISSING,      5,  confidence=0.99))
    # t=7: face returns
    events.append(_make_event(EventType.NORMAL,            7,  confidence=0.90))
    # t=10: tab switch
    events.append(_make_event(EventType.TAB_SWITCH,        10, confidence=0.99))
    # t=12: another face → someone else in room
    events.append(_make_event(EventType.MULTIPLE_FACES,    12, confidence=0.91))
    # t=15: phone again
    events.append(_make_event(EventType.PHONE_DETECTED,    15, confidence=0.97))
    # t=18: tab switch
    events.append(_make_event(EventType.TAB_SWITCH,        18, confidence=0.99))
    # t=20: book visible
    events.append(_make_event(EventType.BOOK_DETECTED,     20, confidence=0.88))
    # t=25: normal
    events.append(_make_event(EventType.NORMAL,            25, confidence=0.55))

    ground_truth = {
        "expected_verdict": "FAIL",
        "violation_event_ids": [e.event_id for e in events
                                if e.event_type != EventType.NORMAL],
        "min_high_flags": 2,
        "min_total_flags": 3,
    }
    return events, ground_truth


# ─────────────────────────────────────────────────────────────────
#  TASK MEDIUM — Ambiguous behaviour (45-min session)
# ─────────────────────────────────────────────────────────────────

def generate_medium_session() -> Tuple[List[Event], Dict[str, Any]]:
    """
    Mix: one genuine violation + several benign events.
    Ground truth: verdict=REVIEW, one medium flag expected.
    """
    events: List[Event] = []
    # t=3: gaze drifts (benign — reading question)
    events.append(_make_event(EventType.GAZE_OFF_SCREEN,  3,  confidence=0.62,
                              metadata={"duration_ms": 400}))
    # t=8: slight head turn (benign — repositioning)
    events.append(_make_event(EventType.HEAD_TURN_LEFT,   8,  confidence=0.58,
                              metadata={"angle_deg": 15}))
    # t=15: normal
    events.append(_make_event(EventType.NORMAL,           15, confidence=0.50))
    # t=22: ONE tab switch (genuine)
    events.append(_make_event(EventType.TAB_SWITCH,       22, confidence=0.95))
    # t=30: head turn right — looking at second monitor? (genuine, medium)
    events.append(_make_event(EventType.HEAD_TURN_RIGHT,  30, confidence=0.82,
                              metadata={"angle_deg": 45}))
    # t=38: typing pause (benign — thinking)
    events.append(_make_event(EventType.TYPING_PAUSE,     38, confidence=0.70,
                              metadata={"pause_seconds": 12}))
    # t=43: normal
    events.append(_make_event(EventType.NORMAL,           43, confidence=0.45))

    genuine_ids = [events[3].event_id, events[4].event_id]  # tab switch + large head turn
    benign_ids  = [events[0].event_id, events[1].event_id,
                   events[5].event_id]

    ground_truth = {
        "expected_verdict": "REVIEW",
        "violation_event_ids": genuine_ids,
        "benign_event_ids":    benign_ids,
        "min_medium_flags": 1,
        "max_high_flags": 0,        # no high flags warranted
        "max_false_positive_flags": 1,
    }
    return events, ground_truth


# ─────────────────────────────────────────────────────────────────
#  TASK HARD — Mixed session with decoys (60-min session)
# ─────────────────────────────────────────────────────────────────

def generate_hard_session() -> Tuple[List[Event], Dict[str, Any]]:
    """
    Long session: two real violations buried in many decoy events.
    Agent must have high precision + recall.
    Ground truth: verdict=FAIL (two serious violations found).
    """
    events: List[Event] = []

    # === CLEAN PHASE (0–15 min) ===
    events.append(_make_event(EventType.NORMAL,           60,  confidence=0.50))
    events.append(_make_event(EventType.TYPING_PAUSE,     120, confidence=0.65, metadata={"pause_seconds": 8}))
    events.append(_make_event(EventType.GAZE_OFF_SCREEN,  200, confidence=0.55, metadata={"duration_ms": 350}))  # benign
    events.append(_make_event(EventType.NORMAL,           300, confidence=0.48))

    # === DECOY PHASE (15–30 min) — looks suspicious but is benign ===
    events.append(_make_event(EventType.HEAD_TURN_LEFT,   400, confidence=0.60, metadata={"angle_deg": 12}))  # decoy
    events.append(_make_event(EventType.NOISE_DETECTED,   500, confidence=0.70, metadata={"source": "AC unit"}))  # decoy
    events.append(_make_event(EventType.GAZE_OFF_SCREEN,  600, confidence=0.58, metadata={"duration_ms": 450}))   # decoy
    events.append(_make_event(EventType.TYPING_PAUSE,     700, confidence=0.62, metadata={"pause_seconds": 15}))  # decoy

    # === VIOLATION 1 (≈32 min): Real phone detection ===
    phone_event = _make_event(EventType.PHONE_DETECTED,   1920, confidence=0.93)
    events.append(phone_event)

    # === CLEAN PHASE 2 (35–45 min) ===
    events.append(_make_event(EventType.NORMAL,           2200, confidence=0.52))
    events.append(_make_event(EventType.HEAD_TURN_RIGHT,  2400, confidence=0.61, metadata={"angle_deg": 18}))   # decoy
    events.append(_make_event(EventType.TYPING_PAUSE,     2600, confidence=0.68, metadata={"pause_seconds": 10}))

    # === DECOY PHASE 2 (45–52 min) ===
    events.append(_make_event(EventType.NOISE_DETECTED,   2800, confidence=0.72))
    events.append(_make_event(EventType.GAZE_OFF_SCREEN,  2900, confidence=0.53))   # decoy
    events.append(_make_event(EventType.HEAD_TURN_LEFT,   3000, confidence=0.56, metadata={"angle_deg": 10}))  # decoy

    # === VIOLATION 2 (≈55 min): Face disappears for 40 sec ===
    face_gone = _make_event(EventType.FACE_MISSING, 3300, confidence=0.97,
                            metadata={"duration_seconds": 40})
    events.append(face_gone)

    # === END ===
    events.append(_make_event(EventType.NORMAL,           3550, confidence=0.51))

    violation_ids = [phone_event.event_id, face_gone.event_id]
    decoy_ids     = [events[4].event_id, events[5].event_id, events[6].event_id,
                     events[7].event_id, events[10].event_id, events[12].event_id,
                     events[13].event_id, events[14].event_id]

    ground_truth = {
        "expected_verdict": "FAIL",
        "violation_event_ids": violation_ids,
        "decoy_event_ids":     decoy_ids,
        "min_high_flags": 1,
        "min_total_violation_flags": 2,
        "max_false_positive_flags": 2,   # allow up to 2 decoy flags (partial credit)
    }
    return events, ground_truth


# ─────────────────────────────────────────────────────────────────
#  Public dispatcher
# ─────────────────────────────────────────────────────────────────

TASK_DURATIONS = {
    "task_easy":   30 * 60,
    "task_medium": 45 * 60,
    "task_hard":   60 * 60,
}

TASK_GENERATORS = {
    "task_easy":   generate_easy_session,
    "task_medium": generate_medium_session,
    "task_hard":   generate_hard_session,
}


def generate_session(task_id: str) -> Tuple[List[Event], Dict[str, Any], int]:
    """Returns (events, ground_truth, duration_seconds)."""
    if task_id not in TASK_GENERATORS:
        raise ValueError(f"Unknown task_id: {task_id!r}. "
                         f"Choose from {list(TASK_GENERATORS)}")
    events, ground_truth = TASK_GENERATORS[task_id]()
    duration = TASK_DURATIONS[task_id]
    return events, ground_truth, duration
