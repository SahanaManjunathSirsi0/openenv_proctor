"""
ProctorAI OpenEnv — Typed Models
Pydantic models for Observation, Action, Reward, and supporting types.
"""
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────
#  Enums
# ─────────────────────────────────────────────────────────────────

class ActionType(str, Enum):
    OBSERVE       = "OBSERVE"
    FLAG_LOW      = "FLAG_LOW"
    FLAG_MEDIUM   = "FLAG_MEDIUM"
    FLAG_HIGH     = "FLAG_HIGH"
    CLEAR_FLAG    = "CLEAR_FLAG"
    END_SESSION   = "END_SESSION"


class Verdict(str, Enum):
    PASS   = "PASS"
    FAIL   = "FAIL"
    REVIEW = "REVIEW"


class EventType(str, Enum):
    FACE_MISSING        = "FACE_MISSING"
    MULTIPLE_FACES      = "MULTIPLE_FACES"
    GAZE_OFF_SCREEN     = "GAZE_OFF_SCREEN"
    HEAD_TURN_LEFT      = "HEAD_TURN_LEFT"
    HEAD_TURN_RIGHT     = "HEAD_TURN_RIGHT"
    PHONE_DETECTED      = "PHONE_DETECTED"
    BOOK_DETECTED       = "BOOK_DETECTED"
    TAB_SWITCH          = "TAB_SWITCH"
    TYPING_PAUSE        = "TYPING_PAUSE"
    NOISE_DETECTED      = "NOISE_DETECTED"
    NORMAL              = "NORMAL"        # benign/decoy event


class RiskLevel(str, Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"


class FlagSeverity(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"


# ─────────────────────────────────────────────────────────────────
#  Supporting types
# ─────────────────────────────────────────────────────────────────

class Event(BaseModel):
    event_id:   str
    event_type: EventType
    timestamp:  int        = Field(..., description="Seconds since session start")
    confidence: float      = Field(..., ge=0.0, le=1.0)
    metadata:   Dict[str, Any] = Field(default_factory=dict)


class Flag(BaseModel):
    flag_id:    str
    event_id:   str
    severity:   FlagSeverity
    issued_at:  int        = Field(..., description="Seconds since session start")
    note:       Optional[str] = None


# ─────────────────────────────────────────────────────────────────
#  OpenEnv Core Types
# ─────────────────────────────────────────────────────────────────

class Observation(BaseModel):
    """
    What the agent sees at each timestep.
    """
    session_id:           str
    elapsed_seconds:      int
    exam_duration_seconds: int
    events:               List[Event]   = Field(default_factory=list)
    active_flags:         List[Flag]    = Field(default_factory=list)
    risk_score:           float         = Field(0.0, ge=0.0, le=1.0)
    face_count:           int           = Field(1, ge=0)
    gaze_off_screen:      bool          = False
    head_pose_suspicious: bool          = False
    tab_switches:         int           = Field(0, ge=0)
    done:                 bool          = False


class Action(BaseModel):
    """
    What the agent can do at each timestep.
    """
    action_type:     ActionType
    target_event_id: Optional[str]    = None
    verdict:         Optional[Verdict] = None

    def model_post_init(self, __context: Any) -> None:
        if self.action_type == ActionType.END_SESSION and self.verdict is None:
            raise ValueError("verdict is required when action_type is END_SESSION")
        if self.action_type in (ActionType.FLAG_LOW, ActionType.FLAG_MEDIUM,
                                ActionType.FLAG_HIGH, ActionType.CLEAR_FLAG):
            if self.target_event_id is None:
                raise ValueError(f"target_event_id required for {self.action_type}")


class Reward(BaseModel):
    """
    Reward signal returned with each step.
    """
    value:       float = Field(..., ge=-1.0, le=1.0)
    breakdown:   Dict[str, float] = Field(default_factory=dict)
    explanation: str   = ""


class StepResult(BaseModel):
    observation: Observation
    reward:      Reward
    done:        bool
    info:        Dict[str, Any] = Field(default_factory=dict)


class EpisodeState(BaseModel):
    """
    Full internal state — returned by state().
    """
    session_id:        str
    task_id:           str
    elapsed_seconds:   int
    all_events:        List[Event]
    issued_flags:      List[Flag]
    current_risk:      float
    verdict:           Optional[Verdict]
    total_reward:      float
    step_count:        int
    done:              bool
    ground_truth:      Dict[str, Any] = Field(default_factory=dict)
