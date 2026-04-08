"""
ProctorAI OpenEnv — Main Environment
Implements the OpenEnv interface: step() / reset() / state().
"""
from __future__ import annotations
import uuid
from typing import Any, Dict, List, Optional

from environment.models import (
    Action, ActionType, EpisodeState, Event, EventType,
    Flag, FlagSeverity, Observation, Reward, StepResult, Verdict,
)
from environment.session_generator import generate_session
from environment.reward import compute_step_reward, compute_terminal_reward


class ProctorEnv:
    """
    OpenEnv-compliant environment simulating AI exam proctoring.

    The agent receives a stream of exam-session events and must:
      1. Flag suspicious events at the right severity.
      2. Avoid false positives on benign/decoy events.
      3. Issue a final verdict (PASS / FAIL / REVIEW) when done.

    Usage
    -----
    env = ProctorEnv(task_id="task_easy")
    obs = env.reset()
    while not obs.done:
        action = agent.decide(obs)
        result = env.step(action)
        obs = result.observation
    """

    EVENTS_PER_STEP = 1  # deliver one event per step

    def __init__(self, task_id: str = "task_easy", seed: Optional[int] = None):
        self.task_id = task_id
        self.seed    = seed
        self._state: Optional[EpisodeState] = None
        self._event_queue: List[Event] = []

    # ─────────────────────────────────────────────────────────────
    #  reset() → Observation
    # ─────────────────────────────────────────────────────────────

    def reset(self) -> Observation:
        """Start a new episode. Returns the first observation."""
        session_id = str(uuid.uuid4())[:12]
        events, ground_truth, duration = generate_session(self.task_id)

        self._event_queue = list(events)
        self._state = EpisodeState(
            session_id=session_id,
            task_id=self.task_id,
            elapsed_seconds=0,
            all_events=[],
            issued_flags=[],
            current_risk=0.0,
            verdict=None,
            total_reward=0.0,
            step_count=0,
            done=False,
            ground_truth=ground_truth,
        )
        self._duration = duration
        return self._build_observation(new_events=[])

    # ─────────────────────────────────────────────────────────────
    #  step(action) → StepResult
    # ─────────────────────────────────────────────────────────────

    def step(self, action: Action) -> StepResult:
        """
        Advance the environment by one step.

        Parameters
        ----------
        action : Action
            The agent's decision for this timestep.

        Returns
        -------
        StepResult with (observation, reward, done, info).
        """
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        if self._state.done:
            raise RuntimeError("Episode is done. Call reset() to start a new one.")

        s = self._state
        s.step_count += 1

        # ── Deliver next event ──────────────────────────────────
        new_events: List[Event] = []
        if self._event_queue:
            evt = self._event_queue.pop(0)
            s.all_events.append(evt)
            s.elapsed_seconds = evt.timestamp
            new_events.append(evt)

        # ── Process action ──────────────────────────────────────
        info: Dict[str, Any] = {}

        if action.action_type in (ActionType.FLAG_LOW, ActionType.FLAG_MEDIUM,
                                  ActionType.FLAG_HIGH):
            flag = self._issue_flag(action, s)
            if flag:
                info["flag_issued"] = flag.flag_id
            else:
                info["flag_error"] = "event_id not found"

        elif action.action_type == ActionType.CLEAR_FLAG:
            cleared = self._clear_flag(action.target_event_id, s)
            info["flag_cleared"] = cleared

        elif action.action_type == ActionType.END_SESSION:
            s.verdict = action.verdict
            s.done    = True

        # ── Update risk score ───────────────────────────────────
        s.current_risk = self._compute_risk(s)

        # ── Check natural end-of-session ────────────────────────
        if not self._event_queue and not s.done:
            # Force the agent to end if no more events
            s.done = True
            if s.verdict is None:
                s.verdict = Verdict.REVIEW  # default: mark for human review

        # ── Compute reward ──────────────────────────────────────
        if s.done:
            reward = compute_terminal_reward(action, s)
        else:
            reward = compute_step_reward(action, new_events, s)

        s.total_reward += reward.value

        obs = self._build_observation(new_events=new_events)
        obs.done = s.done
        return StepResult(observation=obs, reward=reward, done=s.done, info=info)

    # ─────────────────────────────────────────────────────────────
    #  state() → EpisodeState
    # ─────────────────────────────────────────────────────────────

    def state(self) -> EpisodeState:
        """Return the full internal state (for debugging / graders)."""
        if self._state is None:
            raise RuntimeError("Call reset() first.")
        return self._state.model_copy(deep=True)

    # ─────────────────────────────────────────────────────────────
    #  Internal helpers
    # ─────────────────────────────────────────────────────────────

    def _build_observation(self, new_events: List[Event]) -> Observation:
        s = self._state
        return Observation(
            session_id=s.session_id,
            elapsed_seconds=s.elapsed_seconds,
            exam_duration_seconds=self._duration,
            events=new_events,
            active_flags=list(s.issued_flags),
            risk_score=s.current_risk,
            face_count=self._face_count(s),
            gaze_off_screen=self._gaze_off(s),
            head_pose_suspicious=self._head_suspicious(s),
            tab_switches=sum(1 for e in s.all_events
                             if e.event_type == EventType.TAB_SWITCH),
            done=s.done,
        )

    def _issue_flag(self, action: Action, s: EpisodeState) -> Optional[Flag]:
        severity_map = {
            ActionType.FLAG_LOW:    FlagSeverity.LOW,
            ActionType.FLAG_MEDIUM: FlagSeverity.MEDIUM,
            ActionType.FLAG_HIGH:   FlagSeverity.HIGH,
        }
        # Verify the event exists
        known_ids = {e.event_id for e in s.all_events}
        if action.target_event_id not in known_ids:
            return None

        # Don't double-flag the same event
        already_flagged = {f.event_id for f in s.issued_flags}
        if action.target_event_id in already_flagged:
            return None

        flag = Flag(
            flag_id=str(uuid.uuid4())[:8],
            event_id=action.target_event_id,
            severity=severity_map[action.action_type],
            issued_at=s.elapsed_seconds,
        )
        s.issued_flags.append(flag)
        return flag

    def _clear_flag(self, event_id: Optional[str], s: EpisodeState) -> bool:
        before = len(s.issued_flags)
        s.issued_flags = [f for f in s.issued_flags if f.event_id != event_id]
        return len(s.issued_flags) < before

    def _compute_risk(self, s: EpisodeState) -> float:
        high_flags   = sum(1 for f in s.issued_flags if f.severity == FlagSeverity.HIGH)
        medium_flags = sum(1 for f in s.issued_flags if f.severity == FlagSeverity.MEDIUM)
        low_flags    = sum(1 for f in s.issued_flags if f.severity == FlagSeverity.LOW)
        raw = (high_flags * 0.4 + medium_flags * 0.2 + low_flags * 0.05)
        return min(1.0, raw)

    def _face_count(self, s: EpisodeState) -> int:
        recent = s.all_events[-3:] if s.all_events else []
        for e in reversed(recent):
            if e.event_type == EventType.MULTIPLE_FACES:
                return 2
            if e.event_type == EventType.FACE_MISSING:
                return 0
        return 1

    def _gaze_off(self, s: EpisodeState) -> bool:
        if not s.all_events:
            return False
        last = s.all_events[-1]
        return last.event_type == EventType.GAZE_OFF_SCREEN and last.confidence > 0.7

    def _head_suspicious(self, s: EpisodeState) -> bool:
        if not s.all_events:
            return False
        last = s.all_events[-1]
        angle = last.metadata.get("angle_deg", 0)
        return (last.event_type in (EventType.HEAD_TURN_LEFT, EventType.HEAD_TURN_RIGHT)
                and angle > 30)
