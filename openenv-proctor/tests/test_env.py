"""
ProctorAI OpenEnv — Test Suite
Tests for environment correctness, model validation, and grader accuracy.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from environment import (
    ProctorEnv, Action, ActionType, Observation, Verdict,
    EpisodeState, EventType, FlagSeverity,
)
from environment.models import Flag, StepResult, Reward
from graders.grader import grade_episode, grade_easy, grade_medium, grade_hard


# ─────────────────────────────────────────────────────────────────
#  Fixtures
# ─────────────────────────────────────────────────────────────────

@pytest.fixture
def easy_env():
    env = ProctorEnv(task_id="task_easy")
    env.reset()
    return env

@pytest.fixture
def medium_env():
    env = ProctorEnv(task_id="task_medium")
    env.reset()
    return env

@pytest.fixture
def hard_env():
    env = ProctorEnv(task_id="task_hard")
    env.reset()
    return env


# ─────────────────────────────────────────────────────────────────
#  reset()
# ─────────────────────────────────────────────────────────────────

def test_reset_returns_observation():
    env = ProctorEnv(task_id="task_easy")
    obs = env.reset()
    assert isinstance(obs, Observation)
    assert obs.session_id
    assert obs.elapsed_seconds == 0
    assert obs.done is False

def test_reset_clears_previous_state():
    env = ProctorEnv(task_id="task_easy")
    env.reset()
    # step a few times
    for _ in range(3):
        env.step(Action(action_type=ActionType.OBSERVE))
    # reset again
    obs = env.reset()
    assert obs.elapsed_seconds == 0
    state = env.state()
    assert state.step_count == 0
    assert state.total_reward == 0.0
    assert state.issued_flags == []


# ─────────────────────────────────────────────────────────────────
#  state()
# ─────────────────────────────────────────────────────────────────

def test_state_returns_episode_state(easy_env):
    s = easy_env.state()
    assert isinstance(s, EpisodeState)
    assert s.task_id == "task_easy"
    assert s.done is False

def test_state_before_reset_raises():
    env = ProctorEnv(task_id="task_easy")
    with pytest.raises(RuntimeError):
        env.state()


# ─────────────────────────────────────────────────────────────────
#  step()
# ─────────────────────────────────────────────────────────────────

def test_step_before_reset_raises():
    env = ProctorEnv(task_id="task_easy")
    with pytest.raises(RuntimeError):
        env.step(Action(action_type=ActionType.OBSERVE))

def test_step_returns_step_result(easy_env):
    result = easy_env.step(Action(action_type=ActionType.OBSERVE))
    assert isinstance(result, StepResult)
    assert isinstance(result.observation, Observation)
    assert isinstance(result.reward, Reward)
    assert isinstance(result.done, bool)

def test_step_after_done_raises(easy_env):
    # Run to completion
    obs = easy_env.state()
    for _ in range(50):
        result = easy_env.step(Action(action_type=ActionType.OBSERVE))
        if result.done:
            break
    with pytest.raises(RuntimeError):
        easy_env.step(Action(action_type=ActionType.OBSERVE))

def test_reward_bounded(easy_env):
    for _ in range(5):
        result = easy_env.step(Action(action_type=ActionType.OBSERVE))
        assert -1.0 <= result.reward.value <= 1.0
        if result.done:
            break


# ─────────────────────────────────────────────────────────────────
#  Action validation
# ─────────────────────────────────────────────────────────────────

def test_action_end_session_requires_verdict():
    with pytest.raises(Exception):
        Action(action_type=ActionType.END_SESSION)  # no verdict

def test_action_flag_requires_event_id():
    with pytest.raises(Exception):
        Action(action_type=ActionType.FLAG_HIGH)  # no target_event_id

def test_action_observe_needs_no_extras():
    a = Action(action_type=ActionType.OBSERVE)
    assert a.target_event_id is None
    assert a.verdict is None


# ─────────────────────────────────────────────────────────────────
#  Flag mechanics
# ─────────────────────────────────────────────────────────────────

def test_flag_known_event(easy_env):
    # Step once to get an event
    result = easy_env.step(Action(action_type=ActionType.OBSERVE))
    obs    = result.observation
    assert obs.events, "Expected at least one event"
    evt = obs.events[0]
    # Flag it
    action = Action(action_type=ActionType.FLAG_HIGH, target_event_id=evt.event_id)
    result2 = easy_env.step(action)
    assert "flag_issued" in result2.info

def test_flag_unknown_event_returns_error(easy_env):
    action = Action(action_type=ActionType.FLAG_HIGH, target_event_id="nonexistent")
    result = easy_env.step(action)
    assert "flag_error" in result.info

def test_double_flag_blocked(easy_env):
    result = easy_env.step(Action(action_type=ActionType.OBSERVE))
    evt = result.observation.events[0]
    action = Action(action_type=ActionType.FLAG_HIGH, target_event_id=evt.event_id)
    easy_env.step(action)
    # Try to flag same event again — env blocks it
    result2 = easy_env.step(action)
    # Either blocked silently or flag_error present
    state = easy_env.state()
    flagged_ids = [f.event_id for f in state.issued_flags]
    assert flagged_ids.count(evt.event_id) <= 1

def test_clear_flag(easy_env):
    result = easy_env.step(Action(action_type=ActionType.OBSERVE))
    evt = result.observation.events[0]
    easy_env.step(Action(action_type=ActionType.FLAG_MEDIUM, target_event_id=evt.event_id))
    clear = easy_env.step(Action(action_type=ActionType.CLEAR_FLAG,
                                 target_event_id=evt.event_id))
    assert clear.info.get("flag_cleared") is True
    state = easy_env.state()
    assert all(f.event_id != evt.event_id for f in state.issued_flags)


# ─────────────────────────────────────────────────────────────────
#  End-to-end episode
# ─────────────────────────────────────────────────────────────────

def _run_full_episode(task_id: str, strategy="observe_all") -> EpisodeState:
    """Run a complete episode with a simple strategy."""
    env = ProctorEnv(task_id=task_id)
    obs = env.reset()

    for _ in range(100):  # safety limit
        if obs.done:
            break
        if strategy == "observe_all":
            action = Action(action_type=ActionType.OBSERVE)
        elif strategy == "flag_everything":
            if obs.events:
                evt = obs.events[0]
                action = Action(action_type=ActionType.FLAG_HIGH,
                                target_event_id=evt.event_id)
            else:
                action = Action(action_type=ActionType.OBSERVE)
        else:
            action = Action(action_type=ActionType.OBSERVE)

        result = env.step(action)
        obs = result.observation

    # End session if still running
    if not obs.done:
        env.step(Action(action_type=ActionType.END_SESSION, verdict=Verdict.REVIEW))

    return env.state()


def test_easy_episode_completes():
    state = _run_full_episode("task_easy")
    assert state.done is True

def test_medium_episode_completes():
    state = _run_full_episode("task_medium")
    assert state.done is True

def test_hard_episode_completes():
    state = _run_full_episode("task_hard")
    assert state.done is True

def test_observe_all_gets_nonzero_score():
    # Even a passive observer gets a non-negative score on easy task
    state = _run_full_episode("task_easy", strategy="observe_all")
    grade = grade_episode(state)
    assert 0.0 <= grade.score <= 1.0


# ─────────────────────────────────────────────────────────────────
#  Grader unit tests
# ─────────────────────────────────────────────────────────────────

def _make_state_for_grader(task_id: str, verdict: Verdict,
                            flag_violation_ids=None, flag_benign_ids=None,
                            flag_severity=FlagSeverity.HIGH,
                            _gt_override=None, _events_override=None) -> EpisodeState:
    """Create a synthetic finished state for grader testing.
    
    When flag_violation_ids / flag_benign_ids are provided as plain lists they
    must already contain real event_ids from the generated session.  Use the
    _gt_override / _events_override params to pass those in from the same
    generate_session() call.
    """
    from environment.session_generator import generate_session
    from environment.models import Flag
    import uuid

    if _events_override is not None and _gt_override is not None:
        events, ground_truth, duration = _events_override, _gt_override, 3600
    else:
        events, ground_truth, duration = generate_session(task_id)

    flags = []
    for eid in (flag_violation_ids or []):
        flags.append(Flag(flag_id=str(uuid.uuid4())[:8], event_id=eid,
                          severity=flag_severity, issued_at=10))
    for eid in (flag_benign_ids or []):
        flags.append(Flag(flag_id=str(uuid.uuid4())[:8], event_id=eid,
                          severity=FlagSeverity.LOW, issued_at=20))
    return EpisodeState(
        session_id="test", task_id=task_id,
        elapsed_seconds=duration, all_events=events,
        issued_flags=flags, current_risk=0.5, verdict=verdict,
        total_reward=0.0, step_count=10, done=True,
        ground_truth=ground_truth,
    )


def test_easy_grader_perfect_score():
    from environment.session_generator import generate_session
    events, gt, duration = generate_session("task_easy")
    state = _make_state_for_grader("task_easy", Verdict.FAIL,
                                   flag_violation_ids=gt["violation_event_ids"],
                                   _gt_override=gt, _events_override=events)
    result = grade_easy(state)
    assert result.score >= 0.80
    assert result.passed is True

def test_easy_grader_wrong_verdict():
    from environment.session_generator import generate_session
    events, gt, duration = generate_session("task_easy")
    state = _make_state_for_grader("task_easy", Verdict.PASS,
                                   _gt_override=gt, _events_override=events)
    result = grade_easy(state)
    assert result.passed is False
    assert result.score < 0.50

def test_medium_grader_pass():
    from environment.session_generator import generate_session
    events, gt, duration = generate_session("task_medium")
    state = _make_state_for_grader("task_medium", Verdict.REVIEW,
                                   flag_violation_ids=gt["violation_event_ids"],
                                   flag_severity=FlagSeverity.MEDIUM,
                                   _gt_override=gt, _events_override=events)
    result = grade_medium(state)
    assert result.passed is True
    assert result.score >= 0.50

def test_hard_grader_perfect():
    from environment.session_generator import generate_session
    events, gt, duration = generate_session("task_hard")
    state = _make_state_for_grader("task_hard", Verdict.FAIL,
                                   flag_violation_ids=gt["violation_event_ids"],
                                   _gt_override=gt, _events_override=events)
    result = grade_hard(state)
    assert result.score >= 0.80
    assert result.passed is True

def test_grader_score_bounded():
    from environment.session_generator import generate_session
    for task_id, verdict in [("task_easy", Verdict.FAIL),
                              ("task_medium", Verdict.REVIEW),
                              ("task_hard", Verdict.FAIL)]:
        events, gt, duration = generate_session(task_id)
        state = _make_state_for_grader(task_id, verdict,
                                       _gt_override=gt, _events_override=events)
        from graders.grader import grade_episode
        result = grade_episode(state)
        assert 0.0 <= result.score <= 1.0, f"Score out of range for {task_id}"

def test_grader_raises_if_not_done():
    env = ProctorEnv(task_id="task_easy")
    env.reset()
    with pytest.raises(ValueError):
        grade_episode(env.state())


# ─────────────────────────────────────────────────────────────────
#  All 3 tasks — smoke test
# ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("task_id", ["task_easy", "task_medium", "task_hard"])
def test_all_tasks_smoke(task_id):
    env = ProctorEnv(task_id=task_id)
    obs = env.reset()
    assert obs.exam_duration_seconds > 0
    steps = 0
    while not obs.done and steps < 60:
        result = env.step(Action(action_type=ActionType.OBSERVE))
        obs = result.observation
        steps += 1
    if not obs.done:
        env.step(Action(action_type=ActionType.END_SESSION, verdict=Verdict.REVIEW))
    state = env.state()
    grade = grade_episode(state)
    assert 0.0 <= grade.score <= 1.0
