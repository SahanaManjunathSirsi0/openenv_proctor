#!/usr/bin/env python3
"""
ProctorAI OpenEnv — Baseline Inference Script
Runs an LLM agent (via OpenAI-compatible API) against all 3 tasks
and reports reproducible baseline scores.

Usage
-----
    export OPENAI_API_KEY="sk-..."
    export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional
    python baseline.py [--model gpt-4o-mini] [--task all|task_easy|task_medium|task_hard]

Produces a JSON report to stdout and saves baseline_scores.json.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import textwrap
from typing import Any, Dict, List, Optional

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai", file=sys.stderr)
    sys.exit(1)

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from environment import (
    ProctorEnv, Action, ActionType, Observation, Verdict
)
from graders.grader import grade_episode, GradeResult

# ─────────────────────────────────────────────────────────────────
#  LLM Agent
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = textwrap.dedent("""
You are an AI exam proctor reviewing a live exam session.
At each step you receive an observation (JSON) showing new events and session state.
You must output a single JSON action (and nothing else).

Action schema:
{
  "action_type": one of ["OBSERVE","FLAG_LOW","FLAG_MEDIUM","FLAG_HIGH","CLEAR_FLAG","END_SESSION"],
  "target_event_id": "<event_id or null>",
  "verdict": one of ["PASS","FAIL","REVIEW"] or null  -- required only for END_SESSION
}

Decision rules:
- OBSERVE: do nothing, continue watching
- FLAG_LOW / FLAG_MEDIUM / FLAG_HIGH: flag a specific event as suspicious; set target_event_id
- CLEAR_FLAG: retract a flag you previously issued
- END_SESSION: close the session with a final verdict

Severity guidance:
- HIGH: phone/book detected, face missing >10s, multiple faces in frame
- MEDIUM: tab switch, large head turn (>30 degrees), prolonged gaze off screen
- LOW: minor gaze drift, short typing pause, ambient noise
- OBSERVE (no flag): NORMAL events or very low-confidence signals

When done=true in the observation, you MUST issue END_SESSION with an appropriate verdict.
Respond ONLY with valid JSON. No markdown, no explanation.
""").strip()


def obs_to_prompt(obs: Observation) -> str:
    data = obs.model_dump()
    return f"Current observation:\n{json.dumps(data, indent=2)}"


def llm_decide(client: OpenAI, model: str,
               history: List[Dict], obs: Observation) -> Action:
    """Call the LLM and parse its action."""
    user_msg = {"role": "user", "content": obs_to_prompt(obs)}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [user_msg]

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=200,
    )
    raw = resp.choices[0].message.content.strip()

    # Parse JSON
    # Strip markdown fences if model adds them anyway
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        data = json.loads(raw)
        action = Action(**data)
    except Exception as e:
        # Fallback: OBSERVE
        print(f"  [WARN] Could not parse action: {e!r} — raw: {raw[:80]}", file=sys.stderr)
        action = Action(action_type=ActionType.OBSERVE)

    return action, raw


# ─────────────────────────────────────────────────────────────────
#  Run one episode
# ─────────────────────────────────────────────────────────────────

def run_episode(client: OpenAI, model: str, task_id: str,
                verbose: bool = False) -> Dict[str, Any]:
    env = ProctorEnv(task_id=task_id)
    obs = env.reset()
    history: List[Dict] = []
    total_reward = 0.0
    step = 0

    while True:
        action, raw_response = llm_decide(client, model, history, obs)
        if verbose:
            print(f"  Step {step:02d} | t={obs.elapsed_seconds}s "
                  f"| events={[e.event_type for e in obs.events]} "
                  f"| action={action.action_type.value}")

        # Add to history for context
        history.append({"role": "user",    "content": obs_to_prompt(obs)})
        history.append({"role": "assistant", "content": raw_response})

        result  = env.step(action)
        total_reward += result.reward.value
        obs     = result.observation
        step   += 1

        if result.done:
            break

        # Safety valve: prevent infinite loops
        if step > 50:
            if verbose:
                print("  [WARN] Step limit reached, forcing END_SESSION")
            env.step(Action(action_type=ActionType.END_SESSION, verdict=Verdict.REVIEW))
            break

    final_state = env.state()
    grade = grade_episode(final_state)

    return {
        "task_id":      task_id,
        "steps":        step,
        "total_reward": round(total_reward, 4),
        "score":        grade.score,
        "passed":       grade.passed,
        "verdict":      final_state.verdict.value if final_state.verdict else None,
        "grade_breakdown": grade.breakdown,
        "grade_notes":     grade.notes,
    }


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

TASKS = ["task_easy", "task_medium", "task_hard"]


def main():
    parser = argparse.ArgumentParser(description="ProctorAI OpenEnv Baseline")
    parser.add_argument("--model",   default="gpt-4o-mini",
                        help="OpenAI model name (default: gpt-4o-mini)")
    parser.add_argument("--task",    default="all",
                        choices=["all"] + TASKS,
                        help="Which task(s) to run")
    parser.add_argument("--verbose", action="store_true",
                        help="Print step-by-step details")
    args = parser.parse_args()

    api_key  = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if not api_key:
        print("ERROR: OPENAI_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key, base_url=base_url)
    tasks_to_run = TASKS if args.task == "all" else [args.task]
    results = []

    print(f"\n{'='*60}")
    print(f"  ProctorAI OpenEnv — Baseline Evaluation")
    print(f"  Model: {args.model}")
    print(f"{'='*60}\n")

    for task_id in tasks_to_run:
        print(f"▶  Running {task_id} ...")
        result = run_episode(client, args.model, task_id, verbose=args.verbose)
        results.append(result)
        status = "✅ PASS" if result["passed"] else "❌ FAIL"
        print(f"   Score: {result['score']:.3f}  Reward: {result['total_reward']:.3f}  "
              f"Verdict: {result['verdict']}  {status}\n")

    # Summary
    print(f"{'─'*60}")
    print("SUMMARY")
    print(f"{'─'*60}")
    for r in results:
        bar = "█" * int(r["score"] * 20)
        print(f"  {r['task_id']:<15}  score={r['score']:.3f}  [{bar:<20}]  "
              f"{'PASS' if r['passed'] else 'FAIL'}")

    avg_score = sum(r["score"] for r in results) / len(results)
    print(f"\n  Average score: {avg_score:.3f}")
    print(f"{'='*60}\n")

    # Save JSON report
    report = {
        "model":       args.model,
        "results":     results,
        "avg_score":   round(avg_score, 4),
    }
    with open("baseline_scores.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Saved: baseline_scores.json")

    return report


if __name__ == "__main__":
    main()
