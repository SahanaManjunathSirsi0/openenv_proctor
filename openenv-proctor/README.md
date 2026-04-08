# 🎓 ProctorAI OpenEnv

> An OpenEnv-compliant AI exam proctoring environment where an agent learns
> to review student exam sessions and detect academic integrity violations.

[![openenv](https://img.shields.io/badge/openenv-1.0-blue)](https://openenv.dev)
[![HuggingFace](https://img.shields.io/badge/🤗-Spaces-yellow)](https://huggingface.co/spaces)

---

## 🧠 Environment Description & Motivation

Online exam proctoring is a real, high-stakes task performed at scale by both
humans and AI systems. The proctor must review a stream of behavioral signals
from a student's webcam and browser activity — face detections, gaze vectors,
head poses, object detections, and tab-switch events — and decide in real time
whether each anomaly is a genuine violation or a false alarm.

This environment models that challenge as a sequential decision-making problem.
An agent must:

1. Observe a stream of timestamped events from a synthetic exam session
2. Flag suspicious events at the appropriate severity level
3. Avoid false positives on benign or decoy events
4. Issue a final integrity verdict (PASS / FAIL / REVIEW) at the end

This mirrors real-world content-moderation and automated-review workflows:
precision and recall both matter, and excessive false alarms are penalised.

---

## 🗂️ Project Structure

```
openenv-proctor/
├── openenv.yaml              # OpenEnv metadata (required)
├── app.py                    # FastAPI app (HF Spaces entry point)
├── baseline.py               # Baseline inference script (OpenAI API)
├── Dockerfile                # Containerised HF Space
├── requirements.txt
├── README.md
├── environment/
│   ├── __init__.py
│   ├── env.py                # ProctorEnv — step() / reset() / state()
│   ├── models.py             # Pydantic Observation / Action / Reward models
│   ├── session_generator.py  # Synthetic exam session data generator
│   └── reward.py             # Dense reward function
├── graders/
│   ├── __init__.py
│   └── grader.py             # Programmatic task graders (0.0–1.0)
└── tests/
    └── test_env.py           # Unit + integration tests
```

---

## 🔭 Observation Space

Each step the agent receives an `Observation` object:

| Field                   | Type            | Description                                    |
|-------------------------|-----------------|------------------------------------------------|
| `session_id`            | `str`           | Unique session identifier                      |
| `elapsed_seconds`       | `int`           | Seconds elapsed in the exam                    |
| `exam_duration_seconds` | `int`           | Total exam duration in seconds                 |
| `events`                | `List[Event]`   | New events since last step                     |
| `active_flags`          | `List[Flag]`    | Flags currently issued by the agent            |
| `risk_score`            | `float [0,1]`   | Running risk estimate                          |
| `face_count`            | `int`           | Number of faces visible (0 = missing)          |
| `gaze_off_screen`       | `bool`          | Whether gaze is currently off-screen           |
| `head_pose_suspicious`  | `bool`          | Whether head turn angle exceeds threshold      |
| `tab_switches`          | `int`           | Total tab switches in session so far           |
| `done`                  | `bool`          | True when the session is over                  |

**Event types:** `FACE_MISSING`, `MULTIPLE_FACES`, `GAZE_OFF_SCREEN`,
`HEAD_TURN_LEFT`, `HEAD_TURN_RIGHT`, `PHONE_DETECTED`, `BOOK_DETECTED`,
`TAB_SWITCH`, `TYPING_PAUSE`, `NOISE_DETECTED`, `NORMAL`

---

## ⚡ Action Space

| Field             | Type                         | Description                                   |
|-------------------|------------------------------|-----------------------------------------------|
| `action_type`     | `enum`                       | See below                                     |
| `target_event_id` | `str \| null`                | Required for FLAG_* and CLEAR_FLAG            |
| `verdict`         | `PASS \| FAIL \| REVIEW \| null` | Required for END_SESSION                  |

**Action types:**

| Action        | Description                                        |
|---------------|----------------------------------------------------|
| `OBSERVE`     | Watch silently, take no action                     |
| `FLAG_LOW`    | Flag a low-severity anomaly                        |
| `FLAG_MEDIUM` | Flag a medium-severity anomaly                     |
| `FLAG_HIGH`   | Flag a high-severity violation                     |
| `CLEAR_FLAG`  | Retract a previously issued flag                   |
| `END_SESSION` | Close the session with a final verdict             |

---

## 🎯 Tasks

### Task 1 — Obvious Cheater Detection (`task_easy`) 🟢
**Difficulty:** Easy  
**Duration:** 30-minute session

A student is blatantly cheating: a phone appears on camera, their face
disappears multiple times, tab switches occur, and a book is visible.
The agent must flag all major violations and return `verdict=FAIL`.

**Pass criteria:**
- `verdict == FAIL`
- ≥ 2 HIGH-severity flags on real violations
- ≥ 3 total flags
- Precision ≥ 0.60

**Expected baseline score:** ~0.82

---

### Task 2 — Ambiguous Behavior Review (`task_medium`) 🟡
**Difficulty:** Medium  
**Duration:** 45-minute session

A student shows mild anomalies — occasional gaze drift, one tab switch,
slight head turns — mixed with benign pauses. The agent must correctly
distinguish genuine violations from normal behaviour, issue proportionate
flags, and return `verdict=REVIEW`.

**Pass criteria:**
- `verdict == REVIEW`
- ≥ 1 MEDIUM flag on a genuine violation
- 0 HIGH flags (no violations warrant HIGH severity here)
- ≤ 1 false-positive flag on a benign event

**Expected baseline score:** ~0.61

---

### Task 3 — Mixed Session with Decoys (`task_hard`) 🔴
**Difficulty:** Hard  
**Duration:** 60-minute session

A long session with two real violations — a phone detection at minute 32
and a 40-second face disappearance at minute 55 — buried among many
plausible-looking but benign decoy events. The agent must have both high
precision and high recall.

**Pass criteria:**
- `verdict == FAIL`
- Both violation events flagged (recall = 1.0)
- ≤ 2 flags on decoy events
- ≥ 1 HIGH flag on a real violation

**Expected baseline score:** ~0.44

---

## 💰 Reward Function

Reward is **dense** — the agent receives signal at every step, not just at
the end of the episode.

**Per-step rewards:**

| Situation                                              | Reward  |
|--------------------------------------------------------|---------|
| Correctly flags a real violation                       | +0.30   |
| Correct severity match (HIGH for serious events)       | +0.10   |
| OBSERVE when no new violations present                 | +0.05   |
| OBSERVE when an obvious violation is happening         | −0.10   |
| False positive on a clearly benign event               | −0.20   |
| High-severity false positive on benign event           | −0.30   |
| Retracting a flag (indecisive behaviour)               | −0.05   |

**Terminal reward (on END_SESSION):**

| Criterion            | Max Reward | Description                          |
|----------------------|------------|--------------------------------------|
| Correct verdict      | +0.50      | PASS/FAIL/REVIEW matches ground truth|
| Adjacent verdict     | +0.15      | Off by one severity level            |
| Wrong verdict        | −0.30      | Completely incorrect                 |
| Precision            | +0.25      | TP / total flags                     |
| Recall               | +0.25      | TP / total violations                |

All rewards are clipped to `[−1.0, +1.0]`.

---

## 🚀 Setup & Usage

### Local development

```bash
# 1. Clone / download
cd openenv-proctor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the API server
uvicorn app:app --reload --port 7860

# 4. Open http://localhost:7860/docs for interactive API
```

### Docker

```bash
docker build -t proctor-env .
docker run -p 7860:7860 proctor-env
```

### Python SDK usage

```python
from environment import ProctorEnv, Action, ActionType, Verdict

env = ProctorEnv(task_id="task_easy")
obs = env.reset()

while not obs.done:
    # Simple heuristic: flag any event that isn't NORMAL
    if obs.events:
        evt = obs.events[0]
        if evt.event_type.value != "NORMAL":
            action = Action(
                action_type=ActionType.FLAG_HIGH,
                target_event_id=evt.event_id,
            )
        else:
            action = Action(action_type=ActionType.OBSERVE)
    else:
        action = Action(
            action_type=ActionType.END_SESSION,
            verdict=Verdict.FAIL,
        )
    result = env.step(action)
    obs = result.observation
    print(f"t={obs.elapsed_seconds}s  reward={result.reward.value:.2f}")

# Grade the episode
from graders.grader import grade_episode
grade = grade_episode(env.state())
print(f"Score: {grade.score:.3f}  Passed: {grade.passed}")
```

### Baseline inference script

```bash
export OPENAI_API_KEY="sk-..."
python baseline.py --model gpt-4o-mini --task all --verbose
```

Sample output:
```
============================================================
  ProctorAI OpenEnv — Baseline Evaluation
  Model: gpt-4o-mini
============================================================

▶  Running task_easy ...
   Score: 0.820  Reward: 1.250  Verdict: FAIL  ✅ PASS

▶  Running task_medium ...
   Score: 0.610  Reward: 0.730  Verdict: REVIEW  ✅ PASS

▶  Running task_hard ...
   Score: 0.440  Reward: 0.290  Verdict: FAIL  ❌ FAIL

────────────────────────────────────────────────────────────
SUMMARY
────────────────────────────────────────────────────────────
  task_easy       score=0.820  [████████████████    ]  PASS
  task_medium     score=0.610  [████████████        ]  PASS
  task_hard       score=0.440  [████████            ]  FAIL

  Average score: 0.623
============================================================
```

---

## 🤗 Hugging Face Deployment

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces)
2. Select **Docker** as the SDK
3. Add the tag `openenv` to your Space
4. Push this repository:
   ```bash
   git remote add hf https://huggingface.co/spaces/<your-username>/proctor-ai-env
   git push hf main
   ```
5. The Space will build and expose the API on port 7860

---

## ✅ OpenEnv Validation

```bash
openenv validate .
```

Checks performed:
- `openenv.yaml` present and valid
- `step()`, `reset()`, `state()` all return typed Pydantic models
- At least 3 tasks with graders
- Reward bounded in `[−1.0, 1.0]`
- Baseline script runnable

---

## 📄 License

MIT
