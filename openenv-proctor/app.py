"""
ProctorAI OpenEnv — FastAPI App
Exposes the environment as an HTTP API for Hugging Face Spaces deployment.
"""
from __future__ import annotations
import uuid
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from environment import ProctorEnv, Action
from graders.grader import grade_episode

app = FastAPI(
    title="ProctorAI OpenEnv",
    description="OpenEnv-compliant AI exam proctoring environment.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (suitable for demo; use Redis for production)
_sessions: Dict[str, ProctorEnv] = {}


# ─────────────────────────────────────────────────────────────────
#  Request / Response schemas
# ─────────────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "task_easy"
    seed: Optional[int] = None


class StepRequest(BaseModel):
    session_token: str
    action: Action


# ─────────────────────────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root():
    return """
    <html><body style="font-family:monospace;padding:2rem">
    <h2>🎓 ProctorAI OpenEnv</h2>
    <p>OpenEnv-compliant exam proctoring environment.</p>
    <ul>
      <li><a href="/docs">API Docs (Swagger)</a></li>
      <li><a href="/redoc">ReDoc</a></li>
      <li><a href="/openenv.yaml">openenv.yaml</a></li>
      <li><b>POST /reset</b> — start a new episode</li>
      <li><b>POST /step</b> — advance one step</li>
      <li><b>GET /state/{session_token}</b> — get full state</li>
      <li><b>GET /grade/{session_token}</b> — grade completed episode</li>
    </ul>
    <p>Tasks: <code>task_easy</code> | <code>task_medium</code> | <code>task_hard</code></p>
    </body></html>
    """


@app.get("/openenv.yaml")
def get_openenv_yaml():
    from fastapi.responses import FileResponse
    return FileResponse("openenv.yaml", media_type="text/yaml")


@app.post("/reset")
def reset(req: ResetRequest):
    """Start a new episode. Returns session_token + first observation."""
    token = str(uuid.uuid4())[:16]
    env = ProctorEnv(task_id=req.task_id, seed=req.seed)
    obs = env.reset()
    _sessions[token] = env
    return {"session_token": token, "observation": obs.model_dump()}


@app.post("/step")
def step(req: StepRequest):
    """Advance the environment by one step."""
    env = _sessions.get(req.session_token)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found. Call /reset first.")
    try:
        result = env.step(req.action)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result.model_dump()


@app.get("/state/{session_token}")
def get_state(session_token: str):
    """Return the full internal state (useful for debugging)."""
    env = _sessions.get(session_token)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    return env.state().model_dump()


@app.get("/grade/{session_token}")
def grade(session_token: str):
    """Grade a completed episode."""
    env = _sessions.get(session_token)
    if env is None:
        raise HTTPException(status_code=404, detail="Session not found.")
    state = env.state()
    if not state.done:
        raise HTTPException(status_code=400,
                            detail="Episode not finished. Keep stepping until done=true.")
    result = grade_episode(state)
    return {
        "score":    result.score,
        "passed":   result.passed,
        "breakdown": result.breakdown,
        "notes":    result.notes,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"id": "task_easy",   "name": "Obvious Cheater Detection",   "difficulty": "easy"},
            {"id": "task_medium", "name": "Ambiguous Behavior Review",   "difficulty": "medium"},
            {"id": "task_hard",   "name": "Mixed Session with Decoys",   "difficulty": "hard"},
        ]
    }
