import uuid
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from glucoframe import __version__
from glucoframe.core.session import PATIENTS, SimSession

app = FastAPI(title="glucoframe", version=__version__)
SESSIONS: dict[str, SimSession] = {}


class CreateSession(BaseModel):
    patient: str = "adult#001"
    seed: int = 0
    hours: float = 24
    meals: Optional[list[tuple[float, float]]] = None   # [(óra, gramm)]
    reward: Literal["risk_diff", "tir"] = "risk_diff"
    safety: bool = True
    hybrid_bolus: bool = True
    control: Literal["bolus", "basal"] = "bolus"


class StepRequest(BaseModel):
    """A session control módjának megfelelő mezőt kell küldeni."""
    bolus: Optional[float] = Field(None, ge=0, description="Bólus ebben a lépésben, U (control=bolus)")
    basal: Optional[float] = Field(None, ge=0, description="Bázisinzulin, U/perc (control=basal)")


def get_session(session_id: str) -> SimSession:
    if session_id not in SESSIONS:
        raise HTTPException(404, "Ismeretlen session")
    return SESSIONS[session_id]


@app.get("/health")
def health():
    return {"status": "ok", "sessions": len(SESSIONS)}


@app.get("/patients")
def patients():
    return PATIENTS


@app.post("/sessions")
def create_session(req: CreateSession):
    if req.patient not in PATIENTS:
        raise HTTPException(422, f"Ismeretlen beteg: {req.patient}")
    sid = str(uuid.uuid4())
    SESSIONS[sid] = SimSession(**req.model_dump())
    return {"session_id": sid, "observation": SESSIONS[sid].observation()}


@app.post("/sessions/{session_id}/reset")
def reset(session_id: str):
    return {"observation": get_session(session_id).reset()}


@app.post("/sessions/{session_id}/step")
def step(session_id: str, req: StepRequest):
    s = get_session(session_id)
    if s.done:
        raise HTTPException(409, "Az epizód véget ért, előbb reset kell")
    action = req.bolus if s.control == "bolus" else req.basal
    if action is None:
        raise HTTPException(422, f"Ez a session control={s.control}: a '{s.control}' mezőt kell küldeni")
    obs, reward, terminated, truncated, info = s.step(action)
    return {"observation": obs, "reward": reward, "terminated": terminated,
            "truncated": truncated, "info": info}


@app.get("/sessions/{session_id}/metrics")
def metrics(session_id: str):
    return get_session(session_id).metrics()


@app.get("/sessions/{session_id}/history", response_class=PlainTextResponse)
def history(session_id: str):
    return get_session(session_id).history().to_csv(index=False)


@app.delete("/sessions/{session_id}")
def delete(session_id: str):
    SESSIONS.pop(session_id, None)
    return {"deleted": session_id}
