import httpx
import pytest
from fastapi.testclient import TestClient
from simglucose.simulation.scenario import CustomScenario

from glucoframe.api.main import SESSIONS, app
from glucoframe.client import GlucoClient
from glucoframe.core.session import SimSession, run_episode


def test_same_seed_same_result():
    runs = []
    for _ in range(2):
        s = SimSession("adult#001", seed=3, hours=2)
        s.reset()
        for _ in range(40):
            s.step(s.basal_ss)
        runs.append(s.history()["bg"].tolist())
    assert runs[0] == runs[1]


def test_episode_truncates():
    s = SimSession("adult#001", seed=0, hours=1)
    s.reset()
    done = False
    n = 0
    while not done:
        _, _, term, trunc, _ = s.step(s.basal_ss)
        done = term or trunc
        n += 1
    assert n == 20


def test_api_roundtrip():
    c = TestClient(app)
    r = c.post("/sessions", json={"patient": "adult#001", "seed": 0, "hours": 1})
    sid = r.json()["session_id"]
    body = c.post(f"/sessions/{sid}/step", json={"basal": 0.02}).json()
    assert len(body["observation"]["cgm_history"]) == 20
    assert c.post(f"/sessions/{sid}/step", json={"basal": -1}).status_code == 422
    assert "TIR" in c.get(f"/sessions/{sid}/metrics").json()


def test_unknown_patient_raises():
    with pytest.raises(ValueError):
        SimSession("adult#099")


def test_empty_meals_means_no_meals():
    s = SimSession("adult#001", seed=0, hours=1, meals=[])
    assert isinstance(s.env.scenario, CustomScenario)


def test_invalid_basal():
    s = SimSession("adult#001", seed=0, hours=1, safety=False)
    with pytest.raises(ValueError):
        s.step(float("nan"))
    s.step(-1.0)                       # negatív -> 0, mint a pumpánál
    assert s.history()["basal"].iloc[-1] == 0.0
    assert s.observation()["iob"] >= 0.0


def test_run_episode_holds_decision():
    calls = []

    def policy(obs):
        calls.append(obs["minute_of_day"])
        return obs["basal_ss"]

    s = SimSession("adult#001", seed=0, hours=1)
    run_episode(s, policy, decision_every=10)
    assert calls == [0, 30]            # 20 lépés, 10 lépésenként dönt
    assert s.t == 20


def test_client_run_episode_cleans_up():
    client = GlucoClient()
    client.http = TestClient(app)      # valódi szerver helyett folyamaton belül
    before = len(SESSIONS)
    m = client.run_episode(lambda obs: obs["basal_ss"], patient="adult#001", hours=1)
    assert "TIR" in m

    def broken(obs):
        raise RuntimeError("policy hiba")

    with pytest.raises(RuntimeError):
        client.run_episode(broken, patient="adult#001", hours=1)
    assert len(SESSIONS) == before     # hiba esetén sem marad session
    with pytest.raises(httpx.HTTPStatusError):
        client.metrics("nincs-ilyen")
