import httpx
import pytest
from fastapi.testclient import TestClient
from simglucose.simulation.scenario import CustomScenario

from glucoframe import baseline
from glucoframe.api.main import SESSIONS, app
from glucoframe.client import GlucoClient
from glucoframe.core.session import SimSession, run_episode
from glucoframe.policies import meal_bolus, steady


def test_same_seed_same_result():
    runs = []
    for _ in range(2):
        s = SimSession("adult#001", seed=3, hours=2, control="basal")
        s.reset()
        for _ in range(40):
            s.step(s.basal_ss)
        runs.append(s.history()["bg"].tolist())
    assert runs[0] == runs[1]


def test_episode_truncates():
    s = SimSession("adult#001", seed=0, hours=1, control="basal")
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
    r = c.post("/sessions", json={"patient": "adult#001", "seed": 0, "hours": 1, "control": "basal"})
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
    s = SimSession("adult#001", seed=0, hours=1, safety=False, control="basal")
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

    s = SimSession("adult#001", seed=0, hours=1, control="basal")
    run_episode(s, policy, decision_every=10)
    assert calls == [0, 30]            # 20 lépés, 10 lépésenként dönt
    assert s.t == 20


def test_safety_suspends_on_falling_cgm_and_caps_basal():
    s = SimSession("adult#001", seed=0, hours=1)
    s.cgm_hist = [120.0, 112.0]                 # -8 mg/dL / 3 perc -> 30 perc múlva 32
    assert s._safety(s.basal_ss, 2.0) == (0.0, 2.0, True)   # bázis leáll, a bólust nem tiltja
    s.cgm_hist = [120.0, 120.0]
    assert s._safety(s.basal_ss) == (s.basal_ss, 0.0, False)
    assert s._safety(100 * s.basal_ss) == (5 * s.basal_ss, 0.0, False)   # bázisplafon
    assert s._safety(s.basal_ss, 1000.0)[1] == pytest.approx(0.5 * 50.416652)   # bólusplafon: TDI fele


def test_hybrid_bolus_switch():
    meal = [(0.1, 50)]                          # 50 g szénhidrát a 6. percben
    on = SimSession("adult#001", hours=1, meals=meal, control="basal")
    off = SimSession("adult#001", hours=1, meals=meal, hybrid_bolus=False, control="basal")
    for s in (on, off):
        run_episode(s, lambda obs: obs["basal_ss"])
        assert s.history()["cho"].sum() == pytest.approx(50)
    assert on.history()["bolus"].sum() > 0
    assert off.history()["bolus"].sum() == 0


def test_iob_starts_at_steady_state():
    s = SimSession("adult#001", hours=5, meals=[], safety=False, control="basal")
    start = s.observation()["iob"]
    assert start > 0
    for _ in range(85):                         # > 4 óra nyugalmi bázissal
        obs, *_ = s.step(s.basal_ss)
    assert obs["iob"] == pytest.approx(start)


def test_finished_episode_cannot_be_stepped():
    s = SimSession("adult#001", hours=1, control="basal")
    run_episode(s, lambda obs: obs["basal_ss"])
    with pytest.raises(RuntimeError):
        s.step(s.basal_ss)
    s.reset()
    s.step(s.basal_ss)                          # reset után újra megy

    c = TestClient(app)
    sid = c.post("/sessions", json={"hours": 0.05}).json()["session_id"]   # 1 lépés
    assert c.post(f"/sessions/{sid}/step", json={"bolus": 0.0}).json()["truncated"]
    assert c.post(f"/sessions/{sid}/step", json={"bolus": 0.0}).status_code == 409
    c.delete(f"/sessions/{sid}")


def test_explore_varies_basal_and_refuses_test_seeds(monkeypatch):
    log, _ = baseline.run("adult#001", 0, hours=2, explore=True, control="basal")
    assert log["basal"].nunique() > 1
    assert (log["controller"] == "explore").all()
    monkeypatch.setattr("sys.argv", ["baseline", "--seeds", "0", "100"])
    with pytest.raises(SystemExit):
        baseline.main()


def test_client_run_episode_cleans_up():
    client = GlucoClient()
    client.http = TestClient(app)      # valódi szerver helyett folyamaton belül
    before = len(SESSIONS)
    m = client.run_episode(lambda obs: obs["basal_ss"], patient="adult#001", hours=1, control="basal")
    assert "TIR" in m

    def broken(obs):
        raise RuntimeError("policy hiba")

    with pytest.raises(RuntimeError):
        client.run_episode(broken, patient="adult#001", hours=1)
    assert len(SESSIONS) == before     # hiba esetén sem marad session
    with pytest.raises(httpx.HTTPStatusError):
        client.metrics("nincs-ilyen")


# --- bólus mód (alapértelmezés): a megoldás a bólust adja, a keret a nyugalmi bázist ---

def test_bolus_control_is_the_default_and_framework_gives_steady_basal():
    s = SimSession("adult#001", seed=0, hours=2, meals=[(0.5, 60)], safety=False)
    obs = s.reset()
    assert obs["control"] == "bolus" and obs["last_bolus"] == 0.0
    assert obs["carb_ratio"] == 10 and obs["correction_factor"] == pytest.approx(8.77310657487)
    for _ in range(40):
        s.step(0.0)                                  # a policy semmilyen bólust nem ad
    log = s.history()
    assert (log["basal"] == s.basal_ss).all()        # a bázist a keret adja, változatlanul
    assert log["bolus"].sum() == 0                   # a keret nem ad étkezési bólust
    assert log["cho"].sum() == pytest.approx(60)


def test_bolus_is_in_units_and_delivered_once():
    s = SimSession("adult#001", seed=0, hours=1, meals=[], safety=False)
    obs, *_ = s.step(2.5)
    assert s.history()["bolus"].iloc[-1] == pytest.approx(2.5)   # U ebben a lépésben, nem U/perc
    assert obs["last_bolus"] == pytest.approx(2.5)
    obs, *_ = s.step(0.0)
    assert obs["last_bolus"] == 0.0
    with pytest.raises(ValueError):
        s.step(float("inf"))
    s.step(-3.0)
    assert s.history()["bolus"].iloc[-1] == 0.0


def test_steady_baseline_is_identical_in_both_modes():
    """Ugyanaz a terápia kétféleképpen: a bólus mód nem változtat a baseline-on."""
    logs = []
    for control in ("bolus", "basal"):
        s = SimSession("adult#005", seed=1, control=control)
        run_episode(s, steady)
        logs.append(s.history())
    assert logs[0].equals(logs[1])
    assert logs[0]["bolus"].sum() > 0 and logs[0]["safety_triggered"].any()


def test_bolus_not_repeated_between_decisions():
    calls = []

    def policy(obs):
        calls.append(obs["minute_of_day"])
        return 1.0

    s = SimSession("adult#001", seed=0, hours=1, meals=[], safety=False)
    run_episode(s, policy, decision_every=10)
    assert calls == [0, 30]
    assert s.history()["bolus"].sum() == pytest.approx(2.0)      # 2 döntés × 1 U, nem 20 U


def test_api_and_client_in_bolus_mode():
    c = TestClient(app)
    sid = c.post("/sessions", json={"hours": 1}).json()["session_id"]
    body = c.post(f"/sessions/{sid}/step", json={"bolus": 1.5}).json()
    assert body["observation"]["last_bolus"] == pytest.approx(1.5)
    assert c.post(f"/sessions/{sid}/step", json={"basal": 0.02}).status_code == 422   # rossz mező
    assert c.post(f"/sessions/{sid}/step", json={"bolus": -1}).status_code == 422
    c.delete(f"/sessions/{sid}")
    client = GlucoClient()
    client.http = c
    assert "TIR" in client.run_episode(steady, patient="adult#001", hours=1)


def test_meal_bolus_formula():
    obs = {"cho": 15.0, "carb_ratio": 10.0, "correction_factor": 8.0, "cgm_history": [100.0] * 20}
    assert meal_bolus(obs) == pytest.approx(1.5)
    obs["cgm_history"][-1] = 220.0                   # 150 fölött korrekció a 140-es célra
    assert meal_bolus(obs) == pytest.approx(1.5 + 80 / 8)
    obs["cho"] = 0.0
    assert meal_bolus(obs) == 0.0                    # étkezés nélkül nincs bólus
