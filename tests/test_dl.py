"""DL-integráció: előzmény-jellemzők, állapotot tartó policy-k, előrejelzőből adagoló policy."""
import numpy as np
import pytest

from glucoframe import baseline, evaluate
from glucoframe.core.session import SimSession, run_episode
from glucoframe.features import FEATURES, FeatureHistory, feature_frame, windows_from_log
from glucoframe.predictive import PredictiveController, band_cost


def test_last_basal_is_the_delivered_basal():
    s = SimSession("adult#001", seed=0, hours=12)
    assert s.observation()["last_basal"] == s.basal_ss          # induláskor nyugalmi bázis
    delivered = []
    obs = s.reset()
    done = False
    while not done:
        obs, _, term, trunc, info = s.step(2 * obs["basal_ss"])
        delivered.append(obs["last_basal"])
        done = term or trunc
    log = s.history()
    assert log["safety_triggered"].any()                        # a teszt a leállítást is lefedi
    assert delivered == log["basal"].tolist()


def test_live_windows_equal_windows_cut_from_the_log():
    """A tanítóablak (naplóból) és a futás közbeni ablak bitre azonos, biztonsági leállással is."""
    s = SimSession("adult#002", seed=4, hours=6)
    history = FeatureHistory()
    live = {}
    rng = np.random.default_rng(0)
    obs = s.reset()
    history.push(obs)
    done = False
    while not done:
        obs, _, term, trunc, _ = s.step(obs["basal_ss"] * 3 ** rng.uniform(-1, 1))
        history.push(obs)
        live[s.t - 1] = history.window()                       # a napló (t-1). sora
        done = term or trunc
    w = windows_from_log(s.history(), s.basal_ss, horizon=10)
    assert len(w.now) == 120 - 19 - 10
    for k, past in zip(w.now, w.past):
        np.testing.assert_array_equal(past, live[k])
    assert w.past.shape[2] == len(FEATURES)
    np.testing.assert_array_equal(w.future_bg[0], s.history()["bg"].to_numpy(np.float32)[20:30])


def test_feature_frame_on_baseline_csv_day():
    log, _ = baseline.run("adult#001", 0, hours=2, explore=True)
    frame = feature_frame(log, SimSession("adult#001").basal_ss)
    assert list(frame.columns) == list(FEATURES)
    assert frame["basal_mult"].nunique() > 1
    assert frame["basal_mult"].between(1 / 3 - 1e-6, 3 + 1e-6).all()


def test_run_episode_calls_reset_and_observe():
    class Recorder:
        def __init__(self):
            self.resets, self.calls, self.observed = 0, [], []

        def reset(self):
            self.resets += 1

        def observe(self, obs):
            self.observed.append(obs["minute_of_day"])

        def __call__(self, obs):
            self.calls.append(obs["minute_of_day"])
            return obs["basal_ss"]

    p = Recorder()
    for _ in range(2):
        run_episode(SimSession("adult#001", hours=1), p, decision_every=10)
    assert p.resets == 2
    assert p.calls == [0, 30] * 2                              # 20 lépés, 10 lépésenként dönt
    assert len(p.calls) + len(p.observed) == 40                # egyetlen lépés sem marad ki


def test_band_cost():
    assert band_cost([100, 150]) == 0
    assert band_cost([60]) == 50                               # 10 mg/dL alatta, ötszörös súly
    assert band_cost([190]) == 10


def test_controller_picks_the_candidate_that_stays_in_range():
    def predict(past, future, obs):                            # játékmodell: több bázis -> lejjebb
        minutes = 3 * np.arange(1, future.shape[1] + 1)
        return 125 + target_drift - 40 * (future - 1) * minutes / 180

    controller = PredictiveController(predict)
    obs = SimSession("adult#001").reset()
    target_drift = 0.0                                         # magától a sávban marad
    assert controller(obs) == pytest.approx(obs["basal_ss"])
    target_drift = 150.0                                       # magától felmenne
    assert controller(obs) == pytest.approx(2.0 * obs["basal_ss"])
    target_drift = -70.0                                       # magától leesne
    assert controller(obs) == pytest.approx(0.0)


def test_controller_validates_input_and_output():
    with pytest.raises(ValueError):
        PredictiveController(lambda *a: None, candidates=[0.5, 4.0])   # a 3x tartományon kívül
    obs = SimSession("adult#001").reset()
    with pytest.raises(ValueError):
        PredictiveController(lambda past, future, obs: np.zeros((2, 60)))(obs)
    with pytest.raises(ValueError):
        PredictiveController(lambda past, future, obs: np.full(future.shape, np.nan))(obs)


def test_controller_runs_in_the_common_evaluator():
    seen = []

    def predict(past, future, obs):
        seen.append(past.shape)
        cgm_now = past[:, -1, FEATURES.index("cgm")]
        return np.repeat(cgm_now[:, None], future.shape[1], axis=1) - 20 * (future - 1)

    controller = PredictiveController(predict, decide_every=5)
    df = evaluate.evaluate(controller, "dl", patients=["adult#001"], seeds=[5], hours=1)
    assert len(df) == 1 and 0 <= df["TIR"].iloc[0] <= 100
    assert len(seen) == 4 and seen[0] == (5, 20, len(FEATURES))   # 20 lépés / 5
    assert controller.history.rows                              # observe() is táplálta
