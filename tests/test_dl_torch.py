"""Csak akkor fut, ha a torch telepítve van (pip install -e .[dl]).

Egy kicsi PyTorch-előrejelzőt predict() függvénnyé alakít, és végigviszi a keretrendszeren:
élő jellemzők, MPC-döntés, közös kiértékelő.
"""
import pytest

torch = pytest.importorskip("torch")

from glucoframe import evaluate  # noqa: E402
from glucoframe.features import FEATURES  # noqa: E402
from glucoframe.predictive import PredictiveController  # noqa: E402

HISTORY = 20
HORIZON = 60
TARGET_SCALE = 50.0


class TinyPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.past = torch.nn.Linear(HISTORY * len(FEATURES), HORIZON)
        self.future = torch.nn.Linear(HORIZON, HORIZON, bias=False)

    def forward(self, past, future):
        return self.past(past.flatten(1)) + self.future(future)


def make_predict(model):
    cgm = FEATURES.index("cgm")

    def predict(past, future_basal_mult, obs):
        with torch.no_grad():
            delta = model(torch.from_numpy(past), torch.from_numpy(future_basal_mult)).numpy()
        return delta * TARGET_SCALE + past[:, -1, cgm][:, None]

    return predict


def test_torch_predictor_runs_through_the_framework():
    torch.manual_seed(0)
    controller = PredictiveController(make_predict(TinyPredictor().eval()), decide_every=5)
    df = evaluate.evaluate(controller, "dl", patients=["adult#001"], seeds=[5], hours=1)
    assert len(df) == 1 and 0 <= df["TIR"].iloc[0] <= 100
    assert controller.last_prediction.shape == (5, HORIZON)
