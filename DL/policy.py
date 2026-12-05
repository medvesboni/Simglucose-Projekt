"""
MPC-style basal policy for the glucoframe evaluator, built on the trained TrajectoryNet.

Every 10 steps (30 min) it predicts the next 3 hours for each candidate basal multiplier and
keeps the multiplier with the lowest cost. Between two decisions it holds the last one.
Needs DL/output/model.pt and DL/output/model_config.json (exported by the notebook, section 8).
The target BG and the low side weight are read from model_config.json (chosen in the notebook, 8.3).
The notebook can also pass an already trained model (model=...), e.g. to test several seeds.

Run from the repository root (evaluate.py must call it every step, which is the default):
    python -m glucoframe.evaluate DL.policy:policy --name dl --out DL/output/framework_dl.csv
    python -m glucoframe.evaluate DL.policy:policy_no_safety --name dl --no-safety --out DL/output/framework_dl_no_safety.csv

The policy remembers the last hour (IOB, carbs, its own basal), because the observation does not
contain it. A new episode is detected when minute_of_day does not increase.
"""
import json
import math
import os

import numpy as np
import torch

from DL.trajectory_net import TrajectoryNet
from glucoframe.core.session import MAX_BASAL_FACTOR, SAFETY_BG_LIMIT, SAFETY_FORECAST_MIN

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

CANDIDATE_MULTIPLIERS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
DECISION_EVERY_STEPS = 10
TARGET_BG = 120.0
LOW_SIDE_WEIGHT = 5.0
STEP_MINUTES = 3.0


class MpcPolicy:
    def __init__(self, outputDir=OUTPUT_DIR, safetyOn=True, targetBg=None, lowSideWeight=None, model=None):
        with open(os.path.join(outputDir, "model_config.json"), encoding="utf-8") as file:
            self.config = json.load(file)

        if model is None:
            model = TrajectoryNet(self.config["encoder"], self.config["historySteps"], self.config["pastFeatureCount"],
                                  self.config["horizonSteps"], self.config["useStatic"])
            model.load_state_dict(torch.load(os.path.join(outputDir, "model.pt")))
        self.model = model
        self.model.eval()

        if targetBg is None:
            targetBg = self.config.get("targetBg", TARGET_BG)
        if lowSideWeight is None:
            lowSideWeight = self.config.get("lowSideWeight", LOW_SIDE_WEIGHT)

        self.safetyOn = safetyOn
        self.targetBg = targetBg
        self.lowSideWeight = lowSideWeight
        self.reset()

    def reset(self):
        self.rows = []
        self.lastMinute = None
        self.stepCount = 0
        self.multiplier = 1.0
        self.deliveredMultiplier = 1.0

    def normalize(self, feature, value):
        stats = self.config["normalization"][feature]
        return (value - stats["mean"]) / stats["std"]

    def record(self, observation, deliveredMultiplier):
        minute = observation["minute_of_day"]
        row = {
            "iob": self.normalize("iob", observation["iob"]),
            "cho": self.normalize("cho", observation["cho"]),
            "basal_mult": deliveredMultiplier,
            "tod_sin": math.sin(2 * math.pi * minute / 1440),
            "tod_cos": math.cos(2 * math.pi * minute / 1440),
        }
        self.rows.append(row)

    def past_input(self, observation):
        historySteps = self.config["historySteps"]
        cgmHistory = observation["cgm_history"][-historySteps:]

        lastRows = self.rows[-historySteps:]
        while len(lastRows) < historySteps:
            lastRows = [lastRows[0]] + lastRows

        past = np.zeros((historySteps, len(self.config["pastFeatures"])), dtype=np.float32)
        for step in range(historySteps):
            for column, feature in enumerate(self.config["pastFeatures"]):
                if feature == "cgm":
                    past[step, column] = self.normalize("cgm", cgmHistory[step])
                else:
                    past[step, column] = lastRows[step][feature]
        return past

    def predict_candidates(self, observation):
        candidateCount = len(CANDIDATE_MULTIPLIERS)
        horizonSteps = self.config["horizonSteps"]

        past = np.repeat(self.past_input(observation)[None, :, :], candidateCount, axis=0)
        future = np.zeros((candidateCount, horizonSteps), dtype=np.float32)
        for index, multiplier in enumerate(CANDIDATE_MULTIPLIERS):
            future[index, :] = multiplier
        static = np.full((candidateCount, 1), observation["basal_ss"] * self.config["basalSsScale"], dtype=np.float32)

        with torch.no_grad():
            output = self.model(torch.tensor(past), torch.tensor(future), torch.tensor(static)).numpy()
        cgmNow = observation["cgm_history"][-1]
        return output * self.config["targetScale"] + cgmNow

    def cost(self, trajectory):
        difference = trajectory - self.targetBg
        weights = np.where(difference < 0, self.lowSideWeight, 1.0)
        return float(np.mean(weights * difference ** 2))

    def choose_multiplier(self, observation):
        trajectories = self.predict_candidates(observation)
        costs = [self.cost(trajectory) for trajectory in trajectories]
        return CANDIDATE_MULTIPLIERS[int(np.argmin(costs))]

    def delivered_by_safety_layer(self, multiplier, observation):
        """Same rule as SimSession._safety, so the remembered basal is what the pump really gave."""
        if not self.safetyOn or self.stepCount == 0:
            return multiplier
        multiplier = min(multiplier, MAX_BASAL_FACTOR)
        cgm = observation["cgm_history"]
        slope = (cgm[-1] - cgm[-2]) / STEP_MINUTES
        if cgm[-1] + slope * SAFETY_FORECAST_MIN < SAFETY_BG_LIMIT:
            return 0.0
        return multiplier

    def __call__(self, observation):
        minute = observation["minute_of_day"]
        if self.lastMinute is None or minute <= self.lastMinute:
            self.reset()
        self.lastMinute = minute

        self.record(observation, self.deliveredMultiplier)
        if self.stepCount % DECISION_EVERY_STEPS == 0:
            self.multiplier = self.choose_multiplier(observation)

        self.deliveredMultiplier = self.delivered_by_safety_layer(self.multiplier, observation)
        self.stepCount = self.stepCount + 1
        return self.multiplier * observation["basal_ss"]


_withSafety = None
_withoutSafety = None


def policy(observation):
    global _withSafety
    if _withSafety is None:
        _withSafety = MpcPolicy(safetyOn=True)
    return _withSafety(observation)


def policy_no_safety(observation):
    global _withoutSafety
    if _withoutSafety is None:
        _withoutSafety = MpcPolicy(safetyOn=False)
    return _withoutSafety(observation)
