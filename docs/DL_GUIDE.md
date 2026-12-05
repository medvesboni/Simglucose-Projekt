# DL guide: running a glucose predictor as a dosing policy

This guide explains the part of glucoframe that connects the deep learning solution to the shared
evaluation: what was added in version **0.1.2**, why, and how each piece works. It is written for the
teammate building the DL solution, and for anyone reviewing the change.

The DL solution itself lives in `DL/` (PyTorch, see `DL/README.md`). This framework part does not train anything; it
makes sure a trained model is fed exactly what it was trained on, and turns its predictions into
insulin doses under the same rules as every other solution.

For the wider picture see [HOW_IT_WORKS.md](HOW_IT_WORKS.md) (magyarul: [HOGYAN_MUKODIK.md](HOGYAN_MUKODIK.md)).

**Contents**

1. [The approach in one paragraph](#1-the-approach-in-one-paragraph)
2. [What was added](#2-what-was-added)
3. [Setup](#3-setup)
4. [The quick path: evaluate a trained model](#4-the-quick-path-evaluate-a-trained-model)
5. [Features: the same row in training and at run time](#5-features-the-same-row-in-training-and-at-run-time)
6. [`last_basal`: why the observation grew a key](#6-last_basal-why-the-observation-grew-a-key)
7. [From prediction to dose: `PredictiveController`](#7-from-prediction-to-dose-predictivecontroller)
8. [Stateful policies: `reset()` and `observe()`](#8-stateful-policies-reset-and-observe)
9. [The PyTorch model in `DL/`](#9-the-pytorch-model-in-dl)
10. [How it was tested](#10-how-it-was-tested)
11. [Speed](#11-speed)
12. [Pitfalls](#12-pitfalls)
13. [Rules](#13-rules)
14. [Quick reference](#14-quick-reference)

---

## 1. The approach in one paragraph

The DL solution does not choose insulin directly. It trains a **predictor**: given the last hour of
data and a planned basal for the next 3 hours, it predicts the blood glucose curve for those 3 hours.
A dosing rule then asks the predictor "what happens if I give 0×, 0.5×, 1×, 1.5× or 2× the normal
basal?" and picks the plan whose predicted curve stays best inside 70–180 mg/dL. Only the first
3 minutes of the chosen plan are used; the question is asked again at the next decision. This is the
idea of *model predictive control* (MPC), with a neural network as the model.

## 2. What was added

| Piece | File | What it does |
|---|---|---|
| `last_basal` observation key | `glucoframe/core/session.py` | the basal actually delivered in the last step, after the safety layer |
| Feature rows and windows | `glucoframe/features.py` | builds the model's input from a log (training) and from live observations (dosing), identically |
| `PredictiveController` | `glucoframe/predictive.py` | turns any `predict` function into a policy for the evaluator |
| `reset()` / `observe()` hooks | `glucoframe/core/session.py`, `glucoframe/client.py` | lets a policy keep history safely across steps and days |
| `dl` install extra | `pyproject.toml` | `pip install -e .[dl]`: torch 2.14.1 |
| Tests | `tests/test_dl.py`, `tests/test_dl_torch.py` | 9 new tests (1 runs only with torch installed) |

The DL solution is PyTorch only; the project has no Keras dependency. Its policy is `DL/policy.py`
(see §9).

Nothing existing was removed or renamed. RL code and the 24-number `GlucoEnv` observation are
unaffected.

## 3. Setup

Python **3.11**, from the repository root:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .[dl]
python -m pytest -q
```

**Expect:** `32 passed, 1 skipped` (the skipped tests need the RL extras). With both extras,
`pip install -e .[rl,dl]`, all 36 pass.

- **Always install torch through `.[dl]`.** Installing it on its own can upgrade setuptools past 80,
  and the simulator then fails with `No module named 'pkg_resources'`. Fix if it happens:
  `python -m pip install "setuptools<81"`.

## 4. The quick path: evaluate a trained model

To score the trained model in `DL/output/` (exported by `DL/DL_Projekt.ipynb`), from the repository root:

```powershell
python -m glucoframe.evaluate DL.policy:policy --name dl --out DL/output/framework_dl.csv
python -m glucoframe.evaluate DL.policy:policy_no_safety --name dl --no-safety --out DL/output/framework_dl_no_safety.csv
```

`DL/policy.py` decides every 10 steps by itself, so leave `--decision-every` at its default of 1.

This runs the shared test set (adults 1–10 × seeds 100–102 × 24 h) and writes one row of clinical
metrics per day. The rest of this guide explains what happens inside.

## 5. Features: the same row in training and at run time

A model only works if, when dosing, it gets the same kind of input it was trained on. The two come
from different places: training reads CSV logs written after the fact, dosing reads observations one
step at a time. Getting the alignment between them wrong by one step, or computing one feature
slightly differently, would not crash anything. The model would just quietly perform worse. So the
framework owns this mapping, and a test pins it down.

### One feature row

`FEATURES = ("cgm", "iob", "cho", "basal_mult", "tod_sin", "tod_cos")` describes the state right
**after** one 3-minute step:

| Feature | Unit | From the log (row k) | From the observation after step k |
|---|---|---|---|
| `cgm` | mg/dL | `cgm` | `cgm_history[-1]` |
| `iob` | U | `iob` | `iob` |
| `cho` | g | `cho` (eaten during step k) | `cho` |
| `basal_mult` | × `basal_ss` | `basal / basal_ss` | `last_basal / basal_ss` |
| `tod_sin`, `tod_cos` | | time of day of `time` | time of day of `minute_of_day` |

**Log row k and the observation after step k produce the same row.** This is the alignment rule.
These are the same six features the `DL/` model trains on (`pastFeatures` in `DL/output/model_config.json`).

### The functions

```python
from glucoframe.features import FEATURES, feature_frame, feature_row, FeatureHistory, windows_from_log
```

| Function | Use |
|---|---|
| `feature_frame(log, basal_ss)` | a day's log → DataFrame of feature rows, `float32` |
| `feature_row(obs)` | one observation → one feature row |
| `FeatureHistory(length=20)` | live buffer: `push(obs)` each step, `window()` → `(20, 6)` array |
| `windows_from_log(log, basal_ss, history=20, horizon=0, stride=1)` | training windows from one day's log |

`windows_from_log` returns a `Windows` object:

| Field | Shape | Meaning |
|---|---|---|
| `past` | `(n, history, 6)` | the feature rows of the last hour, ending at row `now` |
| `future_basal_mult` | `(n, horizon)` | the basal multiplier actually delivered in the following steps |
| `future_bg` | `(n, horizon)` | true blood glucose in the following steps (the target) |
| `now` | `(n,)` | which log row each window ends at |

Only full windows are produced: the first one ends at row 19, after one hour. Live,
`FeatureHistory.window()` after step k equals the log window ending at row k from step 19 on. In the
first hour the live window is left-padded with its oldest row, the same way `cgm_history` is.

The `DL/` notebook has its own windowing code and does not have to switch to these functions.

## 6. `last_basal`: why the observation grew a key

The observation now has six keys:

| Key | Unit | Meaning |
|---|---|---|
| `last_basal` | U/min | basal actually delivered in the last step, **after** the safety layer; `basal_ss` right after `reset()` |

Before this, a policy knew only what it had *asked for*. But the safety layer sets basal to zero when
it predicts a low, on roughly 5% of steps of a normal day. The training logs record what was really
delivered, so a model trained on them learned "basal was 0 here". At run time the policy would have
remembered "I asked for 1×" for the same step. `last_basal` closes that gap.

At reset it equals `basal_ss` because the framework assumes the patient was on steady basal before
the day started, which is also how insulin on board is initialised.

The change is additive. Code that reads the other five keys is unaffected, and the RL observation
vector does not include it.

## 7. From prediction to dose: `PredictiveController`

```python
from glucoframe.predictive import PredictiveController

policy = PredictiveController(predict)
```

### The one function you write

```python
def predict(past, future_basal_mult, obs):
    """
    past               (n, history, 6) float32, raw (not normalised) feature rows, see §5
    future_basal_mult  (n, horizon)    float32, one candidate per row, constant over the horizon
    obs                the current observation dict (e.g. obs["basal_ss"] for a static input)
    returns            (n, horizon)    predicted true blood glucose in mg/dL
    """
```

The framework passes raw features and expects absolute mg/dL back. Normalisation, the model's target
encoding and scaling stay inside `predict`, because only the model's owner knows how it was trained.
The model can be PyTorch or plain numpy.

### What happens at each decision

1. Push the current observation into the feature history.
2. Build `n` identical copies of the last-hour window, one per candidate multiplier.
3. Call `predict` once, with all candidates in one batch.
4. Check the output: shape must be `(n, horizon)` and every value finite, otherwise `ValueError`.
5. Score each predicted curve with the cost function and pick the cheapest candidate. On a tie, pick
   the one closest to 1× (do not deviate from normal basal without a reason).
6. Return `basal_ss × chosen multiplier`. The framework then applies the safety layer and the meal
   bolus as for every other solution.

### The default cost

```
band_cost(bg) = 5 × Σ max(0, 70 − bg)  +  Σ max(0, bg − 180)
```

It is zero for a curve entirely inside 70–180, and low glucose counts five times as much as high,
matching the `tir` reward. Pass your own function as `cost=` to change it: it receives one predicted
curve (mg/dL) and returns a number.

### Arguments

| Argument | Default | Meaning |
|---|---|---|
| `predict` | | the function above |
| `candidates` | `(0, 0.5, 1, 1.5, 2)` | basal multipliers to try; must lie within 0–3× `basal_ss` |
| `horizon` | 60 | prediction length in steps (60 × 3 min = 3 h) |
| `history` | 20 | past window length in steps |
| `decide_every` | 1 | re-decide every N calls, holding the choice in between |
| `cost` | `band_cost` | curve → number, lower is better |

After each decision, `policy.multiplier`, `policy.last_costs` and `policy.last_prediction` hold what
was chosen and why. That is useful for plots of the predicted versus actual curve.

## 8. Stateful policies: `reset()` and `observe()`

`PredictiveController` remembers the last hour, so it is a *stateful* policy. Two problems follow,
and the framework now handles both.

- **Leaking between days.** The evaluator runs 30 days back to back with the same policy object.
  Without a reset, the first hour of day two would see the last hour of day one, possibly of a
  different patient. Now `run_episode` calls `policy.reset()` before every episode, if it exists.
- **Gaps in the history.** With `--decision-every 10`, the evaluator calls the policy only every 10th
  step. Now it calls `policy.observe(obs)` on the other nine, if it exists, so the history has every step.

Both hooks are optional; a plain function policy works as before. `GlucoClient.run_episode` (the HTTP
path) calls `reset()` but has no `decision_every`, so it does not need `observe()`.

The two decision intervals combine: `--decision-every 10` with `decide_every=1` decides every 10
steps, as does `--decision-every 1` with `decide_every=10`. Use one of them, not both.

## 9. The PyTorch model in `DL/`

`DL/DL_Projekt.ipynb` trains `TrajectoryNet` (`DL/trajectory_net.py`) and exports:

```
DL/output/model.pt             state dict of the chosen model
DL/output/model_config.json    encoder, features, normalisation, target scale, cost settings
```

`DL/policy.py` loads both and is the entry point for the evaluator (§4). It still runs its own MPC
loop (decides every 10 steps, quadratic cost around a target BG, candidates up to 3×). Moving it onto
`PredictiveController` only needs a `predict` wrapper around the model:

```python
def predict(past, future_basal_mult, obs):
    normalized = ...   # cgm, iob, cho with the saved training mean and std
    static = ...       # basal_ss × basalSsScale, one row per candidate
    with torch.no_grad():
        delta = model(torch.from_numpy(normalized), torch.from_numpy(future_basal_mult), static).numpy()
    return delta * config["targetScale"] + past[:, -1, 0][:, None]

policy = PredictiveController(predict, candidates=(0, 0.5, 1, 1.5, 2, 3), decide_every=10, cost=own_cost)
```

Pass the solution's own `cost` and `candidates`. With the default `band_cost` the controller is a
different policy from the one the DL results were measured with.

## 10. How it was tested

### Automated

| Test | Proves |
|---|---|
| `test_last_basal_is_the_delivered_basal` | `last_basal` equals the logged basal at every step, including steps the safety layer suspended |
| `test_live_windows_equal_windows_cut_from_the_log` | live windows and log windows are bit-identical, with random basal and the safety layer on |
| `test_feature_frame_on_baseline_csv_day` | the features work on the framework's own explore CSV |
| `test_run_episode_calls_reset_and_observe` | reset once per day; every step reaches the policy as a call or an observe |
| `test_band_cost` | the cost function's arithmetic |
| `test_controller_picks_the_candidate_that_stays_in_range` | with a toy model: 1× when in range, 2× when heading high, 0× when heading low |
| `test_controller_validates_input_and_output` | out-of-range candidates, wrong shape and NaN predictions are rejected |
| `test_controller_runs_in_the_common_evaluator` | a full evaluator run with `decide_every=5` |
| `test_torch_predictor_runs_through_the_framework` | a small PyTorch model wrapped as `predict` runs through the controller and the evaluator |

## 11. Speed

The simulator alone takes about 9 s per simulated day on a laptop CPU; the model adds one batched
`predict` call per decision. Deciding every 10 steps (30 min) instead of every step cuts the model's
share by ten. One batched call for all candidates is faster than calling the model once per candidate.

## 12. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `No module named 'pkg_resources'` | torch installed on its own | `python -m pip install "setuptools<81"` |
| `ValueError: A predict alakja ...` | `predict` returned the wrong shape | return `(n, horizon)`, one row per candidate |
| `ValueError: A predict nem véges értéket adott` | the model produced NaN or infinity | check the input normalisation |
| The policy always returns 1× | every candidate costs 0 (all predicted curves in range), so the tie rule picks 1× | expected when nothing needs correcting; check `last_prediction` |
| The policy ignores the basal plan | the model learned to ignore the `future` input, so all candidates predict the same curve | the basal-effect check in `DL/DL_Projekt.ipynb` catches this; such a model cannot dose |
| Good prediction RMSE, poor TIR | low error does not guarantee the model ranks the candidates correctly | look at the basal-effect sign, not only RMSE |

## 13. Rules

- **Never train or tune on seeds 100–102.** `DL/generate_data.py` uses seeds from 1000 up.
- **Report results with and without the safety layer** (`--no-safety`), and say which is which.
- **Use only features available at run time.** Bolus is not in the observation, and true blood
  glucose (`bg`) is the target, never an input.
- **Do not change `glucoframe/` on your own.** If you need another feature or a different cost, ask
  Boni: the observation is shared by all three solutions.
- **Keep candidates within 0–3× `basal_ss`.** The controller refuses wider ones.

## 14. Quick reference

```powershell
python -m pip install -e .[dl]
python -m pytest -q                                          # 32 passed, 1 skipped

python -m glucoframe.evaluate DL.policy:policy --name dl --out DL/output/framework_dl.csv
python -m glucoframe.evaluate DL.policy:policy_no_safety --name dl --no-safety --out DL/output/framework_dl_no_safety.csv
```

```python
from glucoframe.features import FEATURES, FeatureHistory, feature_frame, windows_from_log
from glucoframe.predictive import PredictiveController, band_cost
```

| Fact | Value |
|---|---|
| features | `cgm, iob, cho, basal_mult, tod_sin, tod_cos` |
| alignment | log row k ≡ observation after step k |
| past window | 20 steps = 1 h |
| horizon | 60 steps = 3 h |
| `predict` | `(n, 20, 6), (n, 60), obs → (n, 60)` mg/dL |
| candidates | 0, 0.5, 1, 1.5, 2 × `basal_ss` |
| cost | 5 × below 70 + above 180, summed over the curve |
| policy hooks | `reset()` per day, `observe(obs)` on non-decision steps |
| baseline | TIR 94.10, TBR70 0.31, TAR180 5.59 |
