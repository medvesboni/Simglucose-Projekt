# How glucoframe works

> **Out of date since 0.2.0.** This guide describes 0.1.x, where solutions control **basal** and the
> framework gives the meal bolus. Since 0.2.0 it is the other way round by default: solutions return
> a **bolus in units** and the framework gives steady basal. Everything below still holds with
> `control="basal"`. What changed: [BOLUS_CONTROL.md](BOLUS_CONTROL.md).

This document explains what the program does, how its parts fit together, how to set up an
environment for it, and how to test it step by step. It describes version **0.1.1**.

Magyar változat: [HOGYAN_MUKODIK.md](HOGYAN_MUKODIK.md). For a short usage reference see [README.md](../README.md). For design decisions and simglucose
pitfalls see [CLAUDE.md](../CLAUDE.md).

**Contents**

1. [The idea in one paragraph](#1-the-idea-in-one-paragraph)
2. [Background you need](#2-background-you-need)
3. [The big picture](#3-the-big-picture)
4. [One step, in detail](#4-one-step-in-detail)
5. [The rules the framework enforces](#5-the-rules-the-framework-enforces)
6. [What a controller sees and returns](#6-what-a-controller-sees-and-returns)
7. [Reward versus metrics](#7-reward-versus-metrics)
8. [How each solution plugs in](#8-how-each-solution-plugs-in)
9. [Seeds and reproducibility](#9-seeds-and-reproducibility)
10. [File by file](#10-file-by-file)
11. [Creating the environment](#11-creating-the-environment)
12. [Step-by-step testing guide](#12-step-by-step-testing-guide)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. The idea in one paragraph

Three teammates build three different controllers for a virtual Type 1 diabetes patient: a
reinforcement learning agent, a neural network, and a large language model. To compare them fairly
they must all face exactly the same patients, the same days, the same meals and the same scoring.
glucoframe is the layer that guarantees this. A controller only answers one question every three
simulated minutes — *how much basal insulin now?* — and glucoframe does everything else: it runs
the simulator, gives the meal insulin, applies a safety net, keeps the log and computes the
clinical scores.

## 2. Background you need

| Term | Meaning here |
|---|---|
| **BG** | True blood glucose in mg/dL. Only the simulator knows it. Healthy range: 70–180. |
| **CGM** | The sensor reading of glucose. It is BG plus noise. This is what a controller sees. |
| **Basal** | The slow, continuous insulin drip, given as a **rate in U/min**. This is what a controller sets. |
| **Bolus** | A one-off insulin dose for a meal. The framework gives it automatically. |
| **Hypoglycaemia** | BG under 70. Dangerous quickly; under 54 is serious. Caused by too much insulin. |
| **Hyperglycaemia** | BG over 180. Harmful over time. Caused by too little insulin. |
| **`basal_ss`** | A patient's *steady-state* basal: the rate that holds their BG flat when they are not eating. About 0.021 U/min for `adult#001`. Every dose in glucoframe is expressed relative to it. |
| **IOB** | Insulin on board: insulin already given that is still acting. |
| **Hybrid closed loop** | The controller handles basal; meals are announced and bolused separately. Commercial pumps work this way, and so does glucoframe. |

The simulator underneath is [simglucose](https://github.com/jxx123/simglucose), an open-source
implementation of the UVA/Padova model with 30 virtual patients (10 children, 10 adolescents,
10 adults). glucoframe uses the adults.

## 3. The big picture

```
RL solution ──► gym_env.py   (GlucoEnv: Gymnasium adapter, in process) ──┐
NN solution ──► baseline.py  (training CSV)  +  evaluate.py ─────────────┤
LLM solution ─► client.py ──HTTP/JSON──► api/main.py (FastAPI) ───────────┤
                                                                          ▼
                              core/   session.py · rewards.py · metrics.py
                                                                          ▼
                                                                     simglucose
```

There are three layers.

- **Core** (`glucoframe/core/`). One class, `SimSession`, plus the reward and metric functions.
  Every rule that must be identical for all solutions lives here, so that no solution can bypass it.
  The core imports nothing from the layers above it.
- **Adapters** (`gym_env.py`, `api/main.py`, `client.py`). They only translate shapes: a number in
  [-1, 1] into a basal rate, a Python dict into JSON, and so on. They contain no dosing logic.
- **Tools** (`baseline.py`, `evaluate.py`, `policies.py`). Command-line programs that run whole
  episodes and write CSV files.

Whichever door a solution comes through, it ends in the same call: `SimSession.step(basal)`.

## 4. One step, in detail

A `SimSession` is one virtual patient living through one episode (by default 24 hours starting at
midnight). Time moves in **steps of 3 minutes**, because that is how often the simulated Dexcom
sensor reports. One day is 480 steps.

When a controller calls `session.step(basal)`, this happens in order:

1. **Validate the input.** `basal` is converted to a float. NaN or infinity raises `ValueError`, so a
   broken controller fails loudly. A negative value is clamped to 0, as a real pump would do.
2. **Refuse if the episode is over.** After termination or the time limit, `step()` raises
   `RuntimeError` until `reset()` is called.
3. **Compute the meal bolus.** If `hybrid_bolus` is on, simglucose's basal-bolus controller looks at
   the *previous* step. If the patient was eating, it returns a bolus sized from the carbs and the
   patient's carb ratio, plus a correction if glucose is above 150. Because meals are eaten at
   5 g/min over several steps, the bolus arrives in parts, one step behind the eating. This is
   intended.
4. **Apply the safety layer.** If `safety` is on, the basal is capped at 5 × `basal_ss`, and then set
   to 0 if a linear 30-minute forecast of CGM falls under 80 mg/dL (see §5).
5. **Advance the simulator.** simglucose integrates the patient model for 3 minutes with that basal
   and bolus, then returns the new CGM reading, the true BG, and a reward.
6. **Update the bookkeeping.** The step counter `t` goes up by one. The CGM reading and the insulin
   delivered are appended to their histories.
7. **Write a log row**: time, BG, CGM, carbs eaten, basal, bolus, reward, risk, whether safety fired,
   and IOB.
8. **Decide whether the episode ends.** `terminated` is true if BG left the survivable range (under
   10 or over 600). `truncated` is true when the configured number of hours has elapsed.
9. **Return** `(observation, reward, terminated, truncated, info)` — the same five values a
   Gymnasium environment returns.

## 5. The rules the framework enforces

### Meal bolus (hybrid loop)

The controller never has to guess meals. The framework boluses for them using simglucose's standard
rule. This is why the reference controller, which simply returns `basal_ss`, already performs well:
together with the automatic bolus it *is* the classic basal-bolus therapy. Turn it off with
`hybrid_bolus=False` to study a fully closed loop.

### Safety layer

On by default, switchable with `safety=False`. Two rules:

- **Cap**: basal can never exceed 5 × `basal_ss`.
- **Predictive suspend**: take the last two CGM readings, extend the line 30 minutes ahead, and if
  it lands under 80 mg/dL, deliver no basal for this step.

The layer is deliberately conservative. Under plain steady basal it still suspends on roughly 5% of
steps, mostly while glucose is falling after a meal. That costs about half a point of time in range
on the baseline, and in exchange it halves time below 70. When a controller overdoses badly, the
difference is large (you will see this yourself in test step 6). Final results are reported both
with and without it, so the layer cannot hide a bad controller.

### Insulin on board

`iob` is a simple estimate: every unit delivered (basal and bolus) counts fully at first and fades
linearly to zero over 4 hours. The history starts pre-filled with steady basal, so IOB begins at its
resting level (about 2.5 U for `adult#001`) instead of climbing from zero. Anything above that level
means extra insulin is still working.

### Time limit and termination

simglucose itself never stops. glucoframe adds the time limit, and locks the session when it ends,
so that every result covers exactly the same window.

### Relative dosing

The insulin pump in the simulator accepts up to 30 U/min, about 1,400 times an adult's basal. No
learning agent is ever shown that range. The RL adapter maps its action to between a third and
three times `basal_ss`, and the safety cap sits at five times.

## 6. What a controller sees and returns

After every step the controller receives an **observation**, a dict with five keys:

| Key | Unit | Meaning |
|---|---|---|
| `cgm_history` | mg/dL, list of 20 | the last hour of sensor readings, oldest first; padded with the first value early in the day |
| `iob` | U | insulin on board |
| `cho` | g | carbs eaten during the last step; non-zero means a meal is in progress |
| `minute_of_day` | 0–1439 | the simulated clock |
| `basal_ss` | U/min | this patient's steady-state basal |

It returns **one float: basal in U/min**. That is the whole contract:

```python
def policy(obs: dict) -> float:
    return obs["basal_ss"]
```

Note that the controller never sees true BG — only the noisy CGM, as in real life.

## 7. Reward versus metrics

These are two different things and are easy to confuse.

**Reward** is a number returned by every step. Only the RL agent uses it, to learn. It is computed
from **CGM**. Two are available, chosen per session:

- `risk_diff` (default): previous risk minus current risk. Positive when the patient moved towards
  safety. Its weakness: summed over a day it collapses to roughly *start risk − end risk*.
- `tir`: +1 in range, −1 above 180, −5 below 70.

**Metrics** are how every solution is judged. They are computed at the end from **true BG**:

| Metric | Meaning | Clinical target |
|---|---|---|
| `TIR` | % of time at 70–180 | > 70% |
| `TBR70` | % of time below 70 | < 4% |
| `TBR54` | % of time below 54 | < 1% |
| `TAR180` | % of time above 180 | < 25% |
| `TAR250` | % of time above 250 | |
| `mean_bg` | mean glucose | |
| `CV` | variability, std / mean in % | ≤ 36% |
| `LBGI`, `HBGI`, `RI` | low, high and total risk index | lower is better |

The targets come from the 2019 international consensus on CGM metrics.

## 8. How each solution plugs in

### Reinforcement learning — `GlucoEnv`

`GlucoEnv` makes a session look like a standard Gymnasium environment, so stable-baselines3 can
train on it. It runs in the same process as the core (no HTTP), which keeps it fast.

- **Action**: one number `a` in [-1, 1], turned into `basal = basal_ss × 3^a`. So 0 means "the
  patient's own basal".
- **Observation**: the dict flattened to 24 floats — the 20 CGM values divided by 100, `iob`,
  `cho` divided by 10, and the time of day as a sine and a cosine (so 23:57 and 00:00 are neighbours).
- **A new day every episode**: each `reset()` draws a seed from a pool (default 0–99) and builds a
  fresh session. Without this the agent would memorise a single day.
- **`as_policy(model)`** wraps a trained model into the `policy(obs)` form, so it can be scored by
  the common evaluator.

### Neural network — `baseline.py`

The NN does not learn from reward; it learns from data. `baseline.py --explore` produces that data:
it runs days in which basal is set to a random value between a third and three times `basal_ss`
every 30 minutes, with safety off, and logs every step to CSV. The teammate trains a glucose
predictor on that CSV, wraps it with a dosing rule as a `policy(obs)` function, and evaluates it.

### LLM — the REST API and `GlucoClient`

`api/main.py` exposes the session over HTTP: create a session, step it, read metrics and history,
delete it. Sessions are kept in a dict in server memory, which is why the server must run with a
single worker. `GlucoClient` wraps those calls so the teammate writes Python, not HTTP.

### Everyone — `evaluate.py`

The common evaluator takes any `policy(obs)` function and runs it on the fixed test set:
adults 1–10 × seeds 100, 101, 102 × 24 hours = 30 simulated days. It writes one row of metrics per
day. `--decision-every 10` asks the policy only every 30 minutes and holds its answer in between,
which is how the LLM is meant to run.

## 9. Seeds and reproducibility

A session's `seed` controls two things: the random meal schedule and the sensor noise. The same
patient with the same seed always produces exactly the same day. That is what makes a comparison
between controllers meaningful — any difference in the result comes from the controller.

Seeds **100, 101 and 102 are reserved for the evaluator**. Training or tuning on them would be
cheating in the same way as training on a test set, so `GlucoEnv` and `baseline.py` refuse them.

Every session starts at midnight, because the simulator schedules meals in minutes since midnight.

## 10. File by file

| File | What is in it |
|---|---|
| `glucoframe/core/session.py` | `SimSession` (the whole simulation loop and its rules), `run_episode` (runs one episode with a policy), and the constants: patient list, safety limits, reserved seeds |
| `glucoframe/core/rewards.py` | `tir_reward` and the `REWARDS` lookup |
| `glucoframe/core/metrics.py` | `glucose_metrics(bg)` |
| `glucoframe/gym_env.py` | `GlucoEnv`, `as_policy` |
| `glucoframe/api/main.py` | FastAPI app, request models `CreateSession` and `StepRequest`, eight endpoints |
| `glucoframe/client.py` | `GlucoClient` |
| `glucoframe/baseline.py` | baseline and explore data generator (CLI) |
| `glucoframe/evaluate.py` | common evaluator (CLI) |
| `glucoframe/policies.py` | reference policies `steady` and `zero` |
| `tests/` | 27 automated tests (4 of them need the RL extras) |
| `examples/` | starter scripts for the RL solution: `train_ppo.py`, `ppo_policy.py` |
| `first_sim.py` | a bare simglucose run without glucoframe, for comparison |

---

## 11. Creating the environment

You need **Python 3.11**. Check with `py -0` on Windows (it lists installed versions) or
`python3.11 --version` on Linux/macOS.

### Windows (PowerShell)

Run these from the project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

If activation is blocked with a message about execution policy, run this once in the same window
and try again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Your prompt now starts with `(.venv)`. Every new terminal needs the `Activate.ps1` line again.

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Notes

- `pip install -e .` installs glucoframe in *editable* mode together with its dependencies. Edits to
  the code take effect immediately, with no reinstall.
- **For reinforcement learning** use `python -m pip install -e .[rl]` instead. It adds
  stable-baselines3 and PyTorch (a large download).
- **Never install stable-baselines3 or torch on their own.** That upgrades setuptools past version
  80 and simglucose stops importing. Always go through `.[rl]`.
- **OneDrive**: this project folder is synced by OneDrive, and a `.venv` holds tens of thousands of
  small files. If syncing becomes slow or files get locked, create the environment elsewhere and
  point it at the project:

  ```powershell
  py -3.11 -m venv C:\venvs\glucoframe
  C:\venvs\glucoframe\Scripts\Activate.ps1
  python -m pip install -e .
  ```

- In VS Code, pick the interpreter with *Python: Select Interpreter* and choose the `.venv` one.
- `.venv/`, `data/` and `results/` are in `.gitignore`, so nothing you generate below gets committed.

---

## 12. Step-by-step testing guide

Do the steps in order, in a terminal with the environment activated, from the project folder.
Each step says what to run and what you should see. The numbers were measured on Windows with
Python 3.11 and are reproducible; timings depend on your machine (about 9 seconds per simulated day).

### Step 1 — The automated tests

```powershell
python -m pytest -q
```

**Expect:** `23 passed, 1 skipped` in about 10 seconds, or `27 passed` in about 25 seconds if you installed `.[rl]`. Two warnings about an infinite observation space are normal.

If this fails with `ModuleNotFoundError: No module named 'pkg_resources'`, see §13.

### Step 2 — The raw simulator, without glucoframe

```powershell
python first_sim.py
```

**Expect:** a small statistics table, ending with `TIR %: 88.1`. This proves simglucose itself works.

### Step 3 — One day through the core

Create a file `try_it.py` in the project folder with this content:

```python
from glucoframe.core.session import SimSession

s = SimSession("adult#001", seed=0, hours=24)
obs = s.reset()
print("observation keys:", sorted(obs))
print("iob at start:", round(obs["iob"], 2), "| basal_ss:", round(obs["basal_ss"], 4))

done = False
while not done:
    obs, reward, terminated, truncated, info = s.step(obs["basal_ss"])
    done = terminated or truncated

print("steps:", s.t, "| terminated:", terminated, "| truncated:", truncated)
print({k: round(v, 1) for k, v in s.metrics().items()})

log = s.history()
print("log rows:", len(log), "| safety suspends:", int(log.safety_triggered.sum()),
      "| bolus total U:", round(log.bolus.sum(), 1), "| carbs g:", round(log.cho.sum(), 1))
log.to_csv("data_try.csv", index=False)

try:
    s.step(0.02)
except RuntimeError as e:
    print("stepping a finished episode ->", e)
```

```powershell
python try_it.py
```

**Expect:**

```
observation keys: ['basal_ss', 'cgm_history', 'cho', 'iob', 'minute_of_day']
iob at start: 2.5 | basal_ss: 0.0211
steps: 480 | terminated: False | truncated: True
{'TIR': 96.9, 'TBR70': 0.0, 'TBR54': 0.0, 'TAR180': 3.1, 'TAR250': 0.0, 'mean_bg': 132.3, 'CV': 17.0, 'LBGI': 0.4, 'HBGI': 2.2, 'RI': 2.6}
log rows: 480 | safety suspends: 39 | bolus total U: 29.5 | carbs g: 221.0
stepping a finished episode -> Az epizód véget ért, előbb reset() kell
```

What this shows: the day ran its full 480 steps and ended by the time limit; the framework gave
29.5 U of meal bolus for 221 g of carbs without the controller asking; the safety layer stepped in
39 times; and a finished session cannot be stepped.

Open `data_try.csv` in Excel or VS Code to see the per-step log. **Run the script a second time**:
every number must be identical. That is reproducibility.

### Step 4 — The same day is a different day with another seed

In `try_it.py`, change `seed=0` to `seed=1` and run again.

**Expect:** different metrics and a different carbs total. Change it back and the original numbers return.

### Step 5 — Invalid input is rejected

Add these lines at the end of `try_it.py` and run it:

```python
s.reset()
try:
    s.step(float("nan"))
except ValueError as e:
    print("NaN ->", e)
s.step(-1.0)
print("negative basal was logged as:", s.history().basal.iloc[-1])
try:
    SimSession("adult#099")
except ValueError as e:
    print("unknown patient ->", e)
```

**Expect:** a `ValueError` message for NaN, `negative basal was logged as: 0.0`, and a `ValueError`
for the unknown patient.

### Step 6 — See the safety layer earn its place

Replace the contents of `try_it.py` with:

```python
from glucoframe.core.session import SimSession

for safety in (True, False):
    s = SimSession("adult#001", seed=0, hours=12, safety=safety)
    obs = s.reset()
    done = False
    while not done:
        obs, _, terminated, truncated, _ = s.step(3 * obs["basal_ss"])   # deliberate overdose
        done = terminated or truncated
    log = s.history()
    print("safety", safety, "| time below 70:", round(s.metrics()["TBR70"], 1), "%",
          "| lowest BG:", round(log.bg.min(), 1), "| suspends:", int(log.safety_triggered.sum()))
```

**Expect:**

```
safety True | time below 70: 8.8 % | lowest BG: 59.1 | suspends: 70
safety False | time below 70: 22.5 % | lowest BG: 36.5 | suspends: 0
```

A controller that triples the basal sends the patient to 36 mg/dL without the safety layer. With it,
the low is far shallower. This is also why results are reported both ways.

### Step 7 — The baseline data generator

```powershell
python -m glucoframe.baseline --patients adult#001 --seeds 0 --hours 2 --out data/try.csv
```

**Expect:** the line `adult#001 0 TIR=100.0% TBR70=0.0%`, and two new files: `data/try.csv` (40 rows,
with the columns `time, bg, cgm, cho, basal, bolus, reward, risk, safety_triggered, iob, patient,
seed, controller`) and `data/try_metrics.csv`.

Now the explore mode, which the NN trains on:

```powershell
python -m glucoframe.baseline --explore --patients adult#001 --seeds 0 --hours 6 --out data/try_explore.csv
```

**Expect:** in `data/try_explore.csv` the `basal` column changes every 10 rows and the `controller`
column says `explore`.

And the guard on reserved seeds:

```powershell
python -m glucoframe.baseline --seeds 100
```

**Expect:** it refuses, with an error ending in `... a tesztkészletnek vannak fenntartva (evaluate.py)`.

### Step 8 — The Gymnasium environment

Replace the contents of `try_it.py` with:

```python
from glucoframe.gym_env import GlucoEnv

env = GlucoEnv(seed=0, hours=1)
for _ in range(3):
    vec, info = env.reset()
    print(vec.shape, info)

vec, reward, terminated, truncated, info = env.step(env.action_space.sample())
print("after one step:", vec.shape, "| time:", info["time"])

try:
    GlucoEnv(seed_pool=[100])
except ValueError as e:
    print("reserved seed ->", e)
```

**Expect:**

```
(24,) {'patient': 'adult#001', 'seed': 85}
(24,) {'patient': 'adult#001', 'seed': 63}
(24,) {'patient': 'adult#001', 'seed': 51}
after one step: (24,) | time: 2026-01-01T00:03:00
reserved seed -> A seed_pool üres, vagy tesztre fenntartott seedet tartalmaz: [100]
```

Three resets, three different days. Run it again and you get 85, 63, 51 again, because the draw is
seeded by `seed=0`.

*Only if you installed `.[rl]`:* a two-minute training smoke test. Replace the file with:

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from glucoframe.gym_env import GlucoEnv, as_policy
from glucoframe import evaluate

check_env(GlucoEnv(hours=2))
model = PPO("MlpPolicy", GlucoEnv(seed=0, reward="tir"), n_steps=500, batch_size=100, seed=0, verbose=1)
model.learn(total_timesteps=2000)
print(evaluate.evaluate(as_policy(model), "ppo-smoke", patients=["adult#001"], seeds=[5], hours=6))
```

**Expect:** training tables printed by SB3, no errors, and a one-row result table at the end.
2,000 steps is far too few to learn anything; the point is that the pipeline runs end to end.

### Step 9 — The REST API

Start the server and leave it running:

```powershell
uvicorn glucoframe.api.main:app --port 8000 --workers 1
```

**Expect:** `Uvicorn running on http://127.0.0.1:8000`.

Open <http://localhost:8000/docs> in a browser. This is the interactive Swagger page. Try, in order:

1. `GET /health` → **Execute** → `{"status": "ok", "sessions": 0}`.
2. `GET /patients` → a list of 30 names.
3. `POST /sessions` with the default body → copy the `session_id` from the response.
4. `POST /sessions/{session_id}/step` with body `{"basal": 0.02}` → an observation, a reward and
   `"truncated": false`.
5. The same call with `{"basal": -1}` → status **422** (validation error).
6. `GET /sessions/{session_id}/metrics` → the metrics dict.
7. `DELETE /sessions/{session_id}` → then `GET /health` shows `"sessions": 0` again.

Then the Python client. Open a **second** terminal, activate the environment, replace `try_it.py` with:

```python
from glucoframe.client import GlucoClient

client = GlucoClient("http://localhost:8000")
print(len(client.patients()), "patients")
metrics = client.run_episode(lambda obs: obs["basal_ss"], patient="adult#001", seed=0, hours=6)
print({k: round(v, 1) for k, v in metrics.items()})
```

**Expect:** `30 patients`, then after a few seconds
`{'TIR': 100.0, 'TBR70': 0.0, 'TBR54': 0.0, 'TAR180': 0.0, 'TAR250': 0.0, 'mean_bg': 139.3, 'CV': 0.5, 'LBGI': 0.0, 'HBGI': 1.6, 'RI': 1.6}`.

Stop the server with `Ctrl+C` in the first terminal.

### Step 10 — The common evaluator on the full test set

This is the real thing: 30 simulated days. It takes about 5 minutes.

```powershell
python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --out results/baseline.csv
```

**Expect:**

```
TIR       94.10
TBR70      0.31
TBR54      0.00
TAR180     5.59
CV        17.41
RI         3.98
```

and `results/baseline.csv` with 30 rows, one per patient and seed. If you get exactly these numbers,
your installation behaves identically to everyone else's.

The same without the safety layer:

```powershell
python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --no-safety --out results/baseline_nosafety.csv
```

**Expect:** `TIR 94.72`, `TBR70 0.64`, `TBR54 0.00`, `TAR180 4.65`, `CV 18.50`, `RI 4.19`.

### Step 11 — Clean up

Delete `try_it.py` and `data_try.csv`. The `data/` and `results/` folders are ignored by git; delete
them or keep them as you like. Confirm nothing unintended is pending:

```powershell
git status --short
```

**Expect:** no output, apart from files you changed on purpose.

### Checklist

- [ ] Step 1: all tests pass (23 + 1 skipped, or 27 with `.[rl]`)
- [ ] Step 2: raw simulator gives TIR 88.1
- [ ] Step 3: one day gives TIR 96.9, twice in a row
- [ ] Step 4: another seed gives another day
- [ ] Step 5: NaN, negative basal and unknown patient are handled
- [ ] Step 6: safety layer reduces time below 70 from 22.5% to 8.8%
- [ ] Step 7: baseline and explore CSVs written; seed 100 refused
- [ ] Step 8: three resets give three different days
- [ ] Step 9: API answers in Swagger and through the client
- [ ] Step 10: baseline on the test set gives TIR 94.10

---

## 13. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'pkg_resources'` | setuptools 81 or newer is installed; simglucose needs the older one | `python -m pip install "setuptools<81"` |
| `ModuleNotFoundError: No module named 'glucoframe'` | the environment is not activated, or the install step was skipped | activate it, then `python -m pip install -e .` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell execution policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` |
| `python` opens the Microsoft Store or is version 3.10 | the environment is not activated | activate it; check with `python --version` (must say 3.11) |
| `RuntimeError: Az epizód véget ért, előbb reset() kell` | `step()` was called after the episode ended | call `reset()`, or stop the loop on `terminated or truncated` |
| `ValueError: A bázis nem véges szám` | the controller returned NaN or infinity | fix the controller; this is a bug on its side |
| `ODE solver failed` followed by a crash | an extreme input reached the simulator | should not happen through `SimSession`; report it with the patient, seed and basal value |
| API returns **409** on step | the session's episode is over | `POST /sessions/{id}/reset` or create a new session |
| API returns **404** | unknown session id, for example after a server restart (sessions live in memory) | create a new session |
| API returns **500** on `GET /metrics` | metrics were requested before the first step (known issue, planned for v0.2) | step at least once first |
| Address already in use when starting uvicorn | another server is still running on port 8000 | stop it, or use `--port 8001` and pass that URL to `GlucoClient` |
| Everything is slow or files are locked | OneDrive is syncing `.venv` | move the environment outside OneDrive (see §11) |
