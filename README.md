# glucoframe

Shared framework for comparing blood glucose controllers for Type 1 diabetes in simulation
(Óbuda University, NIK group project). It wraps [simglucose](https://github.com/jxx123/simglucose)
so that every solution — RL, neural network, LLM — runs under identical conditions: same patients,
same seeds, same meals, same meal bolus, same safety layer, same metrics.

A solution only decides one number every 3 minutes: the **basal insulin rate in U/min**.
The framework does the rest.

For a detailed explanation of how it works and a step-by-step testing guide, see
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) (magyarul: [docs/HOGYAN_MUKODIK.md](docs/HOGYAN_MUKODIK.md)).

## Install

Python 3.11 is required.

```bash
git clone https://github.com/medvesboni/Simglucose-Projekt.git
cd Simglucose-Projekt
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e .                  # RL teammate: pip install -e .[rl]
python -m pytest -q               # 31 passed, 2 skipped (all 38 with .[rl] and .[dl])
```

> **Do not `pip install stable-baselines3` (or torch) on its own.** It upgrades setuptools to 81+,
> which removes `pkg_resources`, and simglucose then fails with `ModuleNotFoundError`.
> Always install through `pip install -e .[rl]` or `pip install -r requirements-rl.txt`,
> which keep `setuptools<81`. If it already happened: `pip install "setuptools<81"`.

Keep the virtual environment outside OneDrive/Dropbox folders if you can.

## Quickstart

```python
from glucoframe.core.session import SimSession

s = SimSession("adult#001", seed=0, hours=24)
obs = s.reset()
done = False
while not done:
    basal = obs["basal_ss"]                    # your controller goes here (U/min)
    obs, reward, terminated, truncated, info = s.step(basal)
    done = terminated or truncated

print(s.metrics())                             # TIR, TBR70, TBR54, TAR180, TAR250, mean_bg, CV, LBGI, HBGI, RI
s.history().to_csv("day.csv", index=False)     # one row per 3-minute step
```

One step is 3 minutes; one day is 480 steps. After the episode ends, `step()` raises until you `reset()`.

### What your controller sees

| Key | Unit | Meaning |
|---|---|---|
| `cgm_history` | mg/dL, 20 floats | last hour of sensor readings, oldest first |
| `iob` | U | insulin on board (basal + bolus), linear decay over 4 hours; about 2.5 U at rest for an adult |
| `cho` | g | carbs eaten during the last step (meal signal) |
| `minute_of_day` | 0–1439 | simulated clock |
| `basal_ss` | U/min | this patient's steady-state basal (adult#001 ≈ 0.0211) |
| `last_basal` | U/min | basal actually delivered in the last step, after the safety layer (`basal_ss` at the start) |

### What the framework does for you

- **Meal bolus** (hybrid loop): given automatically by simglucose's basal-bolus rule. You control basal only.
- **Safety layer** (on by default): caps basal at 5 × `basal_ss` and suspends it when a linear
  30-minute CGM forecast falls under 80 mg/dL. Switch off with `safety=False`; final results are reported both ways.
- **Input checks**: negative basal becomes 0; NaN or infinity raises `ValueError`.

## The policy interface

Every solution is, in the end, one function:

```python
def policy(obs: dict) -> float:    # basal in U/min
    return obs["basal_ss"]
```

Score it on the fixed test set (10 adults × seeds 100–102 × 24 h):

```bash
python -m glucoframe.evaluate my_package.my_module:policy --name my-solution --out results/mine.csv
python -m glucoframe.evaluate my_package.my_module:policy --name my-solution --no-safety --out results/mine_nosafety.csv
python -m glucoframe.evaluate my_package.my_module:policy --name llm --decision-every 10   # decide every 30 min
```

**Seeds 100, 101 and 102 are reserved for this evaluator. Never train or tune on them.**
`GlucoEnv` and `baseline.py` refuse them.

## RL: `GlucoEnv`

Full guide for the RL solution: [docs/RL_GUIDE.md](docs/RL_GUIDE.md).

```python
from stable_baselines3 import PPO
from glucoframe.gym_env import GlucoEnv, as_policy

env = GlucoEnv(patient="adult#001", reward="tir")           # every episode is a new day from seeds 0..99
model = PPO("MlpPolicy", env, seed=0, verbose=1)
model.learn(total_timesteps=100_000)
model.save("models/ppo")

policy = as_policy(model)          # -> policy(obs), usable with glucoframe.evaluate
```

- **Action**: one number in [-1, 1], mapped to `basal = basal_ss * 3 ** a`. So 0 is the patient's own
  basal, -1 a third of it, +1 three times it.
- **Observation**: 24 floats — `cgm_history / 100` (20), `iob`, `cho / 10`, `sin` and `cos` of the time of day.
- **Days**: each `reset()` draws a seed from `seed_pool` (default 0–99) and a patient from `patients`.
  `seed=` (or `reset(seed=...)`) seeds that draw, so a whole training run is reproducible from one number.
  With no seed at all the draw is random, so parallel environments never play the same days.
  For a fixed day while debugging: `GlucoEnv(seed_pool=[3])`. For validation use seeds outside both
  the training pool and 100–102, e.g. 200–209.
- **Parallel environments**: build them with SB3's `make_vec_env`, which gives each one its own seed:

  ```python
  from stable_baselines3.common.env_util import make_vec_env
  from stable_baselines3.common.vec_env import SubprocVecEnv

  env = make_vec_env(GlucoEnv, n_envs=4, seed=0, env_kwargs=dict(reward="tir"), vec_env_cls=SubprocVecEnv)
  ```

  On Windows, `SubprocVecEnv` needs the script body under `if __name__ == "__main__":`.
- **`VecNormalize`**: if you train with it, pass it to the evaluator wrapper too —
  `as_policy(model, vec_normalize=venv)` — or the model is scored on un-normalised observations.
- **Starter scripts**: `python examples/train_ppo.py --steps 100000 --envs 4 --out models/ppo` trains and
  prints validation metrics; `python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo`
  scores the saved model on the test set.
- **Reward**: `reward="risk_diff"` (simglucose default) or `"tir"` (+1 in range, −1 high, −5 low).
  Note that `risk_diff` is a difference of consecutive risks, so over an episode it sums to roughly
  *start risk − end risk* and says little about what happened in between. Compare it with `tir` early.
- To evaluate, put `policy = as_policy(PPO.load("models/ppo"))` in a module and pass it to `glucoframe.evaluate`.

Speed: about 18 ms per step on a laptop CPU, so 100,000 steps take roughly 35 minutes on one environment.

## Training data and baseline (NN)

```bash
python -m glucoframe.baseline --out data/baseline.csv                                  # 10 adults × seeds 0,1,2
python -m glucoframe.baseline --explore --seeds 0 1 2 3 4 5 6 7 8 9 --out data/explore.csv
```

`--explore` draws a random basal between `basal_ss / 3` and `3 × basal_ss` every 30 minutes with the
safety layer off, so the data shows what bad dosing does. CSV columns:
`time, bg, cgm, cho, basal, bolus, reward, risk, safety_triggered, iob, patient, seed, controller`
(`basal` in U/min; `bolus` and `cho` are per-step totals in U and g).

## Deep learning: predictor + dosing (NN)

Full guide: [docs/DL_GUIDE.md](docs/DL_GUIDE.md).

The NN solution learns a glucose **predictor** from the CSV logs; the framework turns it into a
policy. Install the extras with `pip install -e .[dl]` (Keras 3 + torch; never install them on their own).

- **Same features in training and at run time.** `glucoframe.features` builds the feature rows
  `cgm, iob, cho, basal_mult, tod_sin, tod_cos` from a log (`feature_frame`, `windows_from_log`) and
  live from observations (`FeatureHistory`). A test guarantees the two are bit-identical, including
  steps where the safety layer suspended basal (`basal_mult` is the *delivered* basal).
- **Predictor → policy.** `glucoframe.predictive.PredictiveController(predict)` tries candidate basal
  multipliers `(0, 0.5, 1, 1.5, 2)`, asks your model for the next 3 hours of BG for each, and picks
  the one that stays best inside 70–180 mg/dL. You only write

  ```python
  def predict(past, future_basal_mult, obs):   # (n, 20, 6), (n, 60) -> (n, 60) BG in mg/dL
      ...
  ```

  Normalisation and output scaling are yours; the framework passes raw features.
- **Stateful policies** may define `reset()` (called before every episode) and `observe(obs)` (called
  on steps where they do not decide), so history never leaks between patients and never has gaps.
- **Keras models from the `feature/DL` layout** (`model.keras` + `config.json`):

  ```bash
  $env:DL_MODEL = "DL/saved_models/gru_s1"
  python -m glucoframe.evaluate examples.dl_policy:policy --name dl --out results/dl.csv
  ```

## REST API (LLM)

```bash
uvicorn glucoframe.api.main:app --port 8000 --workers 1      # Swagger UI at http://localhost:8000/docs
```

```python
from glucoframe.client import GlucoClient

client = GlucoClient("http://localhost:8000")
metrics = client.run_episode(lambda obs: obs["basal_ss"], patient="adult#001", seed=0)
```

Sessions live in server memory, so run exactly one worker. The API and client get their own
polish in v0.2.

## Baseline to beat

Basal-bolus baseline on the test set (`glucoframe.policies:steady`):

| | TIR | TBR<70 | TBR<54 | TAR>180 | CV | RI |
|---|---|---|---|---|---|---|
| with safety | 94.1% | 0.31% | 0% | 5.6% | 17.4% | 3.98 |
| without safety | 94.7% | 0.64% | 0% | 4.7% | 18.5% | 4.19 |

The safety layer halves time below 70 mg/dL and costs about 1 point of time above 180.

The baseline is strong. A solution that does worse is acceptable if the result is analysed honestly.

## Layout

```
glucoframe/
  core/session.py    SimSession, run_episode: every shared rule lives here
  core/rewards.py    risk_diff, tir
  core/metrics.py    clinical metrics from true BG
  gym_env.py         GlucoEnv, as_policy (RL)
  features.py        feature rows/windows, identical from logs and live (DL)
  predictive.py      PredictiveController: predictor -> dosing policy (DL)
  api/main.py        FastAPI app
  client.py          GlucoClient
  baseline.py        baseline + explore CSV generator
  evaluate.py        common evaluator on the fixed test set
  policies.py        reference policies: steady, zero
tests/               pytest suite
first_sim.py         raw simglucose example without glucoframe
```

Contracts (observation keys, CSV columns, policy signature, API shapes) only change with a version
bump and a note to the team. See `CLAUDE.md` for design decisions and simglucose pitfalls.
