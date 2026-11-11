# RL guide: training a PPO agent on glucoframe

> **Changed in 0.2.0.** By default the agent now controls the **bolus**: action `a` in [-1, 1] means
> `bolus = max(0, a) × 15 g / carb_ratio` units, and the framework gives steady basal. This guide
> was written for basal control; it still applies word for word with `GlucoEnv(..., control="basal")`
> and `python -m glucoframe.evaluate ... --control basal`. Models trained before 0.2.0 are basal
> models and must be evaluated with `--control basal`. Details: [BOLUS_CONTROL.md](BOLUS_CONTROL.md).

This guide is for the teammate building the reinforcement learning solution. It says what you
need to do, in order, and explains how every part of the framework you will touch works.
It describes glucoframe **0.1.1**.

You do not need to read the framework's source to get started. If you want the wider picture,
see [HOW_IT_WORKS.md](HOW_IT_WORKS.md) (magyarul: [HOGYAN_MUKODIK.md](HOGYAN_MUKODIK.md)).

**Contents**

1. [Your job in one paragraph](#1-your-job-in-one-paragraph)
2. [What you need to do, in order](#2-what-you-need-to-do-in-order)
3. [Setup](#3-setup)
4. [First run: ten minutes to a scored model](#4-first-run-ten-minutes-to-a-scored-model)
5. [How the environment works](#5-how-the-environment-works)
6. [What the framework does behind your back](#6-what-the-framework-does-behind-your-back)
7. [Rewards](#7-rewards)
8. [Seeds: training, validation, test](#8-seeds-training-validation-test)
9. [Parallel environments and reproducibility](#9-parallel-environments-and-reproducibility)
10. [Evaluating your agent](#10-evaluating-your-agent)
11. [Things worth experimenting with](#11-things-worth-experimenting-with)
12. [Pitfalls](#12-pitfalls)
13. [Rules](#13-rules)
14. [Quick reference](#14-quick-reference)

---

## 1. Your job in one paragraph

You train a PPO agent (stable-baselines3) that controls the **basal insulin rate** of a virtual
Type 1 diabetes patient. Every 3 simulated minutes the agent sees the last hour of glucose sensor
readings plus a few extras, and outputs one number. The framework turns that number into a basal
rate, gives the meal insulin itself, applies a safety net, and computes the clinical scores. Your
result goes into one table next to the neural network solution, the LLM solution and the
basal-bolus baseline, all measured under identical conditions. Yours is the only solution that
learns from the reward signal.

**The bar:** it does not need to beat the baseline. It needs to run end to end, be reproducible,
and be analysed honestly. The baseline is strong (time in range 94.1%), so doing worse is expected
and fine, as long as you can explain what happened.

## 2. What you need to do, in order

| # | Task | Done when | Target date |
|---|---|---|---|
| 1 | Install the framework with the RL extras and run the tests | `27 passed` | now |
| 2 | Run the starter training script once, unchanged | a model file and a validation printout | now |
| 3 | Score that model with the common evaluator | six numbers printed, a CSV written | now |
| 4 | Train properly on one patient (`adult#001`), compare the two rewards | a learning curve and validation metrics for each | before 2026-11-06 |
| 5 | Tune on **validation** seeds only: reward, training length, hyperparameters, observation normalisation | you can say which choice helped and by how much | before 2026-11-06 |
| 6 | **Mentor checkpoint**: the agent runs on at least one patient through the framework | steps 1–4 done | 2026-11-06 |
| 7 | Decide whether to train on several adults | a short justification either way | mid November |
| 8 | Final evaluation on the test set, **with and without** the safety layer | two result CSVs | before 2026-11-27 |
| 9 | **Code freeze**; hand over model file, policy module, the two CSVs and a few lines on how it was trained | results in the shared table | 2026-11-27 |
| 10 | Your slides: approach, learning curve, results, what went wrong | rehearsal | 2026-12-11 |

What you hand over at the end:

- the trained model file (`.zip`), and the `VecNormalize` statistics file if you used one;
- a small Python module exposing `policy` (see §10);
- `results/ppo.csv` and `results/ppo_nosafety.csv` from the common evaluator;
- the exact command and seed that produced the model.

## 3. Setup

Python **3.11** is required.

```powershell
git clone https://github.com/medvesboni/Simglucose-Projekt.git
cd Simglucose-Projekt
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .[rl]
python -m pytest -q
```

Linux/macOS: `python3.11 -m venv .venv && source .venv/bin/activate`, then the same two last lines.

**Expect:** `27 passed` in about 25 seconds.

Three things that will save you an afternoon:

- **Always install through `.[rl]`.** Running `pip install stable-baselines3` or `pip install torch`
  on its own upgrades setuptools past version 80, and simglucose then fails with
  `ModuleNotFoundError: No module named 'pkg_resources'`. The fix if it happens:
  `python -m pip install "setuptools<81"`.
- **Always `import gymnasium as gym`**, never `import gym`. An ancient `gym` 0.9.4 is installed as a
  dependency of the simulator and is not what SB3 uses.
- If PowerShell refuses to run `Activate.ps1`:
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`.

On Linux, `pip` pulls the CUDA build of torch, which is several gigabytes. A GPU does not help here
(the simulator is the bottleneck, see §9), so you can add
`--extra-index-url https://download.pytorch.org/whl/cpu` to the install command for the small CPU build.

## 4. First run: ten minutes to a scored model

Do this once, unchanged, before writing any code of your own.

**Train** (about 2 minutes; 2 parallel environments, one PPO update):

```powershell
python examples/train_ppo.py --steps 2000 --envs 2 --out models/ppo_smoke
```

You will see SB3's training table, then validation metrics on three days the agent never trained on.
Something like this (your exact numbers may differ slightly):

```
Validáció (adult#001, seedek [200, 201, 202]):
TIR       89.79
TBR70      0.90
TBR54      0.00
TAR180     9.31
CV        18.31
```

**Score it** on the shared test set (30 simulated days, about 5 minutes):

```powershell
$env:PPO_MODEL = "models/ppo_smoke"
python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo-smoke --out results/ppo_smoke.csv
```

```
TIR       92.74
TBR70      0.60
TBR54      0.00
TAR180     6.66
CV        19.10
RI         4.69
```

These numbers come from an agent that has had 4,096 steps of training, which is nothing. They are
this good only because the framework's meal bolus and safety layer do most of the work, and a nearly
random basal between a third and three times normal is survivable. **That is your real starting
point: the question is whether learning adds anything on top.** The baseline to compare against is
TIR 94.10, TBR70 0.31, TAR180 5.59.

Now read [`examples/train_ppo.py`](../examples/train_ppo.py). It is under 50 lines and is meant to be
copied and changed.

## 5. How the environment works

`GlucoEnv` is a standard Gymnasium environment.

```python
from glucoframe.gym_env import GlucoEnv

env = GlucoEnv(patient="adult#001", reward="tir")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

### Time

One `step()` is **3 simulated minutes**. An episode is one day: **480 steps**, starting at midnight.
On a laptop CPU a step takes about 18 ms, so one episode is about 9 seconds.

### Action

`Box(-1, 1, shape=(1,))` — one number `a`. It is mapped as

```
basal = basal_ss × 3^a        (U/min)
```

| `a` | basal |
|---|---|
| −1 | a third of the patient's normal basal |
| 0 | the patient's normal basal (`basal_ss`) |
| +1 | three times the patient's normal basal |

`basal_ss` is the rate that holds this patient's glucose flat when they are not eating (about
0.021 U/min for `adult#001`). Because the action is relative to it, the same policy can be applied
to patients of different sizes. An agent that always outputs 0 reproduces the baseline exactly.

Values outside [−1, 1] are clipped. The mapping is exponential on purpose: equal steps in `a` are
equal *ratios* of insulin, and the "do nothing special" action sits in the middle.

### Observation

`Box(-inf, inf, shape=(24,))`, `float32`:

| Index | Content | Typical range |
|---|---|---|
| 0–19 | the last hour of **CGM** readings (mg/dL) divided by 100, oldest first | 0.4 – 4 |
| 20 | `iob`: insulin on board in units | 2.5 at rest, up to ~13 after a big meal |
| 21 | `cho`: carbs eaten in the last 3 minutes, divided by 10 | 0, or up to 1.5 during a meal |
| 22 | sin of the time of day | −1 … 1 |
| 23 | cos of the time of day | −1 … 1 |

Notes:

- The agent sees **CGM**, the noisy sensor value, never the true blood glucose. As in real life.
- At the start of the day the 20 CGM slots are filled with the first reading.
- `cho` is a *meal announcement*: it becomes non-zero while the patient is eating. Meals are eaten at
  5 g/min, so a 50 g meal shows up over about four consecutive steps.
- `iob` counts every unit delivered (basal and bolus) and fades linearly to zero over 4 hours. At
  rest it sits at about 2.5 U; anything above that is extra insulin still acting.
- The patient's `basal_ss` is **not** in the vector. The agent does not need it, since its action is
  already relative to it.
- The scaling is rough, not a proper normalisation. See `VecNormalize` in §11.

### Episode end

- `truncated = True` after 480 steps (the day is over). This is the normal ending.
- `terminated = True` if true blood glucose leaves the survivable range (below 10 or above 600 mg/dL).
  With the safety layer on this is very unlikely.

SB3 resets the environment automatically after either.

### `info`

- from `reset()`: `{"patient": "adult#001", "seed": 85}` — which day was drawn.
- from `step()`: `{"bg": <true glucose>, "time": "2026-01-01T00:03:00", "safety_triggered": False}`.
  `bg` is there for logging and plots. Do not feed it to the agent; that would be cheating.

### Constructor arguments

```python
GlucoEnv(patient="adult#001", seed=None, hours=24, patients=None, seed_pool=None,
         reward="risk_diff", safety=True, hybrid_bolus=True)
```

| Argument | Meaning |
|---|---|
| `patient` | which virtual patient; `adult#001` … `adult#010` |
| `patients` | a list of patients; each episode draws one at random. Overrides `patient`. |
| `seed` | seeds the *draw of days* (see §8). `None` = random. |
| `seed_pool` | the days that may be drawn; default seeds 0–99 |
| `hours` | episode length; shorten it only for quick tests |
| `reward` | `"risk_diff"` (default) or `"tir"`, see §7 |
| `safety` | safety layer on or off, see §6 |
| `hybrid_bolus` | automatic meal bolus on or off, see §6. Leave it on. |

## 6. What the framework does behind your back

Three things happen inside every step that your agent does not control. You need to know about
them to interpret what you see.

### The meal bolus is automatic

When the patient eats, the framework gives a bolus sized from the carbs and the patient's carb
ratio, one step after eating starts. Your agent never has to handle a meal on its own. This is the
agreed design (a *hybrid* closed loop, like commercial pumps), and it is the main reason even an
untrained agent scores well.

So your agent's real job is the *fine-tuning around* meals and overnight: a bit more basal when
glucose runs high, a bit less when it is heading low.

### The safety layer can override the action

On by default. After your action is mapped to a basal rate:

1. it is capped at 5 × `basal_ss` (never reached, since your maximum is 3 ×);
2. if a straight-line extrapolation of the last two CGM readings lands below 80 mg/dL thirty minutes
   ahead, the basal for this step is set to **zero**, whatever the agent chose.

Consequences for you:

- On a normal day this fires on roughly 5% of steps, mostly while glucose falls after a meal. During
  those steps the agent's action has **no effect**. From the agent's point of view this is noise in
  its action–outcome relationship.
- `info["safety_triggered"]` tells you when it happened. It is worth logging how often.
- Train with safety **on** (the default), because that is how the headline result is measured.
  You will also report a result with safety off, and an agent that leaned on the safety layer to
  avoid lows will look worse there. That contrast is a finding, not a failure.

### Input is validated

Negative basal becomes 0. NaN or infinity raises `ValueError`. Neither can happen through `GlucoEnv`
unless your network outputs NaN, in which case you want the crash.

## 7. Rewards

The reward is computed by the simulator from **CGM** at every step. Two are available:

```python
GlucoEnv(reward="tir")         # or "risk_diff"
```

### `tir`

| Latest CGM | Reward |
|---|---|
| 70 – 180 | +1 |
| above 180 | −1 |
| below 70 | −5 |

Simple, dense, and aligned with the metric you are judged on. A perfect day sums to +480. Low
glucose is punished five times harder than high, which matches clinical priorities.

### `risk_diff` (the default, from simglucose)

The *risk index* is a standard function that is zero near 112 mg/dL and grows on both sides, faster
on the low side. `risk_diff` is the previous step's risk minus the current one: positive when the
patient moved towards safety.

**Be careful with this one.** Because it is a difference of consecutive values, the sum over an
episode collapses to roughly *risk at the start − risk at the end*. Measured on one day: reward sum
4.11, start-minus-end risk 3.96. A day spent mostly at 250 that ends at 110 earns almost the same
total as a perfect day. With a discount factor below 1 it still gives a learning signal, but it is a
weak one for "stay in range all day".

### Recommendation

Start with `tir`. Then run `risk_diff` with everything else unchanged and compare validation
metrics: that comparison is a good slide.

If you want your own reward (for example the negative risk index itself, or a penalty on
termination), ask Boni to add it to `glucoframe/core/rewards.py`. It is a three-line change, and
keeping all rewards in one place keeps the comparison honest. Alternatively wrap the environment
with a `gymnasium.RewardWrapper` in your own code; `info["bg"]` is available but remember the
official rewards use CGM.

Remember: **the reward is only how the agent learns. You are judged on the clinical metrics** (§10).

## 8. Seeds: training, validation, test

A *seed* fixes one simulated day: its meal times, meal sizes and sensor noise. The same patient with
the same seed is always exactly the same day.

| Seeds | Purpose | Who uses them |
|---|---|---|
| **0 – 99** | training | `GlucoEnv` draws from these by default |
| **200 and up** | validation: comparing your own variants, tuning, early stopping | you, via `evaluate.evaluate(..., seeds=[200, 201, 202])` |
| **100, 101, 102** | **the shared test set. Never train or tune on these.** | only `python -m glucoframe.evaluate` |

`GlucoEnv` refuses a `seed_pool` containing 100–102, so you cannot train on the test set by accident.
But you *can* still cheat by running the test evaluation twenty times and keeping the best
hyperparameters. Don't: pick everything on validation seeds, then run the test evaluation once.

### How days are drawn

Every `reset()` draws a new seed from `seed_pool` (and a patient from `patients`). So the agent sees
a different day in every episode, which is what prevents it from memorising one day.

The `seed` argument does **not** pick a day. It seeds the random generator that does the drawing:

```python
GlucoEnv(seed=0)        # days come out as 85, 63, 51, ...  — the same sequence every time
GlucoEnv(seed=1)        # a different sequence
GlucoEnv()              # a random sequence (different on each run)
GlucoEnv(seed_pool=[3]) # always day 3: useful for debugging and for plotting one fixed day
```

## 9. Parallel environments and reproducibility

### Use `make_vec_env`

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from glucoframe.gym_env import GlucoEnv

if __name__ == "__main__":                       # required on Windows with SubprocVecEnv
    env = make_vec_env(GlucoEnv, n_envs=4, seed=0,
                       env_kwargs=dict(patient="adult#001", reward="tir"),
                       vec_env_cls=SubprocVecEnv)
    model = PPO("MlpPolicy", env, seed=0, verbose=1)
    model.learn(total_timesteps=200_000)
    model.save("models/ppo")
    env.close()
```

`make_vec_env(seed=0)` gives environment *i* the seed `0 + i`, so the four environments play
different days (measured: 85, 47, 83, 81) and the whole run is reproducible from the one number.
`PPO(seed=0)` does the same thing if you built the vector environment yourself.

### Speed

The simulator is the bottleneck, not the network, so a GPU does not help and parallel CPU
environments do.

| Setup | Speed | 100,000 steps |
|---|---|---|
| 1 environment | ~50 steps/s | ~34 min |
| 4 environments (`SubprocVecEnv`) | ~158 steps/s | ~11 min |

Measured on a 16-thread laptop CPU; yours will differ, but four environments should be about three
times faster than one.

With PPO's default `n_steps=2048`, one update collects `2048 × n_envs` steps — about 4 simulated days
per environment. `total_timesteps` is rounded up to a whole number of such rollouts.

### Reproducibility checklist

- pass `seed=` to both `make_vec_env` and `PPO`;
- write down the exact command, the seed and the glucoframe version (`glucoframe.__version__`);
- keep the model file. `models/` is in `.gitignore`, so it is **not** committed: back it up yourself
  and hand it over at the end.

## 10. Evaluating your agent

Every solution is evaluated the same way: as a plain function

```python
def policy(obs: dict) -> float:    # returns basal in U/min
```

where `obs` is the framework's observation dict (`cgm_history`, `iob`, `cho`, `minute_of_day`,
`basal_ss`). You do not write this by hand. `as_policy` wraps your trained model:

```python
from glucoframe.gym_env import as_policy

policy = as_policy(model)          # deterministic actions by default
```

Inside, it converts the dict to the same 24-number vector the agent trained on, calls
`model.predict`, and maps the action back to a basal rate. Same code path as training, so there is
no train/evaluation mismatch.

### While developing: validation, in your own script

```python
from glucoframe import evaluate

df = evaluate.evaluate(as_policy(model), "ppo", patients=["adult#001"], seeds=[200, 201, 202])
print(df[["TIR", "TBR70", "TBR54", "TAR180", "CV"]].mean())
```

`evaluate.evaluate` returns a DataFrame with one row per patient and seed. Add `safety=False` to see
the agent without the safety net. Use more validation seeds for a less noisy estimate; each simulated
day costs about 9 seconds.

### For the final table: the test set, from the command line

The evaluator CLI takes `module:function`. [`examples/ppo_policy.py`](../examples/ppo_policy.py)
is that module: it loads a saved model and exposes `policy`.

```powershell
$env:PPO_MODEL = "models/ppo"
python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo --out results/ppo.csv
python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo --no-safety --out results/ppo_nosafety.csv
```

This runs adults 1–10 × seeds 100–102 × 24 hours = 30 days, prints the mean of six metrics and writes
all ten per day to the CSV (columns: `controller, patient, seed, safety`, then the metrics).

Note that the test set uses **ten** adults. An agent trained only on `adult#001` is being tested on
nine patients it has never seen. That is intended, and how well it transfers is worth reporting.

### The metrics

All computed from **true** blood glucose, not CGM.

| Metric | Meaning | Clinical target | Baseline |
|---|---|---|---|
| `TIR` | % of time at 70–180 mg/dL | > 70% | 94.10 |
| `TBR70` | % of time below 70 | < 4% | 0.31 |
| `TBR54` | % of time below 54 | < 1% | 0.00 |
| `TAR180` | % of time above 180 | < 25% | 5.59 |
| `CV` | glucose variability | ≤ 36% | 17.41 |
| `RI` | total risk index | lower is better | 3.98 |

Baseline without safety: TIR 94.72, TBR70 0.64, TAR180 4.65, CV 18.50, RI 4.19.

Read them together. A higher TIR bought with a higher TBR is usually a worse controller: time below
range is the dangerous side.

### If you use `VecNormalize`

Then the agent was trained on normalised observations, and evaluation must normalise the same way:

```python
venv.save("models/vecnormalize.pkl")                         # after training
policy = as_policy(model, vec_normalize=venv)                # when evaluating
```

Forget this and the model is fed un-normalised numbers and silently performs badly. Your policy
module must then load both files; copy `examples/ppo_policy.py` and add
`VecNormalize.load("models/vecnormalize.pkl", dummy_venv)`.

## 11. Things worth experimenting with

In rough order of expected payoff. Change one thing at a time and compare on validation seeds.

1. **Reward**: `tir` versus `risk_diff` (§7).
2. **Training length**: plot validation TIR at 50k, 100k, 200k, 500k steps. Does it still improve?
3. **Observation normalisation**: wrap the vector environment in
   `VecNormalize(env, norm_obs=True, norm_reward=True)`. Often the single most useful PPO change.
4. **Discount factor**: `gamma=0.99` gives an effective horizon of about 100 steps = 5 hours, which
   suits insulin (it acts for about 4 hours). Try 0.995 and 0.98.
5. **Several patients**: `env_kwargs=dict(patients=[f"adult#{i:03d}" for i in range(1, 11)])`. Slower
   to learn, but the test set has all ten.
6. **Network size and entropy bonus**: `policy_kwargs=dict(net_arch=[64, 64])`, `ent_coef`.
7. **Training without the safety layer** (`safety=False`): the agent must learn to avoid lows by
   itself. Compare both agents under both evaluation settings.

A useful sanity check at any time: an agent that always outputs action 0 *is* the baseline. If your
trained agent is far below baseline, look at its action histogram. If it is exactly at baseline,
check whether it has learned to output a constant.

## 12. Pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| `No module named 'pkg_resources'` | torch or SB3 was installed separately and upgraded setuptools | `python -m pip install "setuptools<81"` |
| Training hangs or crashes at start on Windows with several environments | `SubprocVecEnv` without the main guard | put the script body under `if __name__ == "__main__":` |
| All parallel environments show the same day | you built them by hand with the same explicit `seed` | use `make_vec_env(seed=...)`, or leave `seed` unset |
| Results differ between two identical runs | no seed passed | `seed=` in both `make_vec_env` and `PPO` |
| `ValueError: A seed_pool ... tesztre fenntartott seedet tartalmaz` | seeds 100–102 in `seed_pool` | use other seeds; those are the test set |
| `RuntimeError: Az epizód véget ért, előbb reset() kell` | `step()` after the episode ended, in a hand-written loop | `reset()` when `terminated or truncated` |
| Great training reward, poor TIR | reward and metric disagree (likely with `risk_diff`), or CGM noise | judge by validation metrics, not reward |
| Model evaluates much worse than it trained | `VecNormalize` used in training but not passed to `as_policy` | `as_policy(model, vec_normalize=venv)` |
| Evaluation is good with safety, bad without | the agent relies on the safety layer to prevent lows | a finding to report; or train with `safety=False` |
| `import gym` fails or behaves strangely | that is the ancient gym 0.9.4 | `import gymnasium as gym` |
| Training is slow | the simulator costs ~18 ms per step | more parallel environments; a GPU will not help |

## 13. Rules

These exist so that the three solutions stay comparable.

- **Never train or tune on seeds 100–102.**
- **Do not change the framework** (`glucoframe/`) on your own. If you need something — a new reward,
  an extra observation field, a different action range — ask Boni. Changes to the observation or
  action affect the other two solutions and need a version bump.
- **Do not widen the action range** or bypass the `basal_ss` scaling. The raw pump accepts 30 U/min,
  about 1,400 times a normal basal.
- **Do not feed `info["bg"]` to the agent.** True glucose is not observable.
- **Report results with and without the safety layer**, and say which is which.
- Keep your own code out of `glucoframe/`. `examples/` holds starters; put your real work in your own
  folder or branch, as agreed with the team.

## 14. Quick reference

```powershell
# install and check
python -m pip install -e .[rl]
python -m pytest -q                                   # 27 passed

# train (starter)
python examples/train_ppo.py --steps 200000 --envs 4 --reward tir --seed 0 --out models/ppo

# final evaluation on the test set
$env:PPO_MODEL = "models/ppo"
python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo --out results/ppo.csv
python -m glucoframe.evaluate examples.ppo_policy:policy --name ppo --no-safety --out results/ppo_nosafety.csv

# baseline, for comparison
python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --out results/baseline.csv
```

```python
from glucoframe.gym_env import GlucoEnv, as_policy      # environment, model -> policy
from glucoframe import evaluate                         # evaluate.evaluate(policy, name, patients, seeds, safety=True)
```

| Fact | Value |
|---|---|
| step length | 3 minutes |
| episode | 480 steps = 1 day, starts at midnight |
| action | `Box(-1, 1, (1,))` → `basal = basal_ss × 3^a` |
| observation | 24 floats: 20 × CGM/100, `iob`, `cho`/10, sin, cos |
| rewards | `"tir"` (+1 / −1 / −5), `"risk_diff"` |
| training seeds | 0–99 (default pool) |
| validation seeds | 200 and up |
| test seeds | 100, 101, 102 — reserved |
| speed | ~18 ms/step, ~9 s per simulated day |
| baseline | TIR 94.10, TBR70 0.31, TAR180 5.59 |
