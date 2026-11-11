# CLAUDE.md — glucoframe

Context file for Claude Code. It captures the project's purpose, the current state of the code, the contracts other team members depend on, and the domain facts that are easy to get wrong. Read it fully before changing anything.

State as of **2026-10-09**, framework **v0.1** released. The code is a working, tested prototype (not yet a polished release). Code comments are in Hungarian; this file is in English. Respond in whatever language the user writes in.

---

## 1. What the project is

**University group project** (Óbuda University, NIK, 4 students): *AI-based blood glucose control for Type 1 diabetes, in simulation.*

- **Simulator:** [simglucose](https://github.com/jxx123/simglucose) — open-source Python implementation of the UVA/Padova T1D simulator (2008 version), 30 virtual patients (10 child, 10 adolescent, 10 adult). Recommended by the mentor.
- **Deliverables:** a half-finished but working proof of concept (POC) + a PowerPoint presentation, demonstrated in the **first week of the exam period (Dec 14–18, 2026)**. **Backend only** — no UI is required or planned.
- **Quality bar:** the POC does *not* need to be good. It must run end-to-end, be reproducible, and be honestly evaluated. Beating the baseline is not required.

### Team split (agreed with the mentor)

| Role | Owner | What they build |
|---|---|---|
| **Framework ("glucoframe")** | **Boni (the user)** | The shared layer every solution calls: simulation sessions, hybrid bolus, safety layer, rewards, metrics, REST API, Python client, Gymnasium adapter, baseline/data generation, common evaluator |
| RL solution | teammate | PPO agent (stable-baselines3) trained on `GlucoEnv`; the only solution that learns from the reward |
| Neural network solution | teammate | Supervised model trained on framework-generated CSV data. Recommended: glucose **predictor** (BG in 30 min) + simple dosing rule. *Not* behavior cloning (see §7) |
| LLM solution | teammate | LLM picks a basal multiplier every 30 min. Does not learn from reward (in-context only). Recommended: local Ollama model (see §7) |

**The point of glucoframe:** all three solutions run under *identical* conditions (same patients, same seeds, same meals, same hybrid bolus, same safety layer, same metrics), so they can be compared in one results table against the basal-bolus baseline.

---

## 2. Architecture

```
RL solution ──► gym_env.py (Gymnasium adapter, in-process) ──┐
NN solution ──► baseline.py (CSV data) + evaluate.py ────────┤
LLM solution ─► client.py ──HTTP/JSON──► api/main.py ─────────┤
                                                              ▼
                        core/  (session.py · rewards.py · metrics.py)
                                                              ▼
                                                         simglucose
```

**Layering rule:** `core/` knows nothing about the API or adapters. Every shared rule (hybrid bolus, safety, time limit, logging) lives in `core/session.py` so no solution can bypass it. The API is a thin wrapper.

**Why core-first, not API-only:** the RL teammate needs in-process access for parallel envs (`SubprocVecEnv`). HTTP overhead is small anyway (measured: one simulated day 6.5 s in-process vs 7.2 s over HTTP); the simulator itself (~13 ms/step) is the bottleneck.

**Why Python/FastAPI, not Spring Boot:** simglucose is a Python package; a Java→Python process boundary adds nothing. (Boni is a Java/Spring developer — Pydantic models ≈ DTOs, `HTTPException` ≈ `ResponseStatusException`, Swagger at `/docs`.)

---

## 3. Files (current state)

```
glucoframe/
  __init__.py
  core/
    __init__.py
    session.py     # SimSession: reset()/step(basal), hybrid bolus, safety, IOB, log, metrics
    rewards.py     # REWARDS = {"risk_diff": simglucose default, "tir": +1 / -1 / -5}
    metrics.py     # glucose_metrics(bg) -> TIR, TBR70, TBR54, TAR180, TAR250, mean_bg, CV, LBGI, HBGI, RI
  api/
    __init__.py
    main.py        # FastAPI app, in-memory SESSIONS dict
  client.py        # GlucoClient (httpx): create/step/metrics/history/close/run_episode(policy)
  gym_env.py       # GlucoEnv(gymnasium.Env) for RL, calls core directly
  features.py      # DL feature rows/windows, identical from logs and live observations
  predictive.py    # PredictiveController: glucose predictor -> MPC-style basal policy
  baseline.py      # CLI: basal-bolus baseline runs + --explore training data -> CSV
  evaluate.py      # CLI: common evaluator, policy "module:function" on fixed test set
  policies.py      # reference policies: steady (baseline), zero (sanity check)
tests/
  test_session.py  # 13 tests: core rules, safety, hybrid bolus, IOB, finished-episode guard, API, client, baseline CLI
  test_gym_env.py  # 8 tests: new day per reset, reproducibility, unseeded envs differ, pools, reserved seeds, gymnasium checker, as_policy (+VecNormalize)
  test_metrics.py  # 2 tests: metrics on a known series, tir reward
  test_rl_integration.py  # 4 tests, skipped without SB3: check_env, parallel envs differ, make_vec_env seed, PPO -> evaluate
  test_dl.py       # 8 tests: last_basal, live == log windows, reset/observe hooks, controller choice/validation/evaluate
  test_dl_keras.py # 3 tests, skipped without keras: feature/DL-format model end to end, adapter scaling
examples/
  train_ppo.py     # starter PPO training for the RL owner (make_vec_env, validation seeds 200-202)
  ppo_policy.py    # saved model as "examples.ppo_policy:policy" for evaluate.py
  keras_predictor.py  # feature/DL Keras model -> predict() for PredictiveController
  dl_policy.py     # saved DL model as "examples.dl_policy:policy" for evaluate.py
first_sim.py       # minimal raw-simglucose example (no glucoframe), useful for onboarding
requirements.txt
requirements-rl.txt
pyproject.toml     # pip install -e .  /  pip install -e .[rl]; deps read from requirements.txt
README.md          # teammate-facing install + usage
docs/              # HOW_IT_WORKS (+ HU), RL_GUIDE, DL_GUIDE
.github/workflows/tests.yml   # pytest on push to main and on PRs
```

Repo: https://github.com/medvesboni/Simglucose-Projekt (private). Released: tag `v0.1`. Not yet present: Dockerfile.

---

## 4. Contracts other teammates depend on — do not change silently

Any change here needs a version bump (v0.x tag) and a note to the team.

### 4.1 `SimSession` (core)

```python
SimSession(patient, seed=0, hours=24, meals=None, reward="risk_diff", safety=True, hybrid_bolus=True)
obs = s.reset()
obs, reward, terminated, truncated, info = s.step(basal)   # basal in U/min
s.history() -> pandas.DataFrame ; s.metrics() -> dict ; s.basal_ss ; s.t (step counter)
s.observation() -> dict                                    # current obs without stepping
run_episode(session, policy, decision_every=1)             # module-level; used by baseline.py and evaluate.py
```

- `patient` must be in `core.session.PATIENTS`, else `ValueError`.
- `basal`: NaN/inf → `ValueError`; negative → clamped to 0 (in core, with or without safety).
- `meals`: optional list of `(hour_from_start: float, grams: float)` → `CustomScenario` (an empty list means no meals); `None` → `RandomScenario(seed)`.
- Start time is always `2026-01-01 00:00` (midnight — see §6).
- `terminated` = simglucose `done` (BG < 10 or > 600 mg/dL). `truncated` = `hours` elapsed.
- After either, `s.done` is true and `step()` raises `RuntimeError` until `reset()` (API: 409).
- `info` = `{"bg", "time" (ISO), "safety_triggered"}`.

### 4.2 Observation dict (same in core, API, client)

| Key | Unit | Meaning |
|---|---|---|
| `cgm_history` | mg/dL, list of 20 floats | last 1 h of CGM (20 × 3 min), oldest first, left-padded with the first value |
| `iob` | U | insulin on board (basal + bolus), linear decay over 240 min (simplified). History starts pre-filled with steady basal, so IOB starts at its resting plateau (~2.5 U for adult#001), not 0 |
| `cho` | g | carbs consumed during the last step (meal announcement signal) |
| `minute_of_day` | 0–1439 | simulated clock |
| `basal_ss` | U/min | patient's steady-state basal = `u2ss * BW / 6000` (adult#001 ≈ 0.0211) |
| `last_basal` | U/min | basal actually delivered in the last step, **after** safety (= log `basal` of that step); `basal_ss` right after `reset()`. Added in 0.1.2 (additive) |

### 4.3 Policy interface (used by `evaluate.py` and `client.run_episode`)

```python
def policy(obs: dict) -> float:   # returns basal in U/min
```

Optional hooks for stateful policies (since 0.1.2, honoured by `core.run_episode`, hence `evaluate.py`): `policy.reset()` before every episode; `policy.observe(obs)` on steps where `decision_every` skips the call. `client.run_episode` calls `reset()` only.

### 4.4 `GlucoEnv` (RL)

- Action: `Box(-1, 1, (1,))`, mapped as `basal = basal_ss * 3 ** a` → range [basal_ss/3, 3·basal_ss], `a = 0` = steady-state basal.
- Observation vector (24 floats): `cgm_history/100` (20), `iob`, `cho/10`, `sin(t)`, `cos(t)`.
- Passes SB3 `check_env`; short PPO run works (~16 ms/step).
- `GlucoEnv(patient, seed=None, hours=24, patients=None, seed_pool=None, **session_kwargs)`. Every `reset()` draws a day from `seed_pool` (default 0–99) and a patient from `patients` (default `[patient]`) using the env's `np_random`; `seed` / `reset(seed=k)` seed that draw (they do **not** select day k). Fixed day: `seed_pool=[k]`. Reserved seeds in the pool → `ValueError`. `reset()` info = `{"patient", "seed"}`.
- `seed` defaults to `None` (random) since v0.1.1. With the v0.1.0 default of 0, parallel envs built without seeds all played the identical day sequence (measured: 85, 85, 85, 85). Reproducibility comes from SB3: `PPO(seed=...)` / `make_vec_env(seed=...)` hand each env `seed + rank`.
- `as_policy(model, deterministic=True, vec_normalize=None)` wraps an SB3 model into `policy(obs)` for `evaluate.py`; pass the `VecNormalize` if one was used in training. `GlucoEnv.to_basal(basal_ss, action)` is the action mapping.
- Starter scripts for the RL owner: `examples/train_ppo.py` (train + validate on seeds 200–202) and `examples/ppo_policy.py` (saved model as `module:policy` for `evaluate.py`). Validation seeds must be outside 0–99 and 100–102.

### 4.5 REST API (`uvicorn glucoframe.api.main:app --port 8000 --workers 1`)

| Method | Path | Body / result |
|---|---|---|
| GET | `/health` | `{"status","sessions"}` |
| GET | `/patients` | 30 names: `adolescent#001…010`, `adult#001…010`, `child#001…010` |
| POST | `/sessions` | `CreateSession` (same fields as `SimSession`) → `{"session_id", "observation"}`; unknown patient → 422 |
| POST | `/sessions/{id}/reset` | `{"observation"}` |
| POST | `/sessions/{id}/step` | `{"basal": float >= 0}` → `{"observation","reward","terminated","truncated","info"}`; negative → 422 |
| GET | `/sessions/{id}/metrics` | metrics dict |
| GET | `/sessions/{id}/history` | CSV text |
| DELETE | `/sessions/{id}` | `{"deleted"}` |

Sessions live in process memory → **single worker only**; unknown id → 404.

### 4.6 CSV log columns

`time, bg, cgm, cho, basal, bolus, reward, risk, safety_triggered, iob` (+ `patient, seed, controller` added by `baseline.py`). `bolus` and `cho` are per-step totals (U, g); `basal` is U/min.

### 4.7 Seeds

- **Test seeds `100, 101, 102` are reserved for `evaluate.py`.** Never train or tune on them. They live in `core.session.RESERVED_SEEDS`; `GlucoEnv` and the `baseline.py` CLI refuse them.
- Test set: `adult#001…adult#010` × seeds 100–102 × 24 h = 30 simulated days.

### 4.8 DL integration (since 0.1.2)

- `glucoframe/features.py`: `FEATURES = (cgm, iob, cho, basal_mult, tod_sin, tod_cos)`. Log row k ≡ observation after step k. `feature_frame(log, basal_ss)`, `feature_row(obs)`, `FeatureHistory(length=20)` (live, left-padded), `windows_from_log(log, basal_ss, history=20, horizon=0, stride=1)` → `Windows(past, future_basal_mult, future_bg, now)`; only full windows (first ends at row 19). Live and log windows are bit-identical from step 19 on (tested, incl. safety suspends).
- `glucoframe/predictive.py`: `PredictiveController(predict, candidates=(0,.5,1,1.5,2), horizon=60, history=20, decide_every=1, cost=band_cost)`; `predict(past (n,history,6) raw float32, future_basal_mult (n,horizon), obs) -> (n,horizon) BG mg/dL`. Candidates must be within [0, 3]×`basal_ss`. Ties go to the multiplier closest to 1. `band_cost` = 5×(mg/dL below 70) + (mg/dL above 180), summed.
- `examples/keras_predictor.py` reads the `feature/DL` save format (`model.keras` + `config.json`: past_features, norm_stats, history, horizon, target_scale_mgdl, use_static; model output = (BG − CGM_now)/scale; static input = basal_ss×100). `examples/dl_policy.py` = `module:policy` for `evaluate.py` (`DL_MODEL`, `DL_DECIDE_EVERY` env vars).
- Install: `pip install -e .[dl]` (keras 3.15.1, torch 2.14.1; Keras backend defaults to torch).

---

## 5. Commands and verified numbers

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .                           # RL: pip install -e .[rl]   (never install SB3/torch on its own, see §6.1)
python -m pytest -q                        # 31 passed + 2 skipped without extras; 38 passed with .[rl] and .[dl] (~40 s)
python first_sim.py                        # raw simglucose sanity check
uvicorn glucoframe.api.main:app --port 8000 --workers 1
python -m glucoframe.baseline --out data/baseline.csv                       # 10 adults × seeds 0,1,2
python -m glucoframe.baseline --explore --seeds 0 1 2 3 4 5 6 7 8 9 --out data/explore.csv
python -m glucoframe.evaluate glucoframe.policies:steady --name baseline --out results/baseline.csv
python -m glucoframe.evaluate my_pkg.my_mod:policy --name llm --decision-every 10   # LLM: decide every 30 min
```

Measured in the prototype environment (Python 3.11, Linux, CPU):

| What | Result |
|---|---|
| One simulated day (480 steps), in-process | ~6.5 s (~13 ms/step) |
| Same over HTTP | ~7.2 s |
| PPO training speed on `GlucoEnv` | ~16 ms/step → 100k steps ≈ 25 min single env |
| Baseline on full test set (`evaluate.py`, ~3.3 min) | **TIR 94.1%, TBR<70 0.31%, TBR<54 0%, TAR>180 5.6%, CV 17.4%, RI 3.98** |
| Same baseline with `--no-safety` (measured 2026-10-09) | TIR 94.7%, TBR<70 0.64%, TBR<54 0%, TAR>180 4.65%, CV 18.5%, RI 4.19 |
| Basal held at 3 × `basal_ss`, adult#001–003, seeds 0–1 | with safety: TBR<70 23%, min BG 39; without: TBR<70 53%, min BG 9.6, episodes terminate early |
| `adult#001`, seed 1, raw `first_sim.py` | TIR 88.1% |
| Zero insulin, no bolus, no safety (sanity) | mean BG ≈ 351 mg/dL, TIR ≈ 23% |
| `--explore` data, adult#001 seed 0 | TIR 97.9%, TBR 2.1% (random basal does move BG) |

The baseline is strong. Expect all three AI solutions to be worse; that is acceptable if analysed.

---

## 6. simglucose facts that are easy to get wrong

1. **Install:** simglucose imports `pkg_resources`, which setuptools ≥ 81 removed (84.0 is current) → `ModuleNotFoundError`. Keep `setuptools<81` pinned. Verified trap: `pip install stable-baselines3` on its own upgrades setuptools to 84 and breaks simglucose; install only via `pip install -e .[rl]` or `-r requirements-rl.txt`.
2. **One `env.step()` = 3 minutes** (Dexcom `sample_time` = 3.0), internally 3 × 1-min ODE steps. One day = 480 steps.
3. **`Action(basal, bolus)` — both are rates in U/min**, applied for the whole step. A bolus of X units must be passed as `X / sample_time`. Passing units directly gives 3× the dose.
4. **Pump `max_basal` (Insulet) is 30 U/min**, ~1400× an adult's steady basal (~0.021 U/min). Never expose the raw pump range to a learning agent; scale relative to `basal_ss`.
5. **`done` is only `BG < 10 or BG > 600`.** There is no time limit; glucoframe adds `truncated`.
6. **`RandomScenario` schedules meals in minutes since midnight** and regenerates daily at midnight. Starting at a non-midnight time can skip meals. glucoframe always starts at midnight.
7. **Meals are eaten at 5 g/min**, so one meal shows up in `info["meal"]` (g/min, averaged over the step) across several steps. `BBController` therefore boluses in parts, one step after eating starts. This is correct; don't "fix" it.
8. **Same seed → identical day** (scenario RNG and sensor noise are both seeded via `SimSession(seed)`).
9. **`risk_diff` reward is computed from CGM** (noisy), metrics in glucoframe are computed from true **BG**. Intentional.
10. **Both `gym` (0.9.4, old) and `gymnasium` get installed** as dependencies. Always `import gymnasium as gym`; SB3 2.x requires Gymnasium.
11. `BBController` reads patient params from `Quest.csv` / `vpatient_params.csv`; `SimSession` reuses `self.bb.patient_params` to compute `basal_ss`.

---

## 7. Design decisions (and why)

| Decision | Choice | Reason |
|---|---|---|
| Loop type | **Hybrid**: meal bolus from simglucose `BBController`, solutions control basal only | Fully closed loop (no meal info) is too hard for a semester; commercial systems are hybrid. *Pending explicit mentor confirmation.* |
| Safety layer | In core, on by default, switchable; results reported **with and without** | Keeps degenerate policies from crashing demos; reporting both shows what the layer hides |
| Safety rule | basal cap 5 × `basal_ss`; suspend basal if linear 30-min CGM forecast < 80 mg/dL | Simple, explainable |
| Primary metrics | Clinical (TIR, TBR, TAR, CV, LBGI/HBGI), not reward | Only RL learns from reward; targets from the 2019 international CGM consensus (TIR > 70%, TBR<70 < 4%, TBR<54 < 1%, TAR>180 < 25%, CV ≤ 36%) |
| Patients | Train on 1 adult first, evaluate on 10 adults | Fast iteration; children/adolescents are harder and out of scope |
| NN approach | Predictor (BG +30 min) + dosing rule, trained on `--explore` data | Behavior cloning is pointless: the baseline basal is constant, so a cloned net learns a constant |
| LLM approach | Local **Ollama** (e.g. Gemma 4 E4B or Qwen3 8B), JSON-schema output, temperature 0, discrete multiplier enum `{0, 0.5, 1, 1.5, 2, 3}`, decide every 10 steps, OpenAI-compatible client so the provider is one `base_url` away; optional Groq free tier with a large model on a small sample | Free online tiers are too tight in 2026 (Gemini ~20 RPD on Flash, OpenRouter 50 RPD, Groq 200k tokens/day); local is reproducible, quota-free, works offline at the demo. Full eval = 1,440 LLM calls |
| Output | Backend only: CLI scripts, CSV, PNG (matplotlib) | Requirement; any UI time is taken from experiments |

---

## 8. Known issues and TODO (prioritised)

**Bugs / correctness — fix first**

1. ~~`GlucoEnv.reset()` without a seed replays the same day every episode.~~ Done in v0.1: seed pool, see §4.4.
2. **Safety layer suspends basal on ~5% of steps under plain steady basal** (≈25 of 480 per day; adult#001–003, seeds 0–1), nearly all with true BG still ≥ 80 thirty minutes later. **This is not sensor noise:** a least-squares slope over 4, 5 or 6 CGM points gave the same count (26.7–27.0 vs 24.7), and requiring two consecutive low forecasts only cut it to 19.2 while worsening protection. The cause is the linear forecast over-extrapolating real post-meal declines. Left unchanged in v0.1 on purpose (cost: ~0.6 pt TIR on the baseline; benefit: see the 3× basal row in §5). Tuning the threshold/horizon is a design choice to discuss, not a bug to fix.
3. ~~Log records requested basal, not pump-delivered basal.~~ Closed 2026-10-09: measured pump rounding error ≤ 0.011%, and the 5× cap is far below the pump max. Not worth fixing.
4. ~~API uses private `SimSession._observation()`.~~ Done 2026-10-09: public `observation()`.

Measured on Boni's Windows machine (Python 3.11): ~18.5 ms/step, ~9 s per simulated day; baseline on the test set reproduces the §5 numbers exactly.

**Framework features still to do**

5. ~~README, `.gitignore`, git repo, tag v0.1.~~ Done. Still to do: tags v0.2 / v0.3, README sections for API/client polish and evaluation.
6. v0.2 — API: session cleanup (TTL or max-sessions; memory grows otherwise); `GET /metrics` before the first step returns 500 (NaN); `hours <= 0` is accepted; `DELETE` on an unknown id returns 200 although §4.5 says 404.
7. v0.2 — client: add `reset()`, and `decision_every` in `run_episode` (hold logic for HTTP users).
8. v0.3 — `evaluate.py`: record step count and `terminated` per row (an episode that crashes early is currently scored on the shorter series); reset hook for stateful policies (LLM history, NN hidden state leak across patients); per-controller summary (mean ± std); `--no-safety` comparison in one run; plots (BG trace for one fixed day per controller, TIR/TBR bar chart).
9. For the RL owner: `risk_diff` sums to roughly start risk − end risk over an episode and has no termination penalty; compare with `tir` early.
10. Optional: Dockerfile for teammates on Windows.

**Open questions (need the user / mentor)**

- Does the mentor accept the hybrid loop?
- Exact demo date within Dec 14–18.
- Notebook vs scripts for teammates (recommendation: scripts for anything shared).

---

## 9. Timeline

| Date | Milestone |
|---|---|
| 2026-10-14 | Framework v0.1: core + Gymnasium adapter (RL switches to it) |
| 2026-10-21 | v0.2: REST API, client, baseline + explore CSV (LLM and NN switch to it) |
| 2026-10-28 | v0.3: common evaluator on the fixed test set |
| 2026-11-06 | Mentor checkpoint: all three solutions run on ≥ 1 patient through the framework |
| 2026-11-27 | Code freeze, final results table (3 solutions + baseline, with/without safety) |
| 2026-12-11 | PPT + rehearsal done |
| 2026-12-14 – 18 | Presentation (exam period week 1) |

The prototype already covers most of the v0.1–v0.3 scope; the remaining work is §8 plus moving it into a real repo.

---

## 10. Working rules for Claude Code in this repo

- Run `python -m pytest -q` after every change; add a test for every contract change in §4.
- Keep `core/` free of API/framework imports. Shared rules go in `core/session.py`, nowhere else.
- Never use seeds 100–102 outside `evaluate.py`.
- Don't widen the RL action range or expose raw pump units.
- Don't change observation keys/units, CSV columns, policy signature or API shapes without telling the user it's a breaking change (teammates code against them).
- Keep it simple: this is a semester POC. Prefer small, readable code over abstractions.
- Pin any new dependency in `requirements.txt` (or `requirements-rl.txt` if RL-only).
