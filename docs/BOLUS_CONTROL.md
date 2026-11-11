# Bolus control (0.2.0): solutions decide the bolus, the framework gives basal

From version **0.2.0**, every solution decides the **bolus**: how many units of insulin to give in
each 3-minute step. The framework gives the patient's steady **basal** insulin. Until 0.1.x it was
the other way round. The old setup is still available with `control="basal"`, and produces exactly
the same results as before.

This document says what changed, why the details are the way they are, and what each teammate has
to do.

## 1. Before and after

| | 0.1.x (now `control="basal"`) | 0.2.0 default (`control="bolus"`) |
|---|---|---|
| The solution returns | basal rate, U/min | bolus for this step, **U** |
| The framework gives | meal bolus (simglucose's basal-bolus rule) | steady basal, `basal_ss`, every step |
| Baseline (`policies:steady`) | returns `basal_ss` | returns the standard meal bolus |
| "Do nothing" (`policies:zero`) | no basal, meal bolus still given | no bolus, basal still given |
| RL action `a` in [-1, 1] | `basal = basal_ss × 3^a` | `bolus = max(0, a) × 15 g / carb_ratio` |
| API step body | `{"basal": 0.02}` | `{"bolus": 1.5}` |
| Between decisions (`--decision-every`) | the last basal is held | **0** (a bolus is never repeated) |

Unchanged: the patients, seeds, meals, observation keys from 0.1.x, CSV log columns, metrics, the
time limit, the test set and the policy signature `policy(obs) -> float`.

## 2. What the framework does now, step by step

When a solution calls `session.step(bolus)` in bolus mode:

1. **Validate.** NaN or infinity raises `ValueError`; a negative bolus becomes 0.
2. **Basal** is set to the patient's steady-state basal, `basal_ss`.
3. **Safety layer**, if on:
    - the bolus is capped at 50% of the patient's total daily insulin (TDI);
    - basal is capped at 5 × `basal_ss` (never reached, since it is `basal_ss`);
    - if a straight-line forecast of CGM 30 minutes ahead is below 80 mg/dL, **basal** is suspended for
      this step. The bolus is not blocked (§4).
4. The simulator advances 3 minutes. The bolus is passed to it as a rate (units / 3 minutes), as
   simglucose requires.
5. The log row records the basal (U/min) and the bolus (U) actually delivered, as before.

## 3. What a solution sees

The observation keeps its 0.1.x keys and gains five:

| Key | Unit | Meaning |
|---|---|---|
| `control` | | `"bolus"` or `"basal"`: what the policy should return |
| `carb_ratio` | g/U | grams of carbohydrate one unit covers (adult#001: 10) |
| `correction_factor` | mg/dL per U | how far one unit lowers glucose (adult#001: 8.77) |
| `last_basal` | U/min | basal delivered in the last step, after the safety layer |
| `last_bolus` | U | bolus delivered in the last step, after the cap |

`carb_ratio` and `correction_factor` are the patient's pump settings from simglucose's `Quest.csv`.
A real insulin pump's bolus calculator uses the same two numbers. `cho`, the carbs eaten in the last
step, remains the meal signal.

### The baseline rule

`glucoframe.policies.meal_bolus(obs)` is simglucose's standard rule, in units:

```
while eating (cho > 0):   bolus = cho / carb_ratio  +  (cgm > 150) × (cgm − 140) / correction_factor
otherwise:                bolus = 0
```

`glucoframe.policies:steady` uses it in bolus mode and returns `basal_ss` in basal mode. Both modes
then deliver the same insulin at the same moments.

## 4. Design decisions, with the measurements behind them

| Decision | Why |
|---|---|
| **Bolus is in units per step**, not a rate | It is how a bolus is dosed. The framework converts to the simulator's rate, so nobody can make the old 3× unit mistake. |
| **The bolus is never blocked by the safety layer** | Measured on two adults: blocking the standard meal bolus whenever a low was forecast dropped TIR from 98.4% to 83.1%. Meals often start while glucose is still falling from the previous one, and the meal bolus that was skipped is never given later. |
| **Bolus cap = 50% of TDI per step** | Over 130 days (10 adults × 13 seeds), the standard rule's largest single-step bolus was 36% of TDI (adult#009, a meal plus a large correction). 50% never touches the baseline and still stops an absurd dose. adult#001: TDI 50.4 U, cap 25.2 U. |
| **Basal suspend kept** | It protects against lows caused by too much bolus, and it is what produced the baseline numbers. |
| **No bolus repetition between decisions** | Holding a basal for 30 minutes is a plan; repeating a bolus 10 times is a tenfold overdose. |
| **RL action: `a = 1` ↔ the bolus for 15 g of carbs** | 15 g is the most a patient eats in one 3-minute step (5 g/min). Scaled by `carb_ratio`, the same action means the same thing for every patient. `a ≤ 0` means no bolus, so an untrained agent gives none half the time. Larger doses take several steps. |
| **`control="basal"` kept** | Existing work (trained RL models, the DL basal predictor) keeps running, and old results stay reproducible. |

## 5. Results

Baseline on the shared test set (adults 1–10 × seeds 100–102 × 24 h), measured on this branch:

| | TIR | TBR<70 | TBR<54 | TAR>180 | CV | RI |
|---|---|---|---|---|---|---|
| `steady`, bolus mode, with safety | 94.10 | 0.31 | 0.00 | 5.59 | 17.41 | 3.98 |
| `steady`, bolus mode, without safety | 94.72 | 0.64 | 0.00 | 4.65 | 18.50 | 4.19 |
| `zero` (no bolus at all), bolus mode, with safety | 35.02 | 0.00 | 0.00 | 64.98 | 33.97 | 22.49 |

The first two rows are identical to the 0.1.x baseline, so the published numbers stand. The third
shows the scale of the task: with steady basal and no bolus, glucose is above 180 for two thirds of
the day.

## 6. What each teammate has to do

### Everyone

- Your policy now returns **units of bolus for this step**, not U/min of basal.
- For HTTP, send `{"bolus": ...}`. `GlucoClient.step(sid, value)` picks the right field itself.
- To keep running old basal code unchanged: `SimSession(..., control="basal")`,
  `GlucoEnv(..., control="basal")`, `python -m glucoframe.evaluate ... --control basal`, or
  `"control": "basal"` in the API's create-session body.

### RL

- `GlucoEnv()` now trains a **bolus** agent. The 24-number observation is unchanged.
- **Models trained before 0.2.0 are basal models.** Score them with `--control basal`; scored in bolus
  mode they would be read as boluses.
- `examples/train_ppo.py` has `--control` (default `bolus`). `rl/train_ppo.py` on `main` is not
  changed by this PR, so it now trains bolus agents too unless it passes `control="basal"`.

### DL / NN

- The training generator on `feature/DL` produces **basal** data, and its model predicts glucose from
  planned basal. That keeps working with `control="basal"`.
- Moving to bolus control means new data (random bolus scaling: `python -m glucoframe.baseline
  --explore`, which now varies the bolus by default) and a predictor whose future input is the bolus.
  That is a design decision for the DL owner.

### LLM

- The prompt and output schema change from "basal multiplier" to "bolus in units".
  `carb_ratio`, `correction_factor` and `cho` give the model what a bolus calculator needs.
- With `--decision-every 10`, a bolus is given only at the decision step.

## 7. Verification

- **Tests:** 34 pass with the RL extras (27 before, 7 new): bolus is the default and the framework
  gives steady basal; bolus is in units and delivered once; the steady baseline is identical in both
  modes; no repetition between decisions; API and client in bolus mode; the meal-bolus formula; the
  RL bolus action mapping. The safety test now covers the bolus cap and that boluses are not blocked.
- **Basal mode against 0.1.1:** the same script run on `main` and on this branch with
  `control="basal"` gave identical hashes for a baseline log, an explore log, three evaluator runs, a
  40-step API trace and a 60-step `GlucoEnv` trace.
- **Both modes against each other:** `policies:steady` gives byte-identical logs in bolus and basal
  mode (tested), and the test-set numbers above match.

## 8. Open questions

- The change was made from a team discussion that is not written down. Confirm with the team, and
  ideally the mentor, that solutions should control the bolus, before anyone trains on it.
- Should the framework still suspend basal on a forecast low in bolus mode? It is kept for now
  because it reproduces the baseline and limits bolus overdoses.
- The guides (`HOW_IT_WORKS`, `HOGYAN_MUKODIK`, `RL_GUIDE`) still describe basal control in detail and
  carry a notice at the top. They should be rewritten once the team confirms this direction.
