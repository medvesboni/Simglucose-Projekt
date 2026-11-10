# Bolus-PPO MVP

Ez a patch a meglévő basal-PPO-t nem törli. Új bolusos RL útvonalat ad hozzá.

## Mi változott?

- `SimSession.step(basal, bolus=None)`:
  - a régi hívások változatlanul működnek;
  - explicit `bolus=` esetén a framework automatikus bolusa nem fut le.
- `rl/bolus_env.py`: fix `basal_ss`, PPO-controlled bolus.
- `rl/train_bolus_ppo.py`: alapból 72 órás (3 napos) episode, 4 párhuzamos env.
- `rl/bolus_eval.py` + `rl/evaluate_bolus.py`: többnapos evaluation, alsó/felső stop limit, failure CSV.
- `tests/test_bolus_rl.py`: alap regressziós tesztek.

## 1. Először tesztek

```powershell
python -m pytest -q
```

## 2. Smoke training

```powershell
python rl/train_bolus_ppo.py --steps 5000 --envs 2 --patient adult#001 --hours 72 --max-bolus 3 --out models/ppo_bolus_smoke
```

Figyeld meg:
- a script elindul-e;
- validációban megjelenik-e a `completed/failure`;
- ha failure van, létrejön-e a `models/ppo_bolus_smoke_failures/` mappa.

## 3. Első rendes futás

```powershell
python rl/train_bolus_ppo.py --steps 100000 --envs 4 --patient adult#001 --hours 72 --max-bolus 3 --seed 0 --out models/ppo_bolus_100k
```

## 4. Külön hosszú teszt

```powershell
python rl/evaluate_bolus.py --model models/ppo_bolus_100k --patient adult#001 --seeds 200 201 202 --hours 72 --low-limit 54 --out results/ppo_bolus_100k_long.csv
```

Később felső limittel:

```powershell
python rl/evaluate_bolus.py --model models/ppo_bolus_100k --patient adult#001 --seeds 200 201 202 --hours 72 --low-limit 54 --high-limit 350 --out results/ppo_bolus_100k_long.csv
```

## Jelenlegi MVP-korlát

A PPO csak akkor adhat bolust, amikor az observation `cho > 0` értéket jelez.
Ez szándékos első biztonságos prototípus: a correction bolus és a meal-feature átalakítása későbbi lépés.
