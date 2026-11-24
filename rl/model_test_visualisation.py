"""Betanított PPO kirajzolása egy vagy több napon, a generate_meals étkezéseivel.

python model_test_visualisation.py                 # 1 nap
python model_test_visualisation.py --days 7        # 7 nap
python model_test_visualisation.py --days 3 --seed 201 --model models/ppo_v2
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from glucoframe.generate_meals import generate_meals
from glucoframe.gym_env import GlucoEnv

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=int, default=7, help="hány napot szimuláljon")
ap.add_argument("--patient", default="adult#001")
ap.add_argument("--model", default="models/checkpoint_test", help="útvonal .zip nélkül")
ap.add_argument("--seed", type=int, default=200,
                help="validációs seed (nem tanító 0-99, nem teszt 100-102); az étkezéseket is ez seedeli")
a = ap.parse_args()

# 1. A már betanított PPO modell betöltése
model = PPO.load(a.model)
_dummy = DummyVecEnv([lambda: GlucoEnv(patient=a.patient, reward="tir")])
vecnorm = VecNormalize.load(f"{a.model}_vecnormalize.pkl", _dummy)
vecnorm.training = False     # ne frissítse a statisztikát
vecnorm.norm_reward = False

# 2. Környezet: az étkezéseket a generate_meals adja a páciens testsúlyából, napokra bontva
env = GlucoEnv(
    patient=a.patient,
    hours=24 * a.days,
    meal_generator=generate_meals,
    seed_pool=[a.seed],
    reward="tir",
)

# 3. Adatgyűjtő listák
times = []
bgs = []
carbs = []
insulins = []

observation, reset_info = env.reset(seed=a.seed)
planned = reset_info["meals"]
print(f"{a.patient}, {a.days} nap, {len(planned)} étkezés, "
      f"összesen {sum(g for _, g in planned):.0f} g szénhidrát tervezve:")
for t, g in planned:
    minute = int(round(t * 60))
    print(f"  {minute // 1440 + 1}. nap {minute % 1440 // 60:02d}:{minute % 60:02d}  {g:.0f} g")

done = False
while not done:
    obs_norm = vecnorm.normalize_obs(observation)
    action, _ = model.predict(obs_norm, deterministic=True)

    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

    # Adatok kinyerése a szimulációs naplóból (glucoframe log struktúra)
    row = env.session.log[-1]
    times.append(pd.Timestamp(row["time"]))
    bgs.append(row["cgm"])
    carbs.append(row["cho"])
    insulins.append(row["basal"] * env.session.env.sample_time + row["bolus"])

# Ellenőrzés: a tervezett szénhidrát tényleg bekerült-e a szimulációba
eaten = sum(carbs)
print(f"\nTervezett: {sum(g for _, g in planned):.0f} g, a szimulációban elfogyasztott: {eaten:.0f} g")
if terminated:
    print("Figyelem: az epizód idő előtt véget ért (BG < 10 vagy > 600 mg/dL).")
print({k: round(v, 2) for k, v in env.session.metrics().items()})

# 4. Szinkronizált grafikonok (sharex=True: azonos időtengely)
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

ax1.bar(times, carbs, width=0.02, color='orange', label='Szénhidrát (g)')
ax1.set_ylabel('Szénhidrát [g]')
ax1.set_title(f'Betanított PPO Ügynök Teljesítménye ({a.patient}, {a.days} nap)')
ax1.grid(True)
ax1.legend(loc='upper right')

ax2.plot(times, insulins, color='blue', label='Inzulin (U)', linewidth=1.5)
ax2.set_ylabel('Inzulin [U]')
ax2.grid(True)
ax2.legend(loc='upper right')

ax3.plot(times, bgs, color='green', label='Vércukor (CGM, mg/dL)', linewidth=2)
ax3.axhline(180, color='red', linestyle='--', alpha=0.5, label='Magas (>180)')
ax3.axhline(70, color='orange', linestyle='--', alpha=0.5, label='Alacsony (<70)')
ax3.set_xlabel('Időpont')
ax3.set_ylabel('Vércukor [mg/dL]')
ax3.grid(True)
ax3.legend(loc='upper right')

# Éjféli határok több napnál
midnight = times[0].normalize()
for d in range(1, a.days):
    for ax in (ax1, ax2, ax3):
        ax.axvline(midnight + pd.Timedelta(days=d), color='gray', linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()