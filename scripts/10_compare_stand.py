"""Mekkora lökést bír ki a robot? Mereven tartott ízületek és a betanított PPO-policy összehasonlítása."""
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from g1_stand_env import G1StandEnv

TRIALS = 40
NAME = sys.argv[1] if len(sys.argv) > 1 else "stand" # melyik betanított policy
env = G1StandEnv()
model = PPO.load(f"policies/{NAME}", device="cpu")
with open(f"policies/{NAME}_norm.pkl", "rb") as f:      # a tanításkor használt normalizálás
    norm = pickle.load(f)


def survival(push, use_policy):
    """Adott nagyságú, véletlen irányú lökések: hány százalékban marad állva, és mennyit mozdul el."""
    rng, stood, drift = np.random.default_rng(1), 0, []
    for _ in range(TRIALS):
        env.reset()
        angle = rng.uniform(0, 2 * np.pi)
        env.data.qvel[0:2] = push * np.cos(angle), push * np.sin(angle)
        obs, done = env._obs(), False
        while not done:
            action = model.predict(norm.normalize_obs(obs), deterministic=True)[0] if use_policy else np.zeros(29)
            obs, _, fell, timeout, _ = env.step(action)
            done = fell or timeout
        stood += not fell
        drift.append(np.linalg.norm(env.data.qpos[:2]))
    return 100 * stood / TRIALS, np.mean(drift)


pushes = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
stiff, trained = [survival(p, False) for p in pushes], [survival(p, True) for p in pushes]
print("lökés   | merev | PPO  | PPO: ennyit mozdult el")
for p, a, b in zip(pushes, stiff, trained):
    print(f"{p:.1f} m/s | {a[0]:4.0f}% | {b[0]:3.0f}% | {b[1]:.2f} m")

plt.plot(pushes, [a[0] for a in stiff], "o-", label="merev ízületek")
plt.plot(pushes, [b[0] for b in trained], "o-", label="PPO-policy")
plt.xlabel("lökés (m/s)"); plt.ylabel("állva marad (%)"); plt.legend(); plt.grid()
plt.savefig(f"results/{NAME}_ppo.png", dpi=150)