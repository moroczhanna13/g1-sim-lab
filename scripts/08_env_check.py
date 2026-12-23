import numpy as np
from gymnasium.utils.env_checker import check_env
from g1_stand_env import G1StandEnv

env = G1StandEnv()
check_env(env)
print("A környezet átment az ellenőrzésen.")

for policy in ("nulla", "véletlen"):
    lengths = []
    for episode in range(5):
        obs, info = env.reset(seed=episode)
        done, steps = False, 0
        while not done:
            if policy == "nulla":
                action = np.zeros(env.action_space.shape, dtype=np.float32)
            else:
                action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            done = terminated or truncated
        lengths.append(steps)
    print(f"{policy} akció: epizódhosszok {lengths} (250 = végig állt)")