"""Videó a betanított policykról: ugyanaz a lökés, egymás mellett."""
import argparse
import pickle

import imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO

from g1_stand_env import G1StandEnv


def record(name, push, angle, seconds=5.0):
    """Lefuttat egy epizódot, és visszaadja a képkockákat."""
    env = G1StandEnv(episode_seconds=seconds)
    model = PPO.load(f"policies/{name}", device="cpu")
    with open(f"policies/{name}_norm.pkl", "rb") as f:
        norm = pickle.load(f)

    env.reset()
    env.data.qvel[0:2] = push * np.cos(angle), push * np.sin(angle)
    obs, done, frames = env._obs(), False, []

    renderer = mujoco.Renderer(env.model, height=480, width=480)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.0, 0.0, 0.7]                # a kamera NEM követi a robotot,
    camera.distance, camera.azimuth, camera.elevation = 4.0, 135, -20   # így látszik, ha elmászkál

    while not done:
        action = model.predict(norm.normalize_obs(obs), deterministic=True)[0]
        obs, _, fell, timeout, _ = env.step(action)
        done = fell or timeout
        if env.steps % 2 == 0:                        # 50 Hz-ből minden második: 25 kép/s
            renderer.update_scene(env.data, camera)
            frames.append(renderer.render())
    renderer.close()

    x, y = env.data.qpos[:2]
    print(f"{name}: {'elesett' if fell else 'állva maradt'}, elmozdulás: előre {x:+.2f} m, oldalra {y:+.2f} m")
    return frames


parser = argparse.ArgumentParser()
parser.add_argument("names", nargs="+", help="a policyk neve, pl. stand stand_still")
parser.add_argument("--push", type=float, default=0.6, help="lökés nagysága (m/s)")
parser.add_argument("--angle", type=float, default=0.0, help="iránya fokban: 0 = előre, 90 = balra, 180 = hátra")
parser.add_argument("--out", default="results/stand_compare.mp4")
args = parser.parse_args()

videos = [record(name, args.push, np.radians(args.angle)) for name in args.names]
length = max(len(v) for v in videos)
videos = [v + [v[-1]] * (length - len(v)) for v in videos]        # aki elesett, annak az utolsó képe marad
imageio.mimsave(args.out, [np.hstack(row) for row in zip(*videos)], fps=25)
print("kész:", args.out)