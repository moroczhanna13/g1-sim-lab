"""PPO-tanítás CPU-n: a G1 tanuljon meg lökés után állva maradni."""
import argparse

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from g1_stand_env import G1StandEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--push", type=float, default=1.0)
    parser.add_argument("--still", type=float, default=0.0)
    parser.add_argument("--out", default="policies/stand")
    args = parser.parse_args()

    torch.set_num_threads(1)  # kis hálónál a több szál csak lassít
    env = make_vec_env(G1StandEnv, n_envs=args.envs, seed=0, vec_env_cls=SubprocVecEnv,
                       env_kwargs={"max_push": args.push, "still": args.still})
    env = VecNormalize(env, clip_obs=10.0) # a megfigyelések nagyságrendje nagyon eltér

    model = PPO("MlpPolicy", env, n_steps=512, batch_size=512, n_epochs=5, learning_rate=3e-4,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                policy_kwargs={"net_arch": [256, 128], "log_std_init": -1.0},
                tensorboard_log="runs", verbose=1, device="cpu")
    model.learn(args.steps, tb_log_name="stand")
    model.save(args.out)
    env.save(args.out + "_norm.pkl") # a normalizálás adatai is kellenek a futtatáshoz