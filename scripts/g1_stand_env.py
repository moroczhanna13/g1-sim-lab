"""G1StandEnv: a G1-nek egy lökés után is állva kell maradnia."""
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from g1_utils import (KNEES_BENT, KNEES_BENT_HEIGHT, dof_idx, load, pd_torque,
                      pose_vector, qpos_idx, set_pose, to_torque_mode)


class G1StandEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, max_push=0.5, episode_seconds=5.0, still=0.0):
        self.still = still  # mennyire büntetjük, ha a robot elmászkál
        self.model, self.data = load()
        to_torque_mode(self.model)
        self.q0 = pose_vector(self.model, KNEES_BENT)
        self.qi, self.di = qpos_idx(self.model), dof_idx(self.model)
        self.frame_skip = 10                      # 10 x 2 ms = 20 ms, vagyis 50 Hz-es irányítás
        self.max_steps = int(episode_seconds / (self.frame_skip * self.model.opt.timestep))
        self.max_push = max_push
        self.render_mode = render_mode
        self.renderer = None

        n = self.model.nu
        # Akció: minden ízületnél -1 és 1 közötti szám, ezt 0,3 rad-os eltéréssé skálázzuk az alapállástól
        self.action_space = spaces.Box(-1.0, 1.0, shape=(n,), dtype=np.float32)
        # Megfigyelés: magasság, irány (kvaternió), törzssebesség (6), ízületi szögek és sebességek
        obs_dim = 1 + 4 + 6 + n + n
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

    def _obs(self):
        d = self.data
        return np.concatenate([
            d.qpos[2:3], d.qpos[3:7], d.qvel[0:6],
            d.qpos[self.qi] - self.q0, d.qvel[self.di],
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        set_pose(self.model, self.data, self.q0, KNEES_BENT_HEIGHT)
        # Véletlen lökés vízszintes irányban
        self.data.qvel[0:2] = self.np_random.uniform(-self.max_push, self.max_push, size=2)
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        q_target = self.q0 + 0.3 * action
        for _ in range(self.frame_skip):
            self.data.ctrl[:] = pd_torque(self.model, self.data, q_target, 500.0, 10.0)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1

        height = self.data.qpos[2]
        w, x, y, z = self.data.qpos[3:7]
        upright = 1 - 2 * (x * x + y * y)          # 1, ha egyenes; csökken, ahogy dől
        reward = 1.0 + upright - 0.01 * float(np.sum(np.square(action)))
        reward -= self.still * float(np.sum(np.square(self.data.qvel[0:2])))
        terminated = bool(height < 0.5)           # elesett
        truncated = self.steps >= self.max_steps   # lejárt az idő
        return self._obs(), reward, terminated, truncated, {"height": height}

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.renderer.update_scene(self.data)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None