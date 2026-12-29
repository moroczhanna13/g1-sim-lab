"""Walker: kész, előre betanított járásvezérlő (Holosoma) a G1-hez.

Sebességparancsot kap (vx, vy, forgás), és 50 Hz-en ízületi célszögeket ad vissza.
"""
import json

import mujoco
import numpy as np
import onnx
import onnxruntime as ort

from g1_utils import dof_idx, pose_vector, qpos_idx

POLICY = "policies/fastsac_g1_29dof.onnx"

# Az a testtartás, amelyhez képest a policy az eltéréseket adja (a Holosoma konfigurációjából)
WALK_POSE = {
    "left_hip_pitch_joint": -0.312, "left_knee_joint": 0.669, "left_ankle_pitch_joint": -0.363,
    "right_hip_pitch_joint": -0.312, "right_knee_joint": 0.669, "right_ankle_pitch_joint": -0.363,
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": 0.6,
    "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.2, "right_elbow_joint": 0.6,
}
WALK_HEIGHT = 0.76
CONTROL_DT = 0.02      # 50 Hz
ACTION_SCALE = 0.25
GAIT_PERIOD = 1.0      # egy teljes lépésciklus hossza (s)
ARMS = slice(15, 29)   # a 29 aktuátorból az utolsó 14 a két kar


class Walker:
    def __init__(self, model, policy=POLICY):
        self.session = ort.InferenceSession(policy, providers=["CPUExecutionProvider"])
        meta = {p.key: p.value for p in onnx.load(policy).metadata_props}
        self.kp = np.array(json.loads(meta["kp"]))     # a tanításnál használt erősítések
        self.kd = np.array(json.loads(meta["kd"]))
        self.q0 = pose_vector(model, WALK_POSE)
        self.qi, self.di = qpos_idx(model), dof_idx(model)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(29)
        self.phase = np.array([0.0, np.pi])            # a két láb fél ciklussal eltolva lép

    def step(self, data, command):
        """command = (vx, vy, wz) m/s-ban és rad/s-ban. Visszaadja a 29 célszöget."""
        command = np.asarray(command, dtype=float)
        if np.linalg.norm(command) < 0.01:
            phase = np.array([np.pi, np.pi])           # megállásnál mindkét láb a talajon
            self.phase = np.array([0.0, np.pi])
        else:
            phase = self.phase
            self.phase = np.mod(self.phase + 2 * np.pi * CONTROL_DT / GAIT_PERIOD + np.pi, 2 * np.pi) - np.pi

        # Merre van „lefelé” a robot saját nézőpontjából: ebből érzi a dőlést
        gravity, quat_inv = np.zeros(3), np.zeros(4)
        mujoco.mju_negQuat(quat_inv, data.qpos[3:7])
        mujoco.mju_rotVecQuat(gravity, np.array([0.0, 0.0, -1.0]), quat_inv)

        q, qd = data.qpos[self.qi].copy(), data.qvel[self.di].copy()
        q[ARMS], qd[ARMS] = self.q0[ARMS], 0.0          # a karok mozgását elrejtjük a policy elől

        obs = np.concatenate([
            self.last_action,                          # 29: az előző akció
            0.25 * data.qvel[3:6],                     # 3: a törzs szögsebessége
            command[2:3], command[0:2],                # 1 + 2: a parancs
            np.cos(phase),                             # 2: hol tart a lépésciklus
            q - self.q0,                               # 29: ízületi szögek
            0.05 * qd,                                 # 29: ízületi sebességek
            gravity,                                   # 3
            np.sin(phase),                             # 2
        ]).astype(np.float32)[None]
        self.last_action = self.session.run(None, {"actor_obs": obs})[0][0].astype(float)
        return self.q0 + ACTION_SCALE * self.last_action