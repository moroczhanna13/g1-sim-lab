"""Rétegek egymásra építve: a lábakat a járásvezérlő, a jobb kart a saját mozdulatom irányítja."""
import imageio
import mujoco
import numpy as np

from g1_utils import actuated_joints, load, pd_torque, set_pose, to_torque_mode
from walker import WALK_HEIGHT, Walker

# Integető testtartás a jobb karra (rad); a többi ízület a járásvezérlőé marad
WAVE = {"right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -1.4,
        "right_shoulder_yaw_joint": -1.6, "right_elbow_joint": -0.2}
KP_ARM, KD_ARM = 60.0, 2.0


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


model, data = load()
model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
to_torque_mode(model)
walker = Walker(model)
kp, kd = walker.kp.copy(), walker.kd.copy()
names = [model.joint(j).name for j in actuated_joints(model)]
arm = [names.index(n) for n in WAVE]
elbow = names.index("right_elbow_joint")
kp[arm], kd[arm] = KP_ARM, KD_ARM                     # a karhoz kicsit merevebb szabályozó kell
wave_pose = np.array(list(WAVE.values()))

set_pose(model, data, walker.q0, WALK_HEIGHT)
renderer = mujoco.Renderer(model, height=720, width=1280)
camera = mujoco.MjvCamera()
camera.distance, camera.azimuth, camera.elevation = 3.0, 150, -12

frames, step = [], 0
while data.time < 9.0:
    if step % 10 == 0:                                # 50 Hz
        command = (0.5, 0, 0) if 1.0 < data.time < 6.0 else (0, 0, 0)
        q_target = walker.step(data, command)         # 1. réteg: járás
        a = smoothstep((data.time - 2.0) / 1.0) - smoothstep((data.time - 7.5) / 1.0)
        q_target[arm] = (1 - a) * walker.q0[arm] + a * wave_pose          # 2. réteg: a kar felemelése
        q_target[elbow] += a * 0.4 * np.sin(2 * np.pi * 1.2 * data.time)  # és az integetés
    data.ctrl[:] = pd_torque(model, data, q_target, kp, kd)
    mujoco.mj_step(model, data)
    if step % 20 == 0:                                # 25 kép/s
        camera.lookat[:] = data.body("pelvis").xpos
        renderer.update_scene(data, camera)
        frames.append(renderer.render())
    step += 1

imageio.mimsave("results/walk_and_wave.mp4", frames, fps=25)
print(f"megtett út: {data.qpos[0]:.2f} m, medence: {data.qpos[2]:.2f} m")