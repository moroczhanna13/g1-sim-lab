"""Videó a járás közbeni integetésről: ugyanaz a mozgás, mint a 12_walk_and_wave.py-ban."""
import imageio
import mujoco
import numpy as np

from g1_utils import actuated_joints, load, pd_torque, set_pose, to_torque_mode
from walker import WALK_HEIGHT, Walker

# Integető testtartás és erősítések a jobb karra: ugyanaz, mint a 12_walk_and_wave.py-ban
WAVE = {"right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -1.4,
        "right_shoulder_yaw_joint": -1.6, "right_elbow_joint": -0.2}
KP_ARM, KD_ARM = 60.0, 2.0
DURATION = 9.0
OUT = "results/walk_and_wave.mp4"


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
decimation = round(0.02 / model.opt.timestep)

renderer = mujoco.Renderer(model, height=720, width=1280)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING       # a kamera követi a robotot
cam.trackbodyid = model.body("pelvis").id
cam.distance, cam.elevation, cam.azimuth = 3.0, -12, 150

frames, fps, step = [], 30, 0
while data.time < DURATION:
    if step % decimation == 0:                        # 50 Hz: új célszögek
        command = (0.5, 0, 0) if 1.0 < data.time < 6.0 else (0, 0, 0)
        q_target = walker.step(data, command)         # 1. réteg: járás
        a = smoothstep((data.time - 2.0) / 1.0) - smoothstep((data.time - 7.5) / 1.0)
        q_target[arm] = (1 - a) * walker.q0[arm] + a * wave_pose          # 2. réteg: a kar felemelése
        q_target[elbow] += a * 0.4 * np.sin(2 * np.pi * 1.2 * data.time)  # és az integetés
    data.ctrl[:] = pd_torque(model, data, q_target, kp, kd)               # 500 Hz: PD
    mujoco.mj_step(model, data)
    step += 1
    if len(frames) < data.time * fps:                 # 30 kép másodpercenként
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render())
renderer.close()

imageio.mimsave(OUT, frames, fps=fps)
print(f"kész: {OUT} ({len(frames)} kép, {len(frames) / fps:.0f} s), "
      f"megtett út: {data.qpos[0]:.2f} m, medence a végén: {data.qpos[2]:.2f} m")
