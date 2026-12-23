import mujoco
import matplotlib.pyplot as plt
from g1_utils import load, to_torque_mode, pose_vector, set_pose, pd_torque, KNEES_BENT, KNEES_BENT_HEIGHT


def run(kp, kd, seconds=5.0):
    model, data = load()
    to_torque_mode(model)
    q0 = pose_vector(model, KNEES_BENT)
    set_pose(model, data, q0, KNEES_BENT_HEIGHT)
    t, z = [], []
    while data.time < seconds:
        data.ctrl[:] = pd_torque(model, data, q0, kp, kd)
        mujoco.mj_step(model, data)
        t.append(data.time)
        z.append(data.qpos[2])
    return t, z


for kp, kd in [(100, 4), (200, 5), (500, 10), (500, 40), (2000, 10)]:
    t, z = run(kp, kd)
    plt.plot(t, z, label=f"kp={kp}, kd={kd}")

plt.xlabel("idő [s]")
plt.ylabel("medence magassága [m]")
plt.legend()
plt.savefig("results/pd_tuning.png", dpi=150)