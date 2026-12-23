import mujoco
import numpy as np
from g1_utils import load, to_torque_mode, pose_vector, set_pose, pd_torque, actuated_joints, KNEES_BENT


def smoothstep(s):
    """0-ból 1-be megy, az elején és a végén lassan (S alakú görbe)."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def run(smooth, seconds=3.5):
    model, data = load()
    to_torque_mode(model)
    q_straight = pose_vector(model, {})          # egyenes állás: minden szög 0
    q_bent = pose_vector(model, KNEES_BENT)
    set_pose(model, data, q_straight, 0.79)
    knee = [model.joint(j).name for j in actuated_joints(model)].index("left_knee_joint")
    peak = 0.0
    while data.time < seconds:
        if smooth:
            a = smoothstep((data.time - 1.0) / 2.0)   # 1 s várakozás, aztán 2 s alatt átvált
        else:
            a = 1.0 if data.time > 1.0 else 0.0       # azonnali ugrás
        q_target = (1 - a) * q_straight + a * q_bent
        data.ctrl[:] = pd_torque(model, data, q_target, 500, 10)
        mujoco.mj_step(model, data)
        peak = max(peak, abs(data.actuator_force[knee]))
    return peak, data.qpos[2]


for smooth in (True, False):
    peak, height = run(smooth)
    label = "sima átmenet" if smooth else "azonnali ugrás"
    print(f"{label}: térdnyomaték csúcsa {peak:.0f} Nm, medence a végén {height:.3f} m")