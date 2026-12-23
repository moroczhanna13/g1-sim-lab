import mujoco
import numpy as np
from g1_utils import load, to_torque_mode, pose_vector, set_pose, pd_torque, actuated_joints, KNEES_BENT, KNEES_BENT_HEIGHT

model, data = load()
to_torque_mode(model)
q_target = pose_vector(model, KNEES_BENT)
set_pose(model, data, q_target, KNEES_BENT_HEIGHT)

ARM = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
       "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
names = [model.joint(j).name for j in actuated_joints(model)]
arm_act = [names.index(n) for n in ARM]                       # helyük a ctrl-ben
arm_dof = [model.jnt_dofadr[model.joint(n).id] for n in ARM]  # helyük a qvel-ben (a Jacobi oszlopai)
arm_lo, arm_hi = model.jnt_range[[model.joint(n).id for n in ARM]].T

hand = model.body("left_wrist_yaw_link").id
target = data.xpos[hand] + np.array([0.25, 0.0, 0.20])        # 25 cm előre, 20 cm fel
jacp = np.zeros((3, model.nv))
LAMBDA, GAIN = 0.05, 0.01

while data.time < 4.0:
    if data.time > 0.5:                                       # fél másodperc állás után indul
        error = target - data.xpos[hand]
        mujoco.mj_jacBody(model, data, jacp, None, hand)
        J = jacp[:, arm_dof]
        dq = J.T @ np.linalg.solve(J @ J.T + LAMBDA**2 * np.eye(3), error)
        q_target[arm_act] = np.clip(q_target[arm_act] + GAIN * dq, arm_lo, arm_hi)
    data.ctrl[:] = pd_torque(model, data, q_target, 500, 10)
    mujoco.mj_step(model, data)

print(f"hiba a végén: {np.linalg.norm(target - data.xpos[hand]) * 100:.1f} cm, medence: {data.qpos[2]:.3f} m")