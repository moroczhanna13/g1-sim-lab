import mujoco
from g1_utils import (load, to_torque_mode, pose_vector, set_pose, pd_torque, pelvis_pitch,
                      actuated_joints, KNEES_BENT, KNEES_BENT_HEIGHT)


def run(push, k_p=0.0, k_d=0.0, seconds=4.0):
    model, data = load()
    to_torque_mode(model)
    q0 = pose_vector(model, KNEES_BENT)
    set_pose(model, data, q0, KNEES_BENT_HEIGHT)
    names = [model.joint(j).name for j in actuated_joints(model)]
    ankles = [names.index("left_ankle_pitch_joint"), names.index("right_ankle_pitch_joint")]

    data.qvel[0] = push                              # lökés előre (m/s)
    while data.time < seconds:
        q_target = q0.copy()
        pitch = pelvis_pitch(data)                   # dőlés (pozitív: előre)
        pitch_rate = data.qvel[4]                    # dőlési sebesség (rad/s)
        q_target[ankles] += k_p * pitch + k_d * pitch_rate   # bokastratégia
        data.ctrl[:] = pd_torque(model, data, q_target, 500, 10)
        mujoco.mj_step(model, data)
    return data.qpos[2] > 0.6                        # True, ha a végén még áll


print("lökés  | nélküle | bokastratégiával")
for push in [0.30, 0.32, 0.34, 0.36, 0.38, 0.40]:
    print(f"{push:.2f} m/s | {str(run(push)):7} | {run(push, k_p=1.0, k_d=0.1)}")