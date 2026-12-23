"""Közös segédfüggvények a G1-es szkriptekhez."""
import mujoco
import numpy as np

SCENE = "third_party/mujoco_menagerie/unitree_g1/scene.xml"

# Enyhén behajlított térdű testtartás, a Menagerie scene_mjx.xml "knees_bent" keyframe-je alapján.
# Ami nincs benne, az 0
KNEES_BENT = {
    "left_hip_pitch_joint": -0.312, "left_knee_joint": 0.669, "left_ankle_pitch_joint": -0.363,
    "right_hip_pitch_joint": -0.312, "right_knee_joint": 0.669, "right_ankle_pitch_joint": -0.363,
    "waist_pitch_joint": 0.073,
    "left_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.22, "left_elbow_joint": 1.0,
    "right_shoulder_pitch_joint": 0.2, "right_shoulder_roll_joint": -0.22, "right_elbow_joint": 1.0,
}
KNEES_BENT_HEIGHT = 0.755  # a medence magassága ebben a testtartásban (m)

#modell betöltése és állapot létrehozása
def load(scene=SCENE):
    model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    return model, data

#mwlyik ízületet mozgatja az aktuátor
def actuated_joints(model):
    return model.actuator_trnid[:, 0]

#mozgatott izületek helye a qpos-ban, az aktuátorok sorrendjében
def qpos_idx(model):
    return model.jnt_qposadr[actuated_joints(model)]

# mozgatott ízületek helye a qvel-ben, az aktuátorok sorrendjében
def dof_idx(model):
    return model.jnt_dofadr[actuated_joints(model)]

#Szótárból (ízületnév -> szög) 29 elemű célszög-vektort készít
def pose_vector(model, pose):
    names = [model.joint(j).name for j in actuated_joints(model)]
    return np.array([pose.get(n, 0.0) for n in names])

#pozíció-aktuátorokat motorrá alakítja, ezután a ctrl közvetlenül a nyomaték (Nm
def to_torque_mode(model):
    model.actuator_gainprm[:, 0] = 1.0
    model.actuator_biasprm[:, :3] = 0.0
    model.actuator_ctrllimited[:] = 0  # a ctrl-korlát eddig szögtartomány volt, nyomatéknál nem kell

#Álló helyzetben, sebesség nélkül a megadott testtartásba és magasságba teszi a robotot
def set_pose(model, data, q_pose, height):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = height
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qpos[qpos_idx(model)] = q_pose
    mujoco.mj_forward(model, data)

#PD-szabályozó: nyomaték = kp * (célszög - szög) - kd * szögsebesség
def pd_torque(model, data, q_target, kp, kd):
    q = data.qpos[qpos_idx(model)]
    qd = data.qvel[dof_idx(model)]
    return kp * (q_target - q) - kd * qd

# A medence előre-hátra dőlése radiánban, a qpos-ban tárolt kvaternióból.
def pelvis_pitch(data):
    w, x, y, z = data.qpos[3:7]
    return np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))