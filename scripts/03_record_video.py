import mujoco
import imageio
import numpy as np
import g1_utils

KP, KD = 500, 10

model, data = g1_utils.load()
g1_utils.to_torque_mode(model)
q_target = g1_utils.pose_vector(model, g1_utils.KNEES_BENT)
g1_utils.set_pose(model, data, q_target, g1_utils.KNEES_BENT_HEIGHT)

# Ugyanaz az IK-beállítás, mint a 07_reach_ik.py-ban
ARM = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
       "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"]
names = [model.joint(j).name for j in g1_utils.actuated_joints(model)]
arm_act = [names.index(n) for n in ARM]                       # helyük a ctrl-ben
arm_dof = [model.jnt_dofadr[model.joint(n).id] for n in ARM]  # helyük a qvel-ben (a Jacobi oszlopai)
arm_lo, arm_hi = model.jnt_range[[model.joint(n).id for n in ARM]].T

hand = model.body("left_wrist_yaw_link").id
target = data.xpos[hand] + np.array([0.25, 0.0, 0.20])        # 25 cm előre, 20 cm fel
jacp = np.zeros((3, model.nv))
LAMBDA, GAIN = 0.05, 0.01

renderer = mujoco.Renderer(model, height=480, width=640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING       # a kamera követi a robotot
cam.trackbodyid = model.body("pelvis").id
cam.distance, cam.elevation, cam.azimuth = 2.0, -15, 135


def draw_target(scene):
    """Zöld gömb a célpontnál, hogy látszódjon, hova nyúl a kéz."""
    if scene.ngeom < scene.maxgeom:
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.03, 0, 0]), target, np.eye(3).flatten(),
                            np.array([0.1, 0.9, 0.1, 0.7], dtype=np.float32))
        scene.ngeom += 1


frames, fps = [], 30
while data.time < 4.0:
    if data.time > 0.5:                                       # fél másodperc állás után indul
        error = target - data.xpos[hand]
        mujoco.mj_jacBody(model, data, jacp, None, hand)
        J = jacp[:, arm_dof]
        dq = J.T @ np.linalg.solve(J @ J.T + LAMBDA**2 * np.eye(3), error)
        q_target[arm_act] = np.clip(q_target[arm_act] + GAIN * dq, arm_lo, arm_hi)
    data.ctrl[:] = g1_utils.pd_torque(model, data, q_target, KP, KD)
    mujoco.mj_step(model, data)
    if len(frames) < data.time * fps:                # 30 kép másodpercenként
        renderer.update_scene(data, camera=cam)
        draw_target(renderer.scene)
        frames.append(renderer.render())

print(f"hiba a végén: {np.linalg.norm(target - data.xpos[hand]) * 100:.1f} cm, medence: {data.qpos[2]:.3f} m")
imageio.mimsave("results/reach_ik.mp4", frames, fps=fps)
