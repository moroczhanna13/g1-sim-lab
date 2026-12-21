import mujoco
import imageio

SCENE = "third_party/mujoco_menagerie/unitree_g1/scene.xml"
model = mujoco.MjModel.from_xml_path(SCENE)
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)

data.qvel[0] = 0.3

renderer = mujoco.Renderer(model, height=480, width=640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING       # a kamera követi a robotot
cam.trackbodyid = model.body("pelvis").id
cam.distance, cam.elevation, cam.azimuth = 3.0, -15, 90

frames, fps = [], 30
while data.time < 4.0:
    mujoco.mj_step(model, data)
    if len(frames) < data.time * fps:                # 30 kép másodpercenként
        renderer.update_scene(data, camera=cam)
        frames.append(renderer.render())

imageio.mimsave("results/fall_lökés.mp4", frames, fps=fps)