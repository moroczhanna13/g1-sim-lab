import mujoco

SCENE = "third_party/mujoco_menagerie/unitree_g1/scene.xml"
model = mujoco.MjModel.from_xml_path(SCENE)

print(f"qpos: {model.nq}, qvel: {model.nv}, aktuátor: {model.nu}, szenzor: {model.nsensor}")
print(f"időlépés: {model.opt.timestep} s")

# izületek: név, hol kezdődik a qpos-ban, mozgástartomány(rad)
for i in range(model.njnt):
    print(i, model.joint(i).name, "qpos-cím:", model.jnt_qposadr[i], "tartomány:", model.jnt_range[i])

# aktuátorok: melyik ízületet mozgatja, kp, erőkorlát
for i in range(model.nu):
    jid = model.actuator_trnid[i, 0]
    print(model.actuator(i).name, "->", model.joint(jid).name,
          "kp:", model.actuator_gainprm[i, 0], "erőkorlát:", model.actuator_forcerange[i])


data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
# giroszkóp és gyorsulásmérő adatok
print(data.sensor("imu-torso-angular-velocity").data)