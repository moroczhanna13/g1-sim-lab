import mujoco
import numpy as np
import matplotlib.pyplot as plt

SCENE = "third_party/mujoco_menagerie/unitree_g1/scene.xml"

def run(mode, seconds=3.0):
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("stand").id)

    jids = model.actuator_trnid[:, 0]   # melyik ízületet mozgatja az aktuátor
    if mode == "tart":   # tartsa a kiinduló szögeket
        data.ctrl[:] = data.qpos[model.jnt_qposadr[jids]]
    elif mode == "nulla":   # minden célszög 0
        data.ctrl[:] = 0
    elif mode == "ernyedt":   # aktuátorok kikapcsolva
        model.actuator_gainprm[:, 0] = 0
        model.actuator_biasprm[:, :3] = 0
    elif mode == "lökés":
        data.qvel[0] = 0.3   # 0,3 m/s előre

    t, z = [], []
    while data.time < seconds:
        mujoco.mj_step(model, data)
        t.append(data.time)
        z.append(data.qpos[2])                       # a medence magassága
    return np.array(t), np.array(z)

for mode in ["tart", "nulla", "ernyedt", "lökés"]:
    t, z = run(mode)
    plt.plot(t, z, label=mode)

plt.xlabel("idő [s]")
plt.ylabel("medence magassága [m]")
plt.legend()
plt.savefig("results/drop_test.png", dpi=150)