"""A G1 a kész járásvezérlővel sétál: előre, oldalra, fordul, megáll."""
import mujoco

from g1_utils import load, pd_torque, set_pose, to_torque_mode
from walker import WALK_HEIGHT, Walker

# (meddig, (vx, vy, wz)): a parancsok sorban
PLAN = [(2.0, (0, 0, 0)), (7.0, (0.6, 0, 0)), (11.0, (0, 0.3, 0)), (15.0, (0.3, 0, 0.6)), (18.0, (0, 0, 0))]

model, data = load()
to_torque_mode(model)
walker = Walker(model)
set_pose(model, data, walker.q0, WALK_HEIGHT)
decimation = round(0.02 / model.opt.timestep)

step = 0
for until, command in PLAN:
    t0, start = data.time, data.qpos[:2].copy()
    while data.time < until:
        if step % decimation == 0:                    # 50 Hz: új célszögek a policytól
            q_target = walker.step(data, command)
        data.ctrl[:] = pd_torque(model, data, q_target, walker.kp, walker.kd)   # 500 Hz: PD
        mujoco.mj_step(model, data)
        step += 1
    dx, dy = data.qpos[:2] - start
    print(f"parancs {command}: elmozdulás ({dx:+.2f}, {dy:+.2f}) m, "
          f"{data.time - t0:.0f} s alatt, medence {data.qpos[2]:.2f} m")