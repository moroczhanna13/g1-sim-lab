import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from g1_utils import KNEES_BENT, load, pd_torque, pose_vector, set_pose  # noqa: E402


def test_model_sizes():
    model, _ = load()
    assert model.nu == 29
    assert model.nq == 36
    assert model.nv == 35


def test_pose_vector_puts_values_in_actuator_order():
    model, _ = load()
    q = pose_vector(model, KNEES_BENT)
    assert q.shape == (29,)
    knee = [model.joint(j).name for j in model.actuator_trnid[:, 0]].index("left_knee_joint")
    assert q[knee] == KNEES_BENT["left_knee_joint"]


def test_pd_torque_is_zero_at_rest_on_target():
    model, data = load()
    q0 = pose_vector(model, KNEES_BENT)
    set_pose(model, data, q0, 0.755)
    tau = pd_torque(model, data, q0, kp=500, kd=10)
    assert np.allclose(tau, 0.0)