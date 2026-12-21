# G1 Sim Lab


Experimenting with the Unitree G1 humanoid robot in the MuJoCo physics simulator.

The goal is to understand the G1 step by step: first the model itself, then joint control, then learning-based control with reinforcement learning and imitation learning.

---

## Phase 1 results: what happens without a balance controller?

![Pelvis height over time in four test cases](results/drop_test.png)

`scripts/02_drop_test.py` starts the G1 from its `stand` keyframe and tracks the height of the pelvis for 3 seconds in four cases:

| Case | Setup | What happens |
| --- | --- | --- |
| `tart` (hold) | Position actuators hold the starting joint angles | Stays upright for the whole 3 s |
| `nulla` (zero) | Every joint target set to 0 | Same as `tart`: the two curves overlap, because both cases command the same targets |
| `ernyedt` (limp) | Actuators switched off (gain and bias set to 0) | Starts collapsing after ~0.4 s, settles with the pelvis at ~0.14 m |
| `lökés` (push) | Joints held stiff, pelvis given a 0.3 m/s forward push | Tips over as a rigid body, hits the ground at ~2.4 s |

**Takeaways**

- Stiff joints are not the same as balance. Undisturbed, the stiff robot stands in a perfectly symmetric simulation, but this is an unstable equilibrium: a small push is enough to topple it.
- Without actuator torque, the joints cannot carry the robot's weight, and it folds onto the ground.
- Keeping the G1 upright needs feedback: reading its state (e.g. the IMUs) and correcting the joint targets.

**Videos:** [push test](results/fall_lökés.mp4) · [limp test](results/fall_ernyedt.mp4)

---

## The model

The robot model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) (`unitree_g1/scene.xml`).

| Property | Value |
| --- | --- |
| Joints | 29 hinge joints (legs 2 × 6, waist 3, arms 2 × 7) + 1 free joint on the pelvis |
| State size | `qpos`: 36 (7 for the free joint + 29 joint angles), `qvel`: 35 |
| Actuators | 29 position actuators, `kp = 500` |
| Sensors | 2 IMUs (torso and pelvis), each with a gyroscope and an accelerometer |
| Keyframe | `stand` |

---

## Getting started

```bash
git clone https://github.com/moroczhanna13/g1-sim-lab.git
cd g1-sim-lab

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate

pip install mujoco numpy matplotlib "imageio[ffmpeg]"

# Robot models (not part of this repository)
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie

# Output folder for plots and videos
mkdir results
```

Open the G1 in the interactive viewer:

```bash
python -m mujoco.viewer --mjcf=third_party/mujoco_menagerie/unitree_g1/scene.xml
```

Run the scripts from the repository root, because the model and output paths are relative to it.

---

## Scripts

| Script | What it does | Output |
| --- | --- | --- |
| [`01_inspect_model.py`](scripts/01_inspect_model.py) | Prints the model's sizes and timestep, every joint (`qpos` address, range) and every actuator (driven joint, `kp`, force limit), then reads the torso gyroscope | Console |
| [`02_drop_test.py`](scripts/02_drop_test.py) | Simulates 3 s in the four test cases above and plots the pelvis height | `results/drop_test.png` |
| [`03_record_video.py`](scripts/03_record_video.py) | Pushes the robot forward at 0.3 m/s and records 4 s with a camera that tracks the pelvis | `results/fall_lökés.mp4` |


---

## Development log

Daily notes are in [`NAPLO.md`](NAPLO.md) (in Hungarian).