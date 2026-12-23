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
| `nulla` (zero) | Every joint target set to 0 | Same pelvis height as `tart`: the leg targets are identical in both cases (all zero in the `stand` keyframe), only the arm targets differ |
| `ernyedt` (limp) | Actuators switched off (gain and bias set to 0) | Starts collapsing after ~0.4 s, settles with the pelvis at ~0.14 m |
| `lökés` (push) | Joints held stiff, pelvis given a 0.3 m/s forward push | Tips over as a rigid body, hits the ground at ~2.4 s |

**Takeaways**

- Stiff joints are not the same as balance. Undisturbed, the stiff robot stands in a perfectly symmetric simulation, but this is an unstable equilibrium: a small push is enough to topple it.
- Without actuator torque, the joints cannot carry the robot's weight, and it folds onto the ground.
- Keeping the G1 upright needs feedback: reading its state (e.g. the IMUs) and correcting the joint targets.

**Videos:** [push test](results/fall_lökés.mp4) · [limp test](results/fall_ernyedt.mp4)

---

## Phase 2 results: control and first movements

From here on the robot is driven with torques computed by my own PD controller, `τ = kp · (q_target − q) − kd · q̇`, starting from a slightly knees-bent pose.

### Tuning the PD controller

| `kp = 100`, `kd = 4`: too soft | `kp = 500`, `kd = 10`: stable | `kp = 500`, `kd = 40`: too much damping |
| :---: | :---: | :---: |
| ![The robot slowly tips over](results/pd_kp100_kd4.gif) | ![The robot stands still](results/pd_kp500_kd10.gif) | ![The robot shakes and collapses](results/pd_kp500_kd40.gif) |
| Cannot pull the joints back enough, falls after ~2 s | Stands for the whole 5 s | Starts shaking and collapses within 1 s |

The [pelvis height plot](results/pd_tuning.png) shows all five gain pairs. `kp = 200, kd = 5` and `kp = 2000, kd = 10` are stable as well.

### Moving between two poses

The robot bends its knees from a straight stance, once by blending the joint targets smoothly over 2 s and once by switching them instantly. Both end in the same pose, but the load on the knee is very different:

| Transition | Peak knee torque | Video |
| --- | --- | --- |
| Smooth (`smoothstep`) | 11 Nm | [watch](results/pose_transition_smooth.mp4) |
| Instant jump | 139 Nm (the actuator's limit) | [watch](results/pose_transition_jump.mp4) |

### Ankle strategy: staying up after a push

The ankle targets are corrected using the pitch angle and pitch rate of the pelvis. The table shows whether the robot is still standing 4 s after a forward push:

| Push | 0.30 m/s | 0.32 m/s | 0.34 m/s | 0.36 m/s | 0.38 m/s | 0.40 m/s |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Stiff joints | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |
| Ankle strategy | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |

The gain is small because the ankles can only apply as much torque as the length of the foot allows. Larger pushes need a step. ([video of the 0.36 m/s push](results/ankle_strategy_push0.36.mp4))

### Reaching for a point with inverse kinematics

The seven joints of the left arm move the wrist to the green target, using the Jacobian and damped least squares.

| Target 25 cm ahead | Target 1 m ahead |
| :---: | :---: |
| ![The wrist reaches the green target](results/reach_ik_25cm.gif) | ![The robot leans after the target and falls](results/reach_ik_1m.gif) |
| Final error 0.0 cm | Out of reach: the robot overbalances and falls |

The arm controller knows nothing about balance, so an unreachable target pulls the whole robot over.

### A Gymnasium environment for reinforcement learning

`G1StandEnv` wraps the simulation for the next phase. The task is to stay standing for 5 s after a random horizontal push.

| Part | Definition |
| --- | --- |
| Observation | 69 values: pelvis height, orientation and velocity, joint angles and velocities |
| Action | 29 values in [−1, 1], scaled to ±0.3 rad around the knees-bent pose, applied at 50 Hz |
| Reward | +1 per step, plus an upright term, minus a small action penalty |
| Episode end | Pelvis below 0.5 m (fall) or 5 s elapsed |

Baselines over 5 episodes: holding the pose (zero action) survives 3 of 5, random actions always fall within about 1.2 s. A trained policy has to beat the first one.

One known gap: the reward only checks that the robot is upright, not that it stays in place.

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

pip install -r requirements.txt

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

Run the tests of the shared helper functions:

```bash
pip install pytest
python -m pytest tests
```

---

## Scripts

| Script | What it does | Output |
| --- | --- | --- |
| [`01_inspect_model.py`](scripts/01_inspect_model.py) | Prints the model's sizes and timestep, every joint (`qpos` address, range) and every actuator (driven joint, `kp`, force limit), then reads the torso gyroscope | Console |
| [`02_drop_test.py`](scripts/02_drop_test.py) | Simulates 3 s in the four test cases above and plots the pelvis height | `results/drop_test.png` |
| [`03_record_video.py`](scripts/03_record_video.py) | Records the reaching movement for 4 s, with a camera that tracks the pelvis and a green marker at the target | MP4 in `results/` |
| [`04_pd_tuning.py`](scripts/04_pd_tuning.py) | Holds the knees-bent pose with five different `kp`/`kd` pairs and plots the pelvis height | `results/pd_tuning.png` |
| [`05_pose_transition.py`](scripts/05_pose_transition.py) | Compares a smooth and an instant change between two poses | Console: peak knee torque |
| [`06_ankle_strategy.py`](scripts/06_ankle_strategy.py) | Pushes the robot forward at six speeds, with and without the ankle strategy | Console: standing or not |
| [`07_reach_ik.py`](scripts/07_reach_ik.py) | Moves the left wrist to a target point with damped least squares inverse kinematics | Console: final error |
| [`08_env_check.py`](scripts/08_env_check.py) | Checks `G1StandEnv` with Gymnasium's `check_env`, then runs zero and random actions | Console: episode lengths |
| [`g1_utils.py`](scripts/g1_utils.py) | Shared helpers: loading the model, joint indexing, poses, torque mode, PD controller | Imported by the other scripts |
| [`g1_stand_env.py`](scripts/g1_stand_env.py) | The `G1StandEnv` Gymnasium environment | Imported by `08_env_check.py` |


---

## Development log

Daily notes are in [`NAPLO.md`](NAPLO.md) (in Hungarian).