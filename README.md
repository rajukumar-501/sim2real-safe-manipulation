# Sim-to-Real Arm Validator + Safe Manipulation

A toolkit for **checking robot simulation against "real" hardware** on a 7-DOF Franka Panda-style arm:
kinematics written from scratch, a physics simulator in MuJoCo, a hidden "real twin" with realistic
errors, and diagnostics that measure (and then reduce) the sim-to-real gap.

## Why
Simulation is only useful when you know how far it is from the real robot. This project answers three questions:
1. **Is my model correct?** Hand-written FK/Jacobian checked against MuJoCo to 1e-9.
2. **How big is the sim-to-real gap, and when does it grow?** The same controller runs on the simulator and on a hidden "real" twin with link-length errors, encoder offsets, ±10 % mass error, friction and sensor noise. The trajectory speed is then swept.
3. **Can we close the gap?** Kinematic calibration from noisy tracker measurements recovers the real geometry.

## Results (NumPy experiments, reproducible with seed 0)
| Experiment | Result |
|---|---|
| E3 Calibration (60 poses, 0.2 mm tracker noise) | held-out error **5.47 mm → 0.36 mm (−93.5 %)**, at the noise floor |
| E3 Learning curve | about 45 poses are enough to reach the noise floor |
| E4 IK, single start | 62.7 % success on 300 random reachable targets |
| E4 IK, 10 random restarts | **98.0 %** success |

E1 (FK/Jacobian vs MuJoCo) and E2 (sim-to-real gap vs speed) appear in `results/report.md` after a full run.

![calibration](results/e3_calibration.png)

## Part 2: Safe learned manipulation (`s2r/manip`)
The validated kinematics feed a learning pipeline. A tabletop **reaching-to-grasp** task, where the tool tip must reach the centre of a randomly placed cube 2.5 cm above the table:

1. **Scripted expert:** a Cartesian resolved-rate controller (pre-grasp, then vertical descent) built on the from-scratch FK/Jacobian.
2. **Demonstrations with DART noise injection:** noisy actions are executed and clean expert actions recorded, so the data covers the states a learned policy drifts into (covariate shift).
3. **Action-chunked behaviour cloning:** an MLP predicts the next *k = 5* joint increments, executed open-loop (the ACT/VLA-style action head). It uses PyTorch when installed, with a NumPy fallback of the same architecture.
4. **Domain randomization at every reset:** a new hidden "real" arm (geometry errors), actuator lag, encoder noise and cube-perception noise. The MuJoCo backend also randomizes link masses and joint friction.
5. **Deterministic pre-actuation safety filter:** EMA smoothing, a joint-speed clamp, joint limits, and a **table-floor guard** that predicts the commanded TCP height with forward kinematics and applies a minimum-norm Jacobian correction (or stops).

### Benchmark (50 identical randomized episodes per condition, kinematic backend)
| | Condition | Success | Table collisions |
|---|---|---|---|
| A | Expert | 100 % | 0 % |
| B | BC, k=5, no filter | 88 % | 0 % |
| **C** | **BC, k=5 + safety filter** | **90 %** | **0 %** |
| D | BC, **k=1** + filter (no chunking) | 72 % | 0 % |
| E | BC, k=5, **no DART** + filter | 68 % | 0 % |
| F | BC, k=5, **trained without DR** + filter | 0 % | 0 % |
| G | Stress world (≈4× sensor noise, slower actuators), no filter | 48 % | **10 %** |
| H | Stress world + safety filter | 46 % | **0 %** |

**Findings:** action chunking adds 18 points and DART adds 22 points. Without domain randomization the policy fails completely in the randomized world. In an unseen stress world the filter removes every table collision (5 → 0) at almost no cost in success.

![manipulation benchmark](results/manip/manip_benchmark.png)

## Structure
```
s2r/
  robot_params.py   DH + dynamics params, RealityGap, make_real_arm()
  kinematics.py     FK, geometric Jacobian, damped-least-squares IK (+ null space, restarts)
  mjcf_builder.py   generates the MuJoCo model straight from the DH params
  simulation.py     computed-torque controller (nominal model only), episodes, gap metrics
  calibration.py    nonlinear least-squares DH identification
  manip/env.py      reaching task, domain randomization, kinematic + MuJoCo backends
  manip/expert.py   scripted Cartesian expert
  manip/policy.py   action-chunked BC (PyTorch / NumPy MLP), chunk dataset builder
  manip/safety.py   pre-actuation safety filter
experiments/run_all.py   E1–E4, plots, CSVs, report.md
experiments/run_manip.py safe-manipulation benchmark (conditions A–H)
tests/                   unit tests (Jacobian vs finite differences, IK, calibration, MJCF geometry)
```

## Run
```bash
pip install -r requirements.txt
python -m pytest -q                       # 12 tests
python -m experiments.run_all             # all experiments -> results/
python -m experiments.run_all --no-mujoco # E3, E4 only
python -m experiments.run_manip           # manipulation benchmark (~1-2 min)
python -m experiments.run_manip --backend mujoco   # same, with full rigid-body dynamics
```
On Kaggle/Colab: upload the folder, `!pip install mujoco`, then run the same commands.

## Method notes
- **Modified DH (Craig)** for the Panda. The MJCF body for link *i* is placed at `[a, −sin α·d, cos α·d]` with orientation `Rx(α)·Rz(offset)`, so injected errors appear identically in the simulator and in the kinematics.
- **Controller**: computed torque `τ = M(q)(q̈_d + Kp e + Kd ė) + h(q, q̇)`, using the *nominal* model on both plants. Model mismatch therefore shows up as tracking error, as it does on hardware.
- **Calibration**: position-only data cannot identify every DH parameter, so a small Tikhonov term keeps unidentifiable ones at nominal. Success is judged on **held-out poses**, not on the parameter values.
- Dynamic parameters are approximate (not Franka's official identified values).

## Next steps
- Replace the synthetic twin with logged data from a real arm (or a higher-fidelity model such as MuJoCo Menagerie's Panda)
- Dynamic parameter identification (masses, friction) from torque logs
- Image-based policy (camera instead of a given cube position) and a gripper for full pick-and-place
- Temporal ensembling of overlapping action chunks; DAgger instead of DART
