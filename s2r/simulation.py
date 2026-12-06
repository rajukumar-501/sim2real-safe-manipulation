"""
Run the same trajectory and controller on the nominal simulator and on the
hidden 'real' twin, and log everything needed to measure the sim-to-real gap.

Requires: pip install mujoco
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import mujoco

from .robot_params import ArmParams, RealityGap, Q_HOME
from .mjcf_builder import build_mjcf


def load_model(p: ArmParams, timestep: float = 0.001):
    """Build a MuJoCo model and data object from arm parameters."""
    model = mujoco.MjModel.from_xml_string(build_mjcf(p, timestep))
    return model, mujoco.MjData(model)


def sinusoid_trajectory(t: float, speed: float, q0: np.ndarray = Q_HOME,
                        amp: np.ndarray | None = None, base_freq: float = 0.25):
    """Return desired (q, qd, qdd) at time t for a smooth multi-joint sinusoid.

    `speed` scales the frequency, so speed=2 moves the same path twice as fast.
    Each joint gets a slightly different frequency to excite coupled dynamics.
    """
    amp = np.array([0.6, 0.4, 0.5, 0.4, 0.6, 0.4, 0.6]) if amp is None else amp
    w = 2 * np.pi * base_freq * speed * (1 + 0.1 * np.arange(7))
    q = q0 + amp * np.sin(w * t)
    qd = amp * w * np.cos(w * t)
    qdd = -amp * w ** 2 * np.sin(w * t)
    return q, qd, qdd


@dataclass
class Controller:
    """Computed-torque controller that only knows the NOMINAL model.

    tau = M(q) (qdd_des + Kp e + Kd ed) + bias(q, qd). When applied to the real
    twin, its model errors show up as tracking error — exactly what happens on
    hardware.
    """
    model: mujoco.MjModel
    kp: float = 400.0
    kd: float = 40.0

    def __post_init__(self):
        """Allocate a scratch MjData used only to evaluate nominal dynamics."""
        self.data = mujoco.MjData(self.model)
        self.M = np.zeros((self.model.nv, self.model.nv))

    def __call__(self, q, qd, q_des, qd_des, qdd_des) -> np.ndarray:
        """Return the joint torques for the measured state and the desired state."""
        self.data.qpos[:] = q
        self.data.qvel[:] = qd
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_fullM(self.model, self.M, self.data.qM)
        a = qdd_des + self.kp * (q_des - q) + self.kd * (qd_des - qd)
        return self.M @ a + self.data.qfrc_bias


def run_episode(plant_params: ArmParams, controller: Controller, speed: float,
                duration: float = 8.0, gap: RealityGap | None = None,
                seed: int = 0, log_every: int = 10) -> pd.DataFrame:
    """Simulate one trajectory on a plant (nominal or real) and return a log DataFrame.

    If `gap` is given, encoder/velocity noise is added to what the controller
    sees, mimicking real sensors. The log contains time, desired and true joint
    angles, applied torques and the true flange position.
    """
    rng = np.random.default_rng(seed)
    model, data = load_model(plant_params, controller.model.opt.timestep)
    q0, qd0, _ = sinusoid_trajectory(0.0, speed)
    data.qpos[:] = q0
    data.qvel[:] = qd0
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "flange")

    rows = []
    n_steps = int(duration / model.opt.timestep)
    for k in range(n_steps):
        t = k * model.opt.timestep
        q_des, qd_des, qdd_des = sinusoid_trajectory(t, speed)
        q_meas, qd_meas = data.qpos.copy(), data.qvel.copy()
        if gap is not None:
            q_meas += rng.normal(0, gap.encoder_noise_std, 7)
            qd_meas += rng.normal(0, gap.velocity_noise_std, 7)
        tau = np.clip(controller(q_meas, qd_meas, q_des, qd_des, qdd_des),
                      -plant_params.tau_max, plant_params.tau_max)
        data.ctrl[:] = tau
        if k % log_every == 0:
            row = {"t": t, "speed": speed}
            row.update({f"q{i}": data.qpos[i] for i in range(7)})
            row.update({f"qdes{i}": q_des[i] for i in range(7)})
            row.update({f"tau{i}": tau[i] for i in range(7)})
            row.update({f"ee_{c}": data.site_xpos[site_id][j] for j, c in enumerate("xyz")})
            rows.append(row)
        mujoco.mj_step(model, data)
    return pd.DataFrame(rows)


def compare_runs(sim: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Compute sim-to-real gap metrics between two logs of the same trajectory.

    Returns joint RMSE, flange position error (mean / max), torque RMS
    difference and each plant's own tracking error.
    """
    q_cols = [f"q{i}" for i in range(7)]
    qd_cols = [f"qdes{i}" for i in range(7)]
    tau_cols = [f"tau{i}" for i in range(7)]
    ee_cols = ["ee_x", "ee_y", "ee_z"]
    ee_err = np.linalg.norm(sim[ee_cols].values - real[ee_cols].values, axis=1)
    return {
        "speed": float(sim["speed"].iloc[0]),
        "joint_rmse_deg": float(np.rad2deg(np.sqrt(np.mean((sim[q_cols].values - real[q_cols].values) ** 2)))),
        "ee_err_mean_mm": float(1000 * ee_err.mean()),
        "ee_err_max_mm": float(1000 * ee_err.max()),
        "torque_rms_diff_nm": float(np.sqrt(np.mean((sim[tau_cols].values - real[tau_cols].values) ** 2))),
        "sim_tracking_rmse_deg": float(np.rad2deg(np.sqrt(np.mean((sim[q_cols].values - sim[qd_cols].values) ** 2)))),
        "real_tracking_rmse_deg": float(np.rad2deg(np.sqrt(np.mean((real[q_cols].values - real[qd_cols].values) ** 2)))),
    }
