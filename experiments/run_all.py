"""
Run every experiment and write plots, CSVs and a markdown report to results/.

    python -m experiments.run_all              # all experiments (needs mujoco)
    python -m experiments.run_all --no-mujoco  # only the NumPy-only experiments

E1  FK + Jacobian validation: my NumPy kinematics vs MuJoCo
E2  Sim-to-real gap vs speed: same controller on nominal sim and hidden 'real' twin
E3  Kinematic calibration: recover the real arm's geometry from noisy measurements
E4  IK benchmark: success rate, iterations and accuracy over random targets
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from s2r.robot_params import ArmParams, RealityGap, make_real_arm, Q_HOME
from s2r.kinematics import forward_kinematics, jacobian, inverse_kinematics_restarts
from s2r.calibration import sample_configs, measure_positions, position_errors, calibrate

OUT = Path(__file__).resolve().parent.parent / "results"


def e1_validate_kinematics(n: int = 500, seed: int = 0) -> dict:
    """E1: compare my FK and Jacobian against MuJoCo's on random configurations."""
    import mujoco
    from s2r.simulation import load_model

    p = ArmParams()
    model, data = load_model(p)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "flange")
    jacp, jacr = np.zeros((3, 7)), np.zeros((3, 7))
    pos_err, rot_err, jac_err = [], [], []
    for q in sample_configs(p, n, seed):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        T = forward_kinematics(q, p)
        pos_err.append(np.linalg.norm(T[:3, 3] - data.site_xpos[site]))
        rot_err.append(np.linalg.norm(T[:3, :3] - data.site_xmat[site].reshape(3, 3)))
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        jac_err.append(np.abs(jacobian(q, p) - np.vstack([jacp, jacr])).max())
    res = {"n": n, "fk_pos_err_max_m": float(max(pos_err)),
           "fk_rot_err_max": float(max(rot_err)), "jacobian_err_max": float(max(jac_err))}
    res["passed"] = bool(res["fk_pos_err_max_m"] < 1e-9 and res["jacobian_err_max"] < 1e-9)
    return res


def e2_speed_sweep(speeds=(0.25, 0.5, 1.0, 2.0, 3.0), duration: float = 8.0,
                   seed: int = 0) -> pd.DataFrame:
    """E2: measure how the sim-to-real gap grows as the trajectory gets faster."""
    from s2r.simulation import load_model, Controller, run_episode, compare_runs

    nominal, gap = ArmParams(), RealityGap()
    real = make_real_arm(nominal, gap, seed)
    nominal_model, _ = load_model(nominal)
    rows, example = [], None
    for s in speeds:
        ctrl = Controller(nominal_model)
        sim_log = run_episode(nominal, ctrl, s, duration)
        real_log = run_episode(real, Controller(nominal_model), s, duration, gap=gap, seed=seed)
        rows.append(compare_runs(sim_log, real_log))
        if s == 1.0:
            example = (sim_log, real_log)
        print(f"  speed {s:>4}: {rows[-1]}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e2_speed_sweep.csv", index=False)
    _plot_speed_sweep(df)
    if example is not None:
        _plot_example(*example)
    return df


def e3_calibration(n_train: int = 60, n_test: int = 200, noise_std: float = 0.0002,
                   seed: int = 0) -> dict:
    """E3: fit DH parameters to noisy tracker data and check error on held-out poses."""
    nominal, gap = ArmParams(), RealityGap()
    real = make_real_arm(nominal, gap, seed)
    q_tr = sample_configs(nominal, n_train, seed + 1)
    q_te = sample_configs(nominal, n_test, seed + 2)
    m_tr = measure_positions(q_tr, real, noise_std, seed + 3)
    m_te = measure_positions(q_te, real, noise_std, seed + 4)

    t0 = time.time()
    fitted, info = calibrate(q_tr, m_tr, nominal)
    before = position_errors(q_te, m_te, nominal) * 1000
    after = position_errors(q_te, m_te, fitted) * 1000

    # Learning curve: how many measured poses are actually needed?
    curve = []
    for n in (10, 20, 30, 45, 60):
        f, _ = calibrate(q_tr[:n], m_tr[:n], nominal)
        curve.append({"n_poses": n, "test_err_mean_mm": float(position_errors(q_te, m_te, f).mean() * 1000)})
    pd.DataFrame(curve).to_csv(OUT / "e3_learning_curve.csv", index=False)
    _plot_calibration(before, after, curve, noise_std * 1000)

    return {"n_train": n_train, "n_test": n_test, "tracker_noise_mm": noise_std * 1000,
            "test_err_before_mean_mm": float(before.mean()), "test_err_before_max_mm": float(before.max()),
            "test_err_after_mean_mm": float(after.mean()), "test_err_after_max_mm": float(after.max()),
            "improvement_pct": float(100 * (1 - after.mean() / before.mean())),
            "fit_time_s": round(time.time() - t0, 2), **info}


def e4_ik_benchmark(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """E4: benchmark IK on reachable random targets — single start vs random restarts (ablation)."""
    p = ArmParams()
    targets = sample_configs(p, n, seed + 10, margin=0.3)
    rows = []
    for label, restarts in (("single start (home)", 0), ("with 10 restarts", 10)):
        ok, iters, attempts = [], [], []
        t0 = time.time()
        for k, q_t in enumerate(targets):
            T = forward_kinematics(q_t, p)
            _, conv, _, it, att = inverse_kinematics_restarts(T, p, Q_HOME, restarts, seed=k)
            ok.append(conv)
            iters.append(it)
            attempts.append(att)
        ok = np.array(ok)
        rows.append({"method": label, "success_rate": float(ok.mean()),
                     "median_iters_last_attempt": float(np.median(np.array(iters)[ok])),
                     "mean_attempts": float(np.mean(attempts)),
                     "ms_per_target": round(1000 * (time.time() - t0) / n, 1)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e4_ik_benchmark.csv", index=False)
    return df


def _plot_speed_sweep(df: pd.DataFrame):
    """Plot the flange-position gap and torque gap against trajectory speed."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(df["speed"], df["ee_err_mean_mm"], "o-", label="mean")
    ax[0].plot(df["speed"], df["ee_err_max_mm"], "s--", label="max")
    ax[0].set(xlabel="trajectory speed (x)", ylabel="sim vs real flange error [mm]",
              title="Sim-to-real position gap")
    ax[0].legend()
    ax[1].plot(df["speed"], df["torque_rms_diff_nm"], "o-", color="C3")
    ax[1].set(xlabel="trajectory speed (x)", ylabel="torque RMS difference [Nm]",
              title="Sim-to-real torque gap")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "e2_speed_sweep.png", dpi=150)
    plt.close(fig)


def _plot_example(sim: pd.DataFrame, real: pd.DataFrame):
    """Plot one joint angle and the flange error over time for the speed-1 run."""
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(sim["t"], np.rad2deg(sim["qdes1"]), "k:", label="desired")
    ax[0].plot(sim["t"], np.rad2deg(sim["q1"]), label="sim")
    ax[0].plot(real["t"], np.rad2deg(real["q1"]), label="real twin")
    ax[0].set(ylabel="joint 2 [deg]", title="Same controller, same trajectory (speed 1x)")
    ax[0].legend()
    err = 1000 * np.linalg.norm(sim[["ee_x", "ee_y", "ee_z"]].values - real[["ee_x", "ee_y", "ee_z"]].values, axis=1)
    ax[1].plot(sim["t"], err, color="C3")
    ax[1].set(xlabel="time [s]", ylabel="flange gap [mm]")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "e2_example_timeseries.png", dpi=150)
    plt.close(fig)


def _plot_calibration(before, after, curve, noise_mm):
    """Plot error histograms before/after calibration and the learning curve."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    bins = np.linspace(0, max(before.max(), after.max()), 40)
    ax[0].hist(before, bins, alpha=0.6, label=f"nominal model (mean {before.mean():.2f} mm)")
    ax[0].hist(after, bins, alpha=0.6, label=f"calibrated (mean {after.mean():.2f} mm)")
    ax[0].set(xlabel="held-out position error [mm]", ylabel="count", title="Kinematic calibration")
    ax[0].legend()
    c = pd.DataFrame(curve)
    ax[1].plot(c["n_poses"], c["test_err_mean_mm"], "o-")
    ax[1].axhline(noise_mm * np.sqrt(3), ls="--", c="gray", label="tracker noise floor (RMS)")
    ax[1].set(xlabel="number of measured poses", ylabel="held-out mean error [mm]",
              title="How many poses are needed?")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "e3_calibration.png", dpi=150)
    plt.close(fig)


def write_report(results: dict):
    """Write all results to results/summary.json and a readable results/report.md."""
    (OUT / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    lines = ["# Sim-to-Real Arm Validator — Results\n"]
    for name, res in results.items():
        lines.append(f"## {name}\n")
        if isinstance(res, pd.DataFrame):
            lines.append(res.round(3).to_markdown(index=False) + "\n")
        else:
            lines += [f"- **{k}**: {v}" for k, v in res.items()]
            lines.append("")
    for img in sorted(OUT.glob("*.png")):
        lines.append(f"![{img.stem}]({img.name})")
    (OUT / "report.md").write_text("\n".join(lines))


def main():
    """Parse arguments, run the selected experiments and write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mujoco", action="store_true", help="skip E1/E2 (MuJoCo experiments)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    results = {}
    if not args.no_mujoco:
        print("E1: validating kinematics against MuJoCo ...")
        results["E1 Kinematics validation"] = e1_validate_kinematics()
        print("E2: speed sweep (sim vs real twin) ...")
        results["E2 Sim-to-real gap vs speed"] = e2_speed_sweep()
    print("E3: kinematic calibration ...")
    results["E3 Kinematic calibration"] = e3_calibration()
    print("E4: IK benchmark ...")
    results["E4 IK benchmark"] = e4_ik_benchmark()
    write_report(results)
    for k, v in results.items():
        print(f"\n{k}:\n{v}")
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
