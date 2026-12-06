"""
Safe-manipulation benchmark: expert demos -> action-chunked BC -> evaluation
under domain randomization, with and without the safety filter.

    python -m experiments.run_manip                       # kinematic backend (fast, NumPy only)
    python -m experiments.run_manip --backend mujoco      # full dynamics (pip install mujoco)

Conditions (all evaluated on the SAME 50 randomized episodes):
  A  expert (reference)
  B  BC k=5                      no safety filter
  C  BC k=5                      + safety filter        <- main system
  D  BC k=1                      + safety filter        (ablation: action chunking)
  E  BC k=5, no DART noise       + safety filter        (ablation: covariate shift)
  F  BC k=5, trained without DR  + safety filter        (ablation: domain randomization)
  G  BC k=5 in a STRESS world     no safety filter       (worse sensors, slower actuators)
  H  BC k=5 in a STRESS world     + safety filter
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

from s2r.manip.env import ReachEnv, DomainRandomization, TABLE_Z
from s2r.manip.expert import ReachExpert
from s2r.manip.safety import SafetyFilter
from s2r.manip.policy import ChunkPolicy, featurize, build_chunk_dataset

OUT = Path(__file__).resolve().parent.parent / "results" / "manip"


def collect_demos(env: ReachEnv, expert: ReachExpert, n_episodes: int, dart_std: float,
                  seed0: int = 0) -> list:
    """Roll out the expert and record (features, clean expert action) at every visited state.

    With DART, the EXECUTED action is the expert's plus Gaussian noise, so the
    demos visit the slightly-off states a learned policy will drift into, while
    the LABEL stays the clean expert action that recovers from them.
    """
    rng = np.random.default_rng(seed0 + 999)
    episodes = []
    for i in range(n_episodes):
        obs, done, ep = env.reset(seed0 + i), False, []
        while not done:
            a = expert(obs)
            ep.append((featurize(obs, expert.p), a))
            a_exec = a + (rng.normal(0, dart_std, 7) if dart_std > 0 else 0)
            obs, done, _ = env.step(obs["q"], a_exec)
        episodes.append(ep)
    return episodes


def train_policy(env, expert, k, n_demos, dart_std, epochs, seed=0, backend="auto"):
    """Collect demos in `env`, build k-step chunks and train a ChunkPolicy."""
    eps = collect_demos(env, expert, n_demos, dart_std, seed0=seed * 100000)
    X, Y = build_chunk_dataset(eps, k)
    pol = ChunkPolicy(env.nominal, k=k, seed=seed, backend=backend)
    hist = pol.fit(X, Y, epochs=epochs)
    return pol, {"samples": len(X), "final_loss": hist[-1]}


def evaluate(env: ReachEnv, actor, filt: SafetyFilter | None, seeds, log_traj: bool = False):
    """Run one controller on fixed episode seeds and return per-episode metrics (and trajectories)."""
    rows, trajs = [], {}
    for s in seeds:
        obs, done = env.reset(s), False
        if hasattr(actor, "reset"):
            actor.reset()
        if filt is not None:
            filt.reset()
        zs = []
        while not done:
            a = actor(obs)
            if filt is not None:
                a = filt(obs["q"], a)
            obs, done, info = env.step(obs["q"], a)
            zs.append(info["tcp_z"])
        row = {"seed": s, "success": info["success"], "final_dist_mm": 1000 * info["dist"],
               "collision": env.collided, "min_tcp_z_mm": 1000 * env.min_z,
               "peak_joint_speed": env.peak_qd, "steps": env.t}
        if filt is not None:
            row.update(filt.stats)
        rows.append(row)
        if log_traj:
            trajs[s] = zs
    return pd.DataFrame(rows), trajs


def summarize(df: pd.DataFrame, name: str) -> dict:
    """Aggregate per-episode metrics into one summary row."""
    out = {"condition": name, "success_rate": df["success"].mean(),
           "collision_rate": df["collision"].mean(),
           "final_dist_mm_median": df["final_dist_mm"].median(),
           "min_tcp_z_mm": df["min_tcp_z_mm"].min(),
           "peak_joint_speed_rad_s": df["peak_joint_speed"].max(),
           "mean_steps": df["steps"].mean()}
    if "floor_corrections" in df:
        out["floor_interventions_per_ep"] = (df["floor_corrections"]).mean()
    return out


SHORT = {"A": "expert", "B": "BC", "C": "BC+filter", "D": "k=1\n+filter", "E": "no DART\n+filter",
         "F": "no DR\n+filter", "G": "stress", "H": "stress\n+filter"}


def plot_results(summary: pd.DataFrame, trajs_nf: dict, trajs_f: dict):
    """Bar chart of success/collision per condition, plus TCP height traces of the episodes that
    collided without the filter, shown next to the same episodes with the filter."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(summary))
    ax[0].bar(x - 0.2, 100 * summary["success_rate"], 0.4, label="success %")
    ax[0].bar(x + 0.2, 100 * summary["collision_rate"], 0.4, label="table collision %", color="C3")
    ax[0].set_xticks(x, [SHORT[c[0]] for c in summary["condition"]], fontsize=8)
    ax[0].set(ylabel="% of 50 episodes", title="Success vs table collisions")
    ax[0].legend()
    hit = [s for s, zs in trajs_nf.items() if min(zs) < TABLE_Z]
    for s in hit:
        ax[1].plot(1000 * np.array(trajs_nf[s]), color="C3", alpha=0.8)
        ax[1].plot(1000 * np.array(trajs_f[s]), color="C0", alpha=0.8)
    ax[1].axhline(1000 * TABLE_Z, color="k", lw=2, label="table")
    ax[1].plot([], [], color="C3", label="no filter")
    ax[1].plot([], [], color="C0", label="with safety filter")
    ax[1].set(xlabel="control step (20 Hz)", ylabel="true TCP height [mm]", ylim=(-60, 160),
              title=f"Stress world: the {len(hit)} episodes that hit the table, re-run with the filter")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "manip_benchmark.png", dpi=150)
    plt.close(fig)


def main():
    """Train all policies, evaluate every condition and write CSV, JSON, plot and report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="kinematic", choices=["kinematic", "mujoco"])
    ap.add_argument("--demos", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--nn", default="auto", choices=["auto", "torch", "numpy"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    env = ReachEnv(args.backend)
    env_nodr = ReachEnv(args.backend, dr=DomainRandomization(enabled=False))
    # Stress world, never seen in training: ~4x encoder noise, ~3x cube noise, slower actuators
    env_stress = ReachEnv(args.backend, dr=DomainRandomization(
        obs_noise_max=0.015, cube_noise_std=0.01, lag_range=(0.3, 1.0)))
    expert = ReachExpert(env.nominal)
    eval_seeds = list(range(10_000, 10_000 + args.episodes))

    print("Training policies ...")
    train_info = {}
    pols = {}
    for name, (e, k, dart) in {"k5": (env, 5, 0.02), "k1": (env, 1, 0.02),
                               "k5_nodart": (env, 5, 0.0), "k5_nodr": (env_nodr, 5, 0.02)}.items():
        pols[name], train_info[name] = train_policy(e, expert, k, args.demos, dart, args.epochs,
                                                    seed=0, backend=args.nn)
        print(f"  {name}: {train_info[name]}")

    print("Evaluating ...")
    sf = SafetyFilter(env.nominal)
    conds = [
        ("A expert", expert, None, env),
        ("B BC k=5, no filter", pols["k5"], None, env),
        ("C BC k=5 + filter", pols["k5"], sf, env),
        ("D BC k=1 + filter", pols["k1"], sf, env),
        ("E BC k=5 no-DART + filter", pols["k5_nodart"], sf, env),
        ("F BC k=5 no-DR + filter", pols["k5_nodr"], sf, env),
        ("G BC k=5 stress, no filter", pols["k5"], None, env_stress),
        ("H BC k=5 stress + filter", pols["k5"], sf, env_stress),
    ]
    rows, per_ep, trajs = [], [], {}
    for name, actor, filt, e in conds:
        df, tr = evaluate(e, actor, filt, eval_seeds, log_traj=name[0] in "GH")
        trajs[name[0]] = tr
        df["condition"] = name
        per_ep.append(df)
        rows.append(summarize(df, name))
        print(f"  {name}: success {rows[-1]['success_rate']:.2f}, collisions {rows[-1]['collision_rate']:.2f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.concat(per_ep).to_csv(OUT / "per_episode.csv", index=False)
    plot_results(summary, trajs["G"], trajs["H"])
    (OUT / "train_info.json").write_text(json.dumps(train_info, indent=2))
    report = ["# Safe manipulation benchmark\n",
              f"Backend: `{args.backend}`, {args.demos} demos per policy, {args.episodes} eval episodes, "
              f"runtime {time.time() - t0:.0f} s\n",
              summary.round(3).to_markdown(index=False), "", "![benchmark](manip_benchmark.png)"]
    (OUT / "report.md").write_text("\n".join(report))
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\nWrote results to {OUT}")


if __name__ == "__main__":
    main()
