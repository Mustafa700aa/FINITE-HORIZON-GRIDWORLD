"""Generate all required figures (fig1-fig8) and animated trajectory GIF (M8)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.visualizer import (
    generate_demo_gif,
    plot_failure_trajectories,
    plot_gridworld_map_and_mdp,
    plot_learned_policies_and_values,
)
from src.experiments.rng_utils import load_config


def _plot_dp_planning_progress(dp_diag_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(dp_diag_csv)
    h = df["horizon"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))

    # Panel 1: V_t((0,0,0)) vs Horizon
    ax = axes[0, 0]
    ax.plot(h, df["v_start"], color="#1D4ED8", linewidth=2.2, label="Optimal Value V_t(start)")
    ax.plot(h, df["discounted_return"], "--", color="#10B981", linewidth=1.8, label="Rollout Discounted Return")
    ax.set_title("Initial-State Value V_t(0,0,0) vs. Horizon", fontweight="bold")
    ax.set_xlabel("Planning Horizon t")
    ax.set_ylabel("Discounted Value / Return")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel 2: Extracted Policy Performance vs Horizon
    ax = axes[0, 1]
    ax.plot(h, df["undiscounted_return"], color="#2563EB", linewidth=2.0, label="Undiscounted Return")
    ax.set_title("Extracted DP Policy Performance vs. Horizon", fontweight="bold")
    ax.set_xlabel("Allowed Episode Horizon h")
    ax.set_ylabel("Undiscounted Return", color="#2563EB")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.step(h, 100.0 * df["success"].astype(float), where="mid", color="#DC2626", linewidth=1.8, label="Success (%)")
    ax2.set_ylabel("Goal Success (%)", color="#DC2626")
    ax2.set_ylim(-5, 110)

    # Panel 3: Horizon Value Increment delta_t = max_x |V_t - V_{t-1}|
    ax = axes[1, 0]
    ax.plot(h, df["horizon_increment"], color="#D97706", linewidth=2.0)
    ax.set_title("Horizon Value Increment: max_x |V_t(x) - V_{t-1}(x)|", fontweight="bold")
    ax.set_xlabel("Backward Induction Sweep t")
    ax.set_ylabel("Max Value Increment across X")
    ax.grid(alpha=0.3)

    # Panel 4: Bellman Backup Residual (self-consistency check)
    ax = axes[1, 1]
    res = np.maximum(df["bellman_residual"].to_numpy(dtype=np.float64), 1e-17)
    ax.semilogy(h, res, color="#7C3AED", linewidth=2.0)
    ax.axhline(1e-12, color="#DC2626", linestyle="--", linewidth=1.2, label="Target threshold (1e-12)")
    ax.set_title("Bellman Backup Self-Consistency Residual", fontweight="bold")
    ax.set_xlabel("Sweep t")
    ax.set_ylabel("Max |V_t(x) - T(V_{t-1})(x)| (log)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle("Dynamic Programming Backward Induction Diagnostics (Original MDP)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_learning_curves(train_csv: Path, monitor_csv: Path, out_path: Path) -> None:
    tdf = pd.read_csv(train_csv)
    mdf = pd.read_csv(monitor_csv)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    methods = [("q_learning", "Tabular Q-Learning", "#2563EB"), ("reinforce", "REINFORCE + Baseline", "#059669")]

    for col_idx, (meth, label, color) in enumerate(methods):
        sub_t = tdf[tdf["method"] == meth].copy()
        sub_m = mdf[mdf["method"] == meth].copy()

        # Compute rolling 100-episode window (or min(100, N//3) in quick mode) per seed
        max_ep = int(sub_t["episode"].max())
        win = min(100, max(2, max_ep // 3))
        sub_t = sub_t.sort_values(["seed", "episode"])
        sub_t["roll_ret"] = sub_t.groupby("seed")["undiscounted_return"].transform(
            lambda s: s.rolling(window=win, min_periods=1).mean()
        )
        sub_t["roll_succ"] = sub_t.groupby("seed")["success"].transform(
            lambda s: 100.0 * s.rolling(window=win, min_periods=1).mean()
        )

        grp_t = sub_t.groupby("episode").agg(
            ret_mean=("roll_ret", "mean"),
            ret_sd=("roll_ret", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
            succ_mean=("roll_succ", "mean"),
            succ_sd=("roll_succ", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
        ).reset_index()

        grp_m = sub_m.groupby("episode").agg(
            g_ret_mean=("greedy_return", "mean"),
            g_succ_mean=("greedy_success", lambda x: 100.0 * float(np.mean(x))),
        ).reset_index()

        # Top row: Return
        ax_r = axes[0, col_idx]
        ax_r.plot(grp_t["episode"], grp_t["ret_mean"], color=color, linewidth=1.8, label=f"Exploratory rolling-{win} mean")
        ax_r.fill_between(
            grp_t["episode"],
            grp_t["ret_mean"] - grp_t["ret_sd"],
            grp_t["ret_mean"] + grp_t["ret_sd"],
            color=color,
            alpha=0.22,
            label="±1 SD across seeds",
        )
        ax_r.plot(
            grp_m["episode"],
            grp_m["g_ret_mean"],
            "--",
            color="#111827",
            linewidth=1.5,
            label="Greedy monitor (diagnostic)",
        )
        ax_r.set_title(f"{label}: Episode Return vs. Training Episodes", fontweight="bold")
        ax_r.set_xlabel("Training Episode")
        ax_r.set_ylabel("Undiscounted Return")
        ax_r.grid(alpha=0.3)
        ax_r.legend(fontsize=8)

        # Bottom row: Success Rate
        ax_s = axes[1, col_idx]
        ax_s.plot(grp_t["episode"], grp_t["succ_mean"], color=color, linewidth=1.8, label=f"Exploratory rolling-{win} mean")
        ax_s.fill_between(
            grp_t["episode"],
            np.clip(grp_t["succ_mean"] - grp_t["succ_sd"], 0, 100),
            np.clip(grp_t["succ_mean"] + grp_t["succ_sd"], 0, 100),
            color=color,
            alpha=0.22,
            label="±1 SD across seeds",
        )
        ax_s.plot(
            grp_m["episode"],
            grp_m["g_succ_mean"],
            "--",
            color="#111827",
            linewidth=1.5,
            label="Greedy monitor (diagnostic)",
        )
        ax_s.set_title(f"{label}: Goal Success Rate vs. Training Episodes", fontweight="bold")
        ax_s.set_xlabel("Training Episode")
        ax_s.set_ylabel("Success Rate (%)")
        ax_s.set_ylim(-5, 108)
        ax_s.grid(alpha=0.3)
        ax_s.legend(fontsize=8)

    fig.suptitle("Episodic Learning Curves on Original Environment (DP excluded: non-episodic)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_baseline_comparison(bootstrap_json: Path, out_path: Path) -> None:
    with open(bootstrap_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    methods = ["dp", "q_learning", "reinforce"]
    labels = ["DP\n(Exact Plan)", "Q-Learning\n(Tabular)", "REINFORCE\n(18-D Net)"]
    colors = ["#1D4ED8", "#059669", "#D97706"]

    ret_stats = [data["across_seed_summary"][m]["original"]["return"] for m in methods]
    succ_stats = [data["across_seed_summary"][m]["original"]["success_pct"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    x = np.arange(len(methods))

    ret_means = [s["mean"] for s in ret_stats]
    ret_err = [
        [max(0.0, s["mean"] - s["ci_low"]) for s in ret_stats],
        [max(0.0, s["ci_high"] - s["mean"]) for s in ret_stats],
    ]
    bars1 = ax1.bar(x, ret_means, yerr=ret_err, capsize=6, color=colors, alpha=0.88, edgecolor="#111827")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Mean Undiscounted Return")
    ax1.set_title("Original Baseline: Mean Return (95% Across-Seed t-CI)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    for b, m_val in zip(bars1, ret_means):
        ax1.text(b.get_x() + b.get_width() / 2, m_val + 0.3, f"{m_val:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    succ_means = [s["mean"] for s in succ_stats]
    succ_err = [
        [max(0.0, s["mean"] - s["ci_low"]) for s in succ_stats],
        [max(0.0, s["ci_high"] - s["mean"]) for s in succ_stats],
    ]
    bars2 = ax2.bar(x, succ_means, yerr=succ_err, capsize=6, color=colors, alpha=0.88, edgecolor="#111827")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Goal Success Rate (%)")
    ax2.set_ylim(0, 115)
    ax2.set_title("Original Baseline: Success Rate (95% Across-Seed t-CI)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    for b, s_val in zip(bars2, succ_means):
        ax2.text(b.get_x() + b.get_width() / 2, s_val + 2.0, f"{s_val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    fig.suptitle("Baseline Evaluation Comparison on Original Environment (Held-out Frozen Policies)", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_bonus_robustness_comparison(bootstrap_json: Path, out_path: Path) -> None:
    with open(bootstrap_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    methods = ["dp", "q_learning", "reinforce"]
    m_labels = {"dp": "DP", "q_learning": "Q-Learning", "reinforce": "REINFORCE"}
    m_colors = {"dp": "#1D4ED8", "q_learning": "#059669", "reinforce": "#D97706"}
    conditions = ["original", "var_start", "var_dynamics", "var_reward"]
    cond_labels = ["Original", "var_start", "var_dynamics", "var_reward"]
    var_conditions = ["var_start", "var_dynamics", "var_reward"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.2))
    width = 0.25
    x = np.arange(len(conditions))

    # Panel 1: Mean Return across 4 conditions (with both t-CI and Hierarchical Bootstrap CI)
    ax = axes[0, 0]
    for idx, m in enumerate(methods):
        offset = (idx - 1) * width
        means = [data["across_seed_summary"][m][c]["return"]["mean"] for c in conditions]
        t_lo = [max(0.0, data["across_seed_summary"][m][c]["return"]["mean"] - data["across_seed_summary"][m][c]["return"]["ci_low"]) for c in conditions]
        t_hi = [max(0.0, data["across_seed_summary"][m][c]["return"]["ci_high"] - data["across_seed_summary"][m][c]["return"]["mean"]) for c in conditions]
        h_lo = [
            max(0.0, means[i] - data["return_bootstrap"]["single"][m][c]["hierarchical_bootstrap"]["ci_low"])
            for i, c in enumerate(conditions)
        ]
        h_hi = [
            max(0.0, data["return_bootstrap"]["single"][m][c]["hierarchical_bootstrap"]["ci_high"] - means[i])
            for i, c in enumerate(conditions)
        ]
        ax.bar(x + offset, means, width, color=m_colors[m], alpha=0.85, label=m_labels[m], edgecolor="#111827")
        ax.errorbar(x + offset - 0.03, means, yerr=[t_lo, t_hi], fmt="none", ecolor="#111827", capsize=3, elinewidth=1.4, label="Across-seed 95% t-CI" if idx == 0 else None)
        ax.errorbar(x + offset + 0.03, means, yerr=[h_lo, h_hi], fmt="none", ecolor="#DC2626", capsize=3, elinewidth=1.4, label="Hierarchical 95% Boot CI" if idx == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylabel("Mean Undiscounted Return")
    ax.set_title("Four-Condition Mean Return (Seed t-CI vs. Hierarchical Bootstrap)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, ncol=2)

    # Panel 2: Success Rate across 4 conditions
    ax = axes[0, 1]
    for idx, m in enumerate(methods):
        offset = (idx - 1) * width
        means = [data["across_seed_summary"][m][c]["success_pct"]["mean"] for c in conditions]
        t_lo = [max(0.0, data["across_seed_summary"][m][c]["success_pct"]["mean"] - data["across_seed_summary"][m][c]["success_pct"]["ci_low"]) for c in conditions]
        t_hi = [max(0.0, data["across_seed_summary"][m][c]["success_pct"]["ci_high"] - data["across_seed_summary"][m][c]["success_pct"]["mean"]) for c in conditions]
        h_lo = [
            max(0.0, means[i] - data["success_bootstrap"]["single"][m][c]["hierarchical_bootstrap"]["ci_low"])
            for i, c in enumerate(conditions)
        ]
        h_hi = [
            max(0.0, data["success_bootstrap"]["single"][m][c]["hierarchical_bootstrap"]["ci_high"] - means[i])
            for i, c in enumerate(conditions)
        ]
        ax.bar(x + offset, means, width, color=m_colors[m], alpha=0.85, label=m_labels[m], edgecolor="#111827")
        ax.errorbar(x + offset - 0.03, means, yerr=[t_lo, t_hi], fmt="none", ecolor="#111827", capsize=3, elinewidth=1.4)
        ax.errorbar(x + offset + 0.03, means, yerr=[h_lo, h_hi], fmt="none", ecolor="#DC2626", capsize=3, elinewidth=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylabel("Goal Success Rate (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Four-Condition Goal Success Rate (%)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Baseline Delta Return (Variant - Original)
    xv = np.arange(len(var_conditions))
    ax = axes[1, 0]
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.2)
    for idx, m in enumerate(methods):
        offset = (idx - 1) * width
        d_means = [data["across_seed_deltas"][m][c]["delta_return"]["mean"] for c in var_conditions]
        h_lo = [
            max(0.0, d_means[i] - data["return_bootstrap"]["variant_deltas"][m][c]["hierarchical_bootstrap"]["ci_low"])
            for i, c in enumerate(var_conditions)
        ]
        h_hi = [
            max(0.0, data["return_bootstrap"]["variant_deltas"][m][c]["hierarchical_bootstrap"]["ci_high"] - d_means[i])
            for i, c in enumerate(var_conditions)
        ]
        ax.bar(xv + offset, d_means, width, color=m_colors[m], alpha=0.85, label=m_labels[m], edgecolor="#111827")
        ax.errorbar(xv + offset, d_means, yerr=[h_lo, h_hi], fmt="none", ecolor="#111827", capsize=3, elinewidth=1.3)
    ax.set_xticks(xv)
    ax.set_xticklabels(var_conditions)
    ax.set_ylabel("Delta Return (Variant - Original)")
    ax.set_title("Paired Return Delta vs. Original (Hierarchical 95% Boot CI)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: Baseline Delta Success (percentage points)
    ax = axes[1, 1]
    ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=1.2)
    for idx, m in enumerate(methods):
        offset = (idx - 1) * width
        d_means = [data["across_seed_deltas"][m][c]["delta_success_pct"]["mean"] for c in var_conditions]
        h_lo = [
            max(0.0, d_means[i] - data["success_bootstrap"]["variant_deltas"][m][c]["hierarchical_bootstrap"]["ci_low"])
            for i, c in enumerate(var_conditions)
        ]
        h_hi = [
            max(0.0, data["success_bootstrap"]["variant_deltas"][m][c]["hierarchical_bootstrap"]["ci_high"] - d_means[i])
            for i, c in enumerate(var_conditions)
        ]
        ax.bar(xv + offset, d_means, width, color=m_colors[m], alpha=0.85, label=m_labels[m], edgecolor="#111827")
        ax.errorbar(xv + offset, d_means, yerr=[h_lo, h_hi], fmt="none", ecolor="#111827", capsize=3, elinewidth=1.3)
    ax.set_xticks(xv)
    ax.set_xticklabels(var_conditions)
    ax.set_ylabel("Delta Success (percentage points)")
    ax.set_title("Paired Success Delta vs. Original (Hierarchical 95% Boot CI)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Held-Out Bonus Robustness Comparison (Strictly Frozen Policies, 4 Conditions)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_ablations(ablation_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(ablation_csv)
    ab_ids = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
    titles = {
        "A1": "A1: Q-Learning alpha",
        "A2": "A2: Q-Learning eps_decay",
        "A3": "A3: Q-Learning Budget vs Coverage",
        "A4": "A4: Q-Learning State Mode",
        "A5": "A5: REINFORCE Baseline",
        "A6": "A6: REINFORCE Entropy Coef",
        "A7": "A7: REINFORCE Time Feature",
        "A8": "A8: DP Reward Sensitivity (V_50)",
    }

    fig, axes = plt.subplots(2, 4, figsize=(17.0, 9.2))
    for idx, aid in enumerate(ab_ids):
        ax = axes[idx // 4, idx % 4]
        sub = df[df["ablation_id"] == aid]
        if sub.empty:
            ax.set_title(titles[aid])
            ax.axis("off")
            continue

        x = np.arange(len(sub))
        if aid == "A8":
            vals = sub["v_start"].to_numpy(dtype=np.float64)
            colors = ["#059669" if (r["c1_rate"] > 0 and r["c2_rate"] > 0) else ("#2563EB" if r["c2_rate"] > 0 else "#6B7280") for _, r in sub.iterrows()]
            ax.bar(x, vals, color=colors, edgecolor="#111827", alpha=0.88)
            ax.set_ylabel("V_50(start)")
            ax.set_ylim(0, float(np.max(vals)) * 1.15)
            ax.set_xticks(x)
            ax.set_xticklabels([s.replace(",step=", "\ns=") for s in sub["setting"]], rotation=35, ha="right", fontsize=7.2)
            for xi, (_, r) in enumerate(sub.iterrows()):
                tag = "C1+C2" if (r["c1_rate"] > 0 and r["c2_rate"] > 0) else ("C2" if r["c2_rate"] > 0 else "0")
                ax.text(xi, vals[xi] + 0.18, tag, ha="center", va="bottom", fontsize=7, fontweight="bold")
        else:
            vals = sub["mean_return"].to_numpy(dtype=np.float64)
            errs = sub["sd_return"].to_numpy(dtype=np.float64)
            ax.bar(x, vals, yerr=errs, capsize=4, color="#3B82F6", edgecolor="#111827", alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(sub["setting"].astype(str), rotation=15, ha="right", fontsize=8)
            ax.set_ylabel("Mean Greedy Return")
            ax.set_ylim(0, float(np.max(vals + errs)) * 1.18)
            for xi, (_, r) in enumerate(sub.iterrows()):
                lbl = f"{r['success_rate_pct']:.0f}%"
                if aid == "A3":
                    lbl += f"\n({r['mean_reachable_coverage_pct']:.0f}% cov)"
                ax.text(xi, vals[xi] + errs[xi] + 0.25, lbl, ha="center", va="bottom", fontsize=7.2)
        ax.set_title(titles[aid], fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Ablations A1-A8 on Original Environment (Tuning Seeds for TD/PG; Exact Planning for DP)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(config_path: str | Path, quick: bool = False) -> list[Path]:
    """Produce fig1 through fig8 and demo_trajectories.gif."""
    cfg = load_config(config_path)
    if quick:
        qm = cfg["quick_mode"]
        results_dir = Path(qm["output_dir"])
        ckpt_dir = Path(qm["checkpoints_dir"])
        fig_dir = Path(qm["figures_dir"])
        rep_seed = int(qm["seeds"][0])
    else:
        results_dir = Path("results")
        ckpt_dir = Path("checkpoints")
        fig_dir = Path("figures")
        rep_seed = int(cfg["seeds"]["final"][0])

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # fig1
    generated.append(plot_gridworld_map_and_mdp(cfg, fig_dir / "fig1_gridworld_map_and_mdp.png"))

    # fig2
    p2 = fig_dir / "fig2_dp_planning_progress.png"
    _plot_dp_planning_progress(results_dir / "dp_horizon_diagnostics.csv", p2)
    generated.append(p2)

    # fig3
    p3 = fig_dir / "fig3_learning_curves.png"
    _plot_learning_curves(results_dir / "training_logs.csv", results_dir / "monitor_logs.csv", p3)
    generated.append(p3)

    # Load representative frozen agents (first final seed, e.g., seed 42)
    dp_agent = DPAgent.load(ckpt_dir / f"dp_seed_{rep_seed}.npz")
    td_agent = QLearningAgent.load(ckpt_dir / f"td_seed_{rep_seed}.npz")
    pg_agent = ReinforceAgent.load(ckpt_dir / f"pg_seed_{rep_seed}.pt")
    dp_agent.freeze()
    td_agent.freeze()
    pg_agent.freeze()

    # fig4
    generated.append(
        plot_learned_policies_and_values(
            cfg, dp_agent, td_agent, pg_agent, fig_dir / "fig4_learned_policies_and_values.png"
        )
    )

    # fig5
    p5 = fig_dir / "fig5_baseline_comparison.png"
    _plot_baseline_comparison(results_dir / "bootstrap_ci.json", p5)
    generated.append(p5)

    # fig6
    p6 = fig_dir / "fig6_bonus_robustness_comparison.png"
    _plot_bonus_robustness_comparison(results_dir / "bootstrap_ci.json", p6)
    generated.append(p6)

    # fig7
    with open(results_dir / "failures.json", "r", encoding="utf-8") as f:
        failures_payload = json.load(f)
    generated.append(
        plot_failure_trajectories(cfg, failures_payload, fig_dir / "fig7_failure_trajectories.png")
    )

    # fig8
    p8 = fig_dir / "fig8_ablations.png"
    _plot_ablations(results_dir / "ablation_summary.csv", p8)
    generated.append(p8)

    # demo_trajectories.gif
    generated.append(
        generate_demo_gif(cfg, dp_agent, td_agent, pg_agent, fig_dir / "demo_trajectories.gif")
    )

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all project plots and demo GIF.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    paths = generate_all_plots(args.config, quick=args.quick)
    print(f"Generated {len(paths)} visual artifacts (quick={args.quick}).")


if __name__ == "__main__":
    main()
