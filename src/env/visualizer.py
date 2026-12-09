"""Matplotlib visualizations and Pillow trajectory GIF generator (Section 16)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.env.gridworld import ACTION_DELTAS, GridworldEnv, compute_feature_vector, encode_state, resolve_env_config
from src.experiments.rng_utils import make_eval_streams

ARROW_VEC: dict[int, tuple[float, float]] = {
    0: (0.0, -0.32),  # Up (row decreases -> y decreases when origin top)
    1: (0.32, 0.0),   # Right
    2: (0.0, 0.32),   # Down
    3: (-0.32, 0.0),  # Left
}


def _draw_base_grid(
    ax: plt.Axes,
    resolved_cfg: Any,
    show_coords: bool = False,
    value_grid: np.ndarray | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Any:
    """Render the 6x6 Gridworld entities onto a Matplotlib Axes (row 0 at top)."""
    rows, cols = resolved_cfg.rows, resolved_cfg.cols
    c1, c2 = resolved_cfg.gems
    im = None
    if value_grid is not None:
        masked = value_grid.copy().astype(np.float64)
        im = ax.imshow(masked, cmap="YlGnBu", vmin=vmin, vmax=vmax, origin="upper", aspect="equal")

    for r in range(rows):
        for c in range(cols):
            pos = (r, c)
            facecolor = "none"
            label = ""
            text_color = "#111827"
            fontweight = "bold"
            if pos in resolved_cfg.walls:
                facecolor = "#374151"
                label = "#"
                text_color = "#F9FAFB"
            elif pos in resolved_cfg.hazards:
                facecolor = "#FCA5A5" if value_grid is None else "#EF4444"
                label = "X"
                text_color = "#7F1D1D" if value_grid is None else "#FFFFFF"
            elif pos == resolved_cfg.goal:
                facecolor = "#86EFAC" if value_grid is None else "#10B981"
                label = "G"
                text_color = "#064E3B" if value_grid is None else "#FFFFFF"
            elif pos == c1:
                facecolor = "#FDE68A" if value_grid is None else "none"
                label = "C1"
                text_color = "#92400E"
            elif pos == c2:
                facecolor = "#FDE68A" if value_grid is None else "none"
                label = "C2"
                text_color = "#92400E"
            elif pos == resolved_cfg.start:
                facecolor = "#BFDBFE" if value_grid is None else "none"
                label = "S"
                text_color = "#1E3A8A"
            elif value_grid is None:
                facecolor = "#F9FAFB"

            rect = patches.Rectangle(
                (c - 0.5, r - 0.5),
                1.0,
                1.0,
                linewidth=1.0,
                edgecolor="#9CA3AF",
                facecolor=facecolor,
                alpha=0.92 if facecolor != "none" else 1.0,
            )
            ax.add_patch(rect)
            if label:
                ax.text(
                    c,
                    r - (0.18 if (value_grid is not None and label in {"S", "C1", "C2"}) else 0.0),
                    label,
                    ha="center",
                    va="center",
                    fontsize=10 if value_grid is not None else 12,
                    fontweight=fontweight,
                    color=text_color,
                    zorder=5,
                )
            elif show_coords:
                ax.text(
                    c,
                    r,
                    f"({r},{c})",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#6B7280",
                    zorder=4,
                )

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xlabel("Column (c)")
    ax.set_ylabel("Row (r)")
    return im


def plot_gridworld_map_and_mdp(cfg: dict[str, Any], out_path: str | Path) -> Path:
    """Generate fig1_gridworld_map_and_mdp.png."""
    resolved = resolve_env_config(cfg["environment"], cfg["variants"]["original"])
    fig, (ax_map, ax_mdp) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    _draw_base_grid(ax_map, resolved, show_coords=True)
    # Overlay direct (10-step) and both-gems (18-step) illustrative paths
    direct_path = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5)]
    gems_path = [
        (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (3, 2), (3, 3),
        (2, 3), (1, 3), (1, 4), (1, 3), (2, 3), (3, 3), (3, 4), (3, 5), (4, 5), (5, 5),
    ]
    ax_map.plot(
        [c - 0.08 for _, c in direct_path],
        [r + 0.08 for r, _ in direct_path],
        linestyle="--",
        linewidth=2.0,
        color="#2563EB",
        label="Direct route (10 steps, R=9.64)",
        zorder=6,
    )
    ax_map.plot(
        [c + 0.08 for _, c in gems_path],
        [r - 0.08 for r, _ in gems_path],
        linestyle="-.",
        linewidth=2.0,
        color="#D97706",
        label="Both-gems route (18 steps, R=13.32)",
        zorder=6,
    )
    ax_map.set_title("Frozen 6x6 Gridworld Map & Shortest Routes", fontsize=12, fontweight="bold")
    ax_map.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Right panel: Transition-outcome diagram & reward precedence summary
    ax_mdp.axis("off")
    ax_mdp.set_xlim(0, 10)
    ax_mdp.set_ylim(0, 10)
    ax_mdp.set_title("Finite-Horizon MDP Dynamics & Reward Precedence", fontsize=12, fontweight="bold")

    # Deterministic box
    ax_mdp.add_patch(patches.FancyBboxPatch((0.3, 6.2), 4.2, 3.2, boxstyle="round,pad=0.2", fc="#EFF6FF", ec="#3B82F6", lw=1.5))
    ax_mdp.text(2.4, 9.0, "Original / var_start / var_reward", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1E3A8A")
    ax_mdp.text(2.4, 8.3, "Intended Action: p = 1.00", ha="center", va="top", fontsize=9)
    ax_mdp.annotate("", xy=(2.4, 7.9), xytext=(2.4, 6.7), arrowprops=dict(arrowstyle="->", lw=2.5, color="#1D4ED8"))
    ax_mdp.text(2.4, 6.5, "Deterministic step (H = 50, gamma = 0.99)", ha="center", va="bottom", fontsize=8.5)

    # Stochastic box
    ax_mdp.add_patch(patches.FancyBboxPatch((5.2, 6.2), 4.5, 3.2, boxstyle="round,pad=0.2", fc="#FEF3C7", ec="#D97706", lw=1.5))
    ax_mdp.text(7.45, 9.0, "Held-out var_dynamics", ha="center", va="top", fontsize=9.5, fontweight="bold", color="#92400E")
    ax_mdp.annotate("", xy=(7.45, 8.2), xytext=(7.45, 6.9), arrowprops=dict(arrowstyle="->", lw=2.5, color="#B45309"))
    ax_mdp.text(7.45, 8.35, "0.70 intended", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_mdp.annotate("", xy=(6.1, 6.9), xytext=(7.45, 6.9), arrowprops=dict(arrowstyle="->", lw=1.8, color="#D97706"))
    ax_mdp.text(6.0, 7.1, "0.15 perp 1", ha="center", va="bottom", fontsize=8)
    ax_mdp.annotate("", xy=(8.8, 6.9), xytext=(7.45, 6.9), arrowprops=dict(arrowstyle="->", lw=1.8, color="#D97706"))
    ax_mdp.text(8.9, 7.1, "0.15 perp 2", ha="center", va="bottom", fontsize=8)
    ax_mdp.text(7.45, 6.4, "No prob redistribution on wall/OOB", ha="center", va="bottom", fontsize=8)

    # Reward Precedence table box
    ax_mdp.add_patch(patches.FancyBboxPatch((0.3, 0.5), 9.4, 5.1, boxstyle="round,pad=0.2", fc="#F9FAFB", ec="#6B7280", lw=1.2))
    summary_text = (
        "State Space: x = (r, c, m) in 6x6x4 = 144 configs; augmented s = (x, t), t in {0..50} -> 7,344 IDs\n"
        "Actions: A = {0: Up, 1: Right, 2: Down, 3: Left}; Wall/OOB stays put and consumes 1 step\n\n"
        "Strict Reward Precedence:\n"
        "  1. Wall or Out-of-Bounds  ->  r = -0.10, stay in place, terminated = False\n"
        "  2. Goal (5,5)             ->  r = +10.00, terminated = True (success)\n"
        "  3. Hazard (4 cells)       ->  r = -5.00, terminated = True (failure)\n"
        "  4. First Gem C1 or C2     ->  r = +1.96 (+0.06 in var_reward), sets mask bit\n"
        "  5. Floor / S / Revisited  ->  r = -0.04, terminated = False\n"
        "  Truncation: truncated = (not terminated) and (t_next == 0)"
    )
    ax_mdp.text(0.55, 5.3, summary_text, ha="left", va="top", fontsize=8.8, family="monospace", linespacing=1.45)

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_learned_policies_and_values(
    cfg: dict[str, Any],
    dp_agent: Any,
    td_agent: Any,
    pg_agent: Any,
    out_path: str | Path,
) -> Path:
    """Generate fig4_learned_policies_and_values.png for masks m=0 and m=3 at t=50."""
    resolved = resolve_env_config(cfg["environment"], cfg["variants"]["original"])
    masks = [0, 3]
    agents = [("DP (Optimal)", dp_agent), ("Q-Learning (Tabular)", td_agent), ("REINFORCE (18-D Net)", pg_agent)]

    value_grids: dict[tuple[int, str], np.ndarray] = {}
    policy_grids: dict[tuple[int, str], np.ndarray] = {}
    visited_grids: dict[tuple[int, str], np.ndarray] = {}

    for m in masks:
        for title, agent in agents:
            v_mat = np.zeros((resolved.rows, resolved.cols), dtype=np.float64)
            p_mat = np.full((resolved.rows, resolved.cols), -1, dtype=np.int64)
            vis_mat = np.ones((resolved.rows, resolved.cols), dtype=bool)
            for r in range(resolved.rows):
                for c in range(resolved.cols):
                    if (r, c) in resolved.walls or (r, c) in resolved.hazards or (r, c) == resolved.goal:
                        v_mat[r, c] = np.nan
                        continue
                    sid = encode_state(r, c, m, 50, resolved.rows, resolved.cols, resolved.max_steps)
                    fv = compute_feature_vector(r, c, m, 50, resolved)
                    obs = {"state_id": sid, "feature_vector": fv}
                    p_mat[r, c] = agent.select_action(obs, deterministic=True)
                    vis_mat[r, c] = agent.is_state_visited(sid)
                    if agent.name == "dp":
                        v_mat[r, c] = agent.state_value(r, c, m, 50)
                    elif agent.name == "q_learning":
                        v_mat[r, c] = agent.state_value_at(sid)
                    else:
                        v_mat[r, c] = agent.state_value_from_obs(obs)
            value_grids[(m, title)] = v_mat
            policy_grids[(m, title)] = p_mat
            visited_grids[(m, title)] = vis_mat

    all_vals = np.concatenate([v[~np.isnan(v)] for v in value_grids.values()])
    vmin, vmax = float(np.min(all_vals)), float(np.max(all_vals))

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.8), constrained_layout=True)
    im_ref = None
    for row_idx, m in enumerate(masks):
        mask_desc = "m = 0 (No gems collected)" if m == 0 else "m = 3 (Both gems collected)"
        for col_idx, (title, _) in enumerate(agents):
            ax = axes[row_idx, col_idx]
            v_mat = value_grids[(m, title)]
            p_mat = policy_grids[(m, title)]
            vis_mat = visited_grids[(m, title)]
            im_ref = _draw_base_grid(ax, resolved, value_grid=v_mat, vmin=vmin, vmax=vmax)

            for r in range(resolved.rows):
                for c in range(resolved.cols):
                    a = int(p_mat[r, c])
                    if a < 0:
                        continue
                    dx, dy = ARROW_VEC[a]
                    is_dark = (
                        not np.isnan(v_mat[r, c])
                        and (vmax > vmin)
                        and ((v_mat[r, c] - vmin) / (vmax - vmin) >= 0.55)
                    )
                    if vis_mat[r, c]:
                        arrow_color = "#FFFFFF" if is_dark else "#111827"
                    else:
                        arrow_color = "#D1D5DB" if is_dark else "#6B7280"
                    text_color = "#FFFFFF" if is_dark else "#111827"
                    ax.annotate(
                        "",
                        xy=(c + dx, r + dy),
                        xytext=(c - 0.35 * dx, r - 0.35 * dy),
                        arrowprops=dict(arrowstyle="->", lw=1.9, color=arrow_color),
                        zorder=7,
                    )
                    if not np.isnan(v_mat[r, c]):
                        ax.text(
                            c,
                            r + 0.34,
                            f"{v_mat[r, c]:.1f}",
                            ha="center",
                            va="center",
                            fontsize=7.0,
                            fontweight="bold" if is_dark else "normal",
                            color=text_color,
                            zorder=6,
                        )
            ax.set_title(f"{title}\n{mask_desc}, t=50", fontsize=10.5, fontweight="bold")

    if im_ref is not None:
        cbar = fig.colorbar(im_ref, ax=axes, shrink=0.85, pad=0.02)
        cbar.set_label("Estimated / Optimal State Value V(r, c, m, t=50)", fontsize=10)

    fig.suptitle(
        "Learned Greedy Policies & Value Heatmaps at t=50 (Seed 42; Gray arrows = unseen state fallback)",
        fontsize=13,
        fontweight="bold",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_failure_trajectories(
    cfg: dict[str, Any],
    failures_payload: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Generate fig7_failure_trajectories.png overlaying saved verified traces."""
    resolved = resolve_env_config(cfg["environment"], cfg["variants"]["original"])
    cases = list(failures_payload.get("cases", []))

    # Prefer up to 4 diverse cases covering distinct labels/conditions
    selected: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for c in cases:
        if c["analysis_label"] not in seen_labels:
            selected.append(c)
            seen_labels.add(c["analysis_label"])
        if len(selected) == 4:
            break
    for c in cases:
        if len(selected) >= 4:
            break
        if c not in selected:
            selected.append(c)

    if not selected:
        fig, ax = plt.subplots(figsize=(7, 5))
        _draw_base_grid(ax, resolved, show_coords=True)
        ax.set_title("No Failure or Robustness-Degradation Traces Recorded")
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return out

    n_cases = len(selected)
    ncols = 2 if n_cases > 1 else 1
    nrows = int(np.ceil(n_cases / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.8 * ncols, 5.8 * nrows), squeeze=False)

    for idx, case in enumerate(selected):
        ax = axes[idx // ncols, idx % ncols]
        _draw_base_grid(ax, resolved, show_coords=False)
        trace = case["trace"]

        pts_r = [trace[0]["state_before"][0]] + [st["next_state"][0] for st in trace]
        pts_c = [trace[0]["state_before"][1]] + [st["next_state"][1] for st in trace]

        # Plot slight jitter per step index so overlapping loops remain visible
        jitter_r = [r + 0.015 * ((i % 5) - 2) for i, r in enumerate(pts_r)]
        jitter_c = [c + 0.015 * ((i % 5) - 2) for i, c in enumerate(pts_c)]

        ax.plot(jitter_c, jitter_r, color="#1D4ED8", linewidth=2.0, alpha=0.85, zorder=6)
        ax.scatter([pts_c[0]], [pts_r[0]], s=110, c="#2563EB", marker="o", edgecolors="white", zorder=8, label="Start")
        ax.scatter([pts_c[-1]], [pts_r[-1]], s=140, c="#DC2626", marker="*", edgecolors="white", zorder=9, label="End")

        # Mark stochastic slips and unseen states
        slip_coords = [
            (st["state_before"][1], st["state_before"][0])
            for st in trace
            if st["actual_dir"] != st["action"]
        ]
        if slip_coords:
            ax.scatter(
                [x[0] for x in slip_coords],
                [x[1] for x in slip_coords],
                s=95,
                facecolors="none",
                edgecolors="#D97706",
                linewidths=2.0,
                zorder=8,
                label="Slip step",
            )
        unseen_coords = [
            (st["state_before"][1], st["state_before"][0])
            for st in trace
            if not st["training_visited"]
        ]
        if unseen_coords:
            ax.scatter(
                [x[0] for x in unseen_coords],
                [x[1] for x in unseen_coords],
                s=55,
                c="#6B7280",
                marker="s",
                alpha=0.7,
                zorder=7,
                label="Unseen state",
            )

        paired_str = (
            f" | Orig={case['paired_original_return']:.2f}"
            if case.get("paired_original_return") is not None
            else ""
        )
        ax.set_title(
            f"Case {case['case_index']}: {case['method']} (seed {case['seed']}) in {case['condition']}\n"
            f"{case['analysis_label']} | {case['final_task_outcome']} | "
            f"len={case['length']}, R={case['undiscounted_return']:.2f}{paired_str}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)

    for extra_idx in range(n_cases, nrows * ncols):
        axes[extra_idx // ncols, extra_idx % ncols].axis("off")

    fig.suptitle("Verified Failure & Robustness-Degradation Trajectory Overlays", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_demo_gif(
    cfg: dict[str, Any],
    dp_agent: Any,
    td_agent: Any,
    pg_agent: Any,
    out_path: str | Path,
    max_frames_per_scene: int = 30,
) -> Path:
    """Create demo_trajectories.gif comparing DP, Q-Learning, and REINFORCE across scenes."""
    resolved = resolve_env_config(cfg["environment"], cfg["variants"]["original"])
    agents = [("DP", dp_agent), ("Q-Learning", td_agent), ("REINFORCE", pg_agent)]
    scenes = [("original", 0), ("var_dynamics", 0)]

    frames: list[Image.Image] = []
    for cond, ep_idx in scenes:
        rollouts: list[list[dict[str, Any]]] = []
        for _, agent in agents:
            streams = make_eval_streams(
                ep_idx,
                start_seed_base=int(cfg["evaluation"]["eval_scenario_seeds"]["start_seed_base"]),
                dynamics_seed_base=int(cfg["evaluation"]["eval_scenario_seeds"]["dynamics_seed_base"]),
            )
            env = GridworldEnv(cfg["environment"], cfg["variants"][cond], dynamics_rng=streams.dynamics_rng)
            obs, info = env.reset(start_rng=streams.start_rng)
            traj = [{"pos": info["x"][:2], "mask": info["x"][2], "ret": 0.0, "event": "reset"}]
            done = False
            total_r = 0.0
            while not done and len(traj) <= max_frames_per_scene:
                a = agent.select_action(obs, deterministic=True)
                obs, rew, term, trunc, info = env.step(a)
                total_r += rew
                traj.append(
                    {
                        "pos": info["x"][:2],
                        "mask": info["x"][2],
                        "ret": total_r,
                        "event": info["event"],
                    }
                )
                done = term or trunc
            rollouts.append(traj)

        max_len = max(len(t) for t in rollouts)
        for step_t in range(max_len):
            fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3))
            for idx, ((name, _), traj) in enumerate(zip(agents, rollouts)):
                ax = axes[idx]
                _draw_base_grid(ax, resolved)
                cur = traj[min(step_t, len(traj) - 1)]
                path_pts = [tr["pos"] for tr in traj[: min(step_t, len(traj) - 1) + 1]]
                ax.plot(
                    [p[1] for p in path_pts],
                    [p[0] for p in path_pts],
                    color="#2563EB",
                    linewidth=2.0,
                    zorder=6,
                )
                ax.scatter(
                    [cur["pos"][1]],
                    [cur["pos"][0]],
                    s=180,
                    c="#2563EB",
                    edgecolors="white",
                    linewidths=1.8,
                    zorder=8,
                )
                ax.set_title(
                    f"{name}\nstep={min(step_t, len(traj)-1)} | mask={cur['mask']} | R={cur['ret']:.2f}",
                    fontsize=9.5,
                    fontweight="bold",
                )
            fig.suptitle(f"Frozen Policy Rollouts (Seed 42) — Condition: {cond}", fontsize=11.5, fontweight="bold")
            plt.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=110)
            plt.close(fig)
            buf.seek(0)
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=320,
        loop=0,
    )
    return out
