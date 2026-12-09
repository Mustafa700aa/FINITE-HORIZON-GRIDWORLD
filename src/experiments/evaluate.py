"""Frozen-policy evaluation across Original and three held-out variants (M7)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.agents.base_agent import BaseAgent
from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import GridworldEnv, decode_state
from src.experiments.rng_utils import load_config, make_eval_streams
from src.experiments.stats_utils import (
    compute_across_seed_t_ci,
    compute_bootstrap_summaries,
)

METHODS_ORDER = ["dp", "q_learning", "reinforce"]
CONDITIONS_ORDER = ["original", "var_start", "var_dynamics", "var_reward"]


def _load_agent(method: str, seed: int, ckpt_dir: Path) -> BaseAgent:
    if method == "dp":
        return DPAgent.load(ckpt_dir / f"dp_seed_{seed}.npz")
    if method == "q_learning":
        return QLearningAgent.load(ckpt_dir / f"td_seed_{seed}.npz")
    if method == "reinforce":
        return ReinforceAgent.load(ckpt_dir / f"pg_seed_{seed}.pt")
    raise ValueError(f"Unknown method: {method!r}")


def run_evaluation(config_path: str | Path, quick: bool = False) -> dict[str, Any]:
    """Evaluate all 15 frozen checkpoints across 4 conditions (6,000 episodes total in full mode)."""
    cfg = load_config(config_path)
    base_env_cfg = cfg["environment"]
    variants_cfg = cfg["variants"]
    eval_cfg = cfg["evaluation"]
    gamma = float(cfg["dynamic_programming"]["gamma"])

    start_seed_base = int(eval_cfg["eval_scenario_seeds"]["start_seed_base"])
    dynamics_seed_base = int(eval_cfg["eval_scenario_seeds"]["dynamics_seed_base"])
    conf_level = float(eval_cfg["confidence_level"])
    t_crit_df4 = float(eval_cfg["t_critical_df4"])
    bootstrap_seed = int(eval_cfg["bootstrap"]["bootstrap_seed"])

    if quick:
        qm = cfg["quick_mode"]
        seeds = [int(s) for s in qm["seeds"]]
        n_episodes = int(qm["eval_episodes"])
        n_resamples = int(qm["bootstrap_resamples"])
        out_dir = Path(qm["output_dir"])
        ckpt_dir = Path(qm["checkpoints_dir"])
    else:
        seeds = [int(s) for s in cfg["seeds"]["final"]]
        n_episodes = int(eval_cfg["episodes_per_seed_per_condition"])
        n_resamples = int(eval_cfg["bootstrap"]["n_resamples"])
        out_dir = Path("results")
        ckpt_dir = Path("checkpoints")

    out_dir.mkdir(parents=True, exist_ok=True)

    episodes_csv_path = out_dir / "eval_episodes.csv"
    steps_csv_path = out_dir / "eval_steps.csv"

    ep_fieldnames = [
        "method",
        "seed",
        "condition",
        "episode_idx",
        "init_state_id",
        "init_r",
        "init_c",
        "init_m",
        "init_t",
        "undiscounted_return",
        "discounted_return",
        "length",
        "success",
        "outcome",
        "visited_steps_count",
        "unseen_steps_count",
        "visited_step_fraction",
        "start_state_visited",
        "gem_c1_collected",
        "gem_c2_collected",
        "gems_collected_count",
        "collision_count",
    ]
    step_fieldnames = [
        "method",
        "seed",
        "condition",
        "episode_idx",
        "step_idx",
        "state_id_before",
        "state_before",
        "training_visited",
        "action",
        "actual_dir",
        "next_state_id",
        "next_state",
        "reward",
        "remaining_steps",
        "event",
        "terminated",
        "truncated",
    ]

    freeze_records: list[dict[str, Any]] = []
    episode_summary_rows: list[dict[str, Any]] = []

    with (
        open(episodes_csv_path, "w", newline="", encoding="utf-8") as ep_f,
        open(steps_csv_path, "w", newline="", encoding="utf-8") as step_f,
    ):
        ep_writer = csv.DictWriter(ep_f, fieldnames=ep_fieldnames)
        step_writer = csv.DictWriter(step_f, fieldnames=step_fieldnames)
        ep_writer.writeheader()
        step_writer.writeheader()

        for method in METHODS_ORDER:
            for seed in seeds:
                agent = _load_agent(method, seed, ckpt_dir)
                agent.freeze()
                pre_hash = agent.compute_freeze_hash()
                episodes_for_agent = 0

                for condition in CONDITIONS_ORDER:
                    env = GridworldEnv(base_env_cfg, variants_cfg[condition])
                    for ep_idx in range(n_episodes):
                        streams = make_eval_streams(
                            ep_idx,
                            start_seed_base=start_seed_base,
                            dynamics_seed_base=dynamics_seed_base,
                        )
                        env.set_dynamics_rng(streams.dynamics_rng)
                        obs, _ = env.reset(start_rng=streams.start_rng)

                        init_sid = int(obs["state_id"])
                        init_r, init_c, init_m, init_t = decode_state(init_sid)
                        start_visited = bool(agent.is_state_visited(init_sid))

                        done = False
                        step_idx = 0
                        undisc = 0.0
                        disc = 0.0
                        discount = 1.0
                        visited_cnt = 0
                        unseen_cnt = 0
                        collisions = 0
                        final_event = "timeout"
                        final_mask = init_m
                        ep_success = False

                        while not done:
                            sid_before = int(obs["state_id"])
                            r_b, c_b, m_b, t_b = decode_state(sid_before)
                            is_vis = bool(agent.is_state_visited(sid_before))
                            if is_vis:
                                visited_cnt += 1
                            else:
                                unseen_cnt += 1

                            action = agent.select_action(obs, deterministic=True)
                            next_obs, reward, term, trunc, info = env.step(action)

                            next_sid = int(next_obs["state_id"])
                            nr, nc, nm, nt = decode_state(next_sid)
                            event = str(info["event"])
                            if event == "collision":
                                collisions += 1

                            step_writer.writerow(
                                {
                                    "method": method,
                                    "seed": seed,
                                    "condition": condition,
                                    "episode_idx": ep_idx,
                                    "step_idx": step_idx,
                                    "state_id_before": sid_before,
                                    "state_before": f"({r_b},{c_b},{m_b},{t_b})",
                                    "training_visited": int(is_vis),
                                    "action": int(action),
                                    "actual_dir": int(info["actual_dir"]),
                                    "next_state_id": next_sid,
                                    "next_state": f"({nr},{nc},{nm},{nt})",
                                    "reward": f"{reward:.6f}",
                                    "remaining_steps": nt,
                                    "event": event,
                                    "terminated": int(term),
                                    "truncated": int(trunc),
                                }
                            )

                            undisc += reward
                            disc += discount * reward
                            discount *= gamma
                            step_idx += 1
                            obs = next_obs
                            final_mask = nm

                            if term:
                                final_event = "goal" if info["success"] else "hazard"
                                ep_success = bool(info["success"])
                                done = True
                            elif trunc:
                                final_event = "timeout"
                                ep_success = False
                                done = True

                        c1_coll = int((final_mask & 1) != 0)
                        c2_coll = int((final_mask & 2) != 0)
                        ep_row = {
                            "method": method,
                            "seed": seed,
                            "condition": condition,
                            "episode_idx": ep_idx,
                            "init_state_id": init_sid,
                            "init_r": init_r,
                            "init_c": init_c,
                            "init_m": init_m,
                            "init_t": init_t,
                            "undiscounted_return": float(undisc),
                            "discounted_return": float(disc),
                            "length": int(step_idx),
                            "success": int(ep_success),
                            "outcome": final_event,
                            "visited_steps_count": int(visited_cnt),
                            "unseen_steps_count": int(unseen_cnt),
                            "visited_step_fraction": float(visited_cnt / step_idx) if step_idx > 0 else 0.0,
                            "start_state_visited": int(start_visited),
                            "gem_c1_collected": c1_coll,
                            "gem_c2_collected": c2_coll,
                            "gems_collected_count": c1_coll + c2_coll,
                            "collision_count": int(collisions),
                        }
                        ep_writer.writerow(ep_row)
                        episode_summary_rows.append(ep_row)
                        episodes_for_agent += 1

                post_hash = agent.compute_freeze_hash()
                hashes_match = pre_hash == post_hash
                if not hashes_match or not agent.is_frozen:
                    raise AssertionError(
                        f"Freeze verification failed for ({method}, seed={seed}): "
                        f"pre={pre_hash}, post={post_hash}, is_frozen={agent.is_frozen}"
                    )
                freeze_records.append(
                    {
                        "method": method,
                        "seed": seed,
                        "is_frozen": bool(agent.is_frozen),
                        "pre_hash": pre_hash,
                        "post_hash": post_hash,
                        "hashes_match": bool(hashes_match),
                        "episodes_evaluated": int(episodes_for_agent),
                    }
                )

    with open(out_dir / "freeze_verification.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "all_verified": all(r["hashes_match"] and r["is_frozen"] for r in freeze_records),
                "total_agents": len(freeze_records),
                "total_episodes_evaluated": len(episode_summary_rows),
                "records": freeze_records,
            },
            f,
            indent=2,
        )

    df = pd.DataFrame(episode_summary_rows)

    # Seed-level aggregation (per method, seed, condition)
    seed_summary_rows: list[dict[str, Any]] = []
    for method in METHODS_ORDER:
        for condition in CONDITIONS_ORDER:
            for seed in seeds:
                sub = df[(df["method"] == method) & (df["condition"] == condition) & (df["seed"] == seed)]
                seed_summary_rows.append(
                    {
                        "method": method,
                        "condition": condition,
                        "seed": seed,
                        "n_episodes": int(len(sub)),
                        "mean_return": float(sub["undiscounted_return"].mean()),
                        "within_seed_return_sd": float(sub["undiscounted_return"].std(ddof=1))
                        if len(sub) > 1
                        else 0.0,
                        "mean_discounted_return": float(sub["discounted_return"].mean()),
                        "success_rate_pct": float(100.0 * sub["success"].mean()),
                        "within_seed_success_sd_pct": float(100.0 * sub["success"].std(ddof=1))
                        if len(sub) > 1
                        else 0.0,
                        "mean_length": float(sub["length"].mean()),
                        "mean_visited_step_fraction": float(sub["visited_step_fraction"].mean()),
                        "start_visited_pct": float(100.0 * sub["start_state_visited"].mean()),
                    }
                )
    seed_df = pd.DataFrame(seed_summary_rows)
    seed_df.to_csv(out_dir / "seed_summary.csv", index=False)

    # Across-seed t-CI summaries & paired within-method deltas
    t_crit_use = t_crit_df4 if len(seeds) == 5 else None
    across_seed_summary: dict[str, dict[str, Any]] = {}
    across_seed_deltas: dict[str, dict[str, Any]] = {}

    for method in METHODS_ORDER:
        across_seed_summary[method] = {}
        across_seed_deltas[method] = {}
        orig_sub = seed_df[(seed_df["method"] == method) & (seed_df["condition"] == "original")].sort_values("seed")
        orig_rets = orig_sub["mean_return"].to_numpy(dtype=np.float64)
        orig_succ = orig_sub["success_rate_pct"].to_numpy(dtype=np.float64)
        orig_lens = orig_sub["mean_length"].to_numpy(dtype=np.float64)

        for condition in CONDITIONS_ORDER:
            sub = seed_df[(seed_df["method"] == method) & (seed_df["condition"] == condition)].sort_values("seed")
            rets = sub["mean_return"].to_numpy(dtype=np.float64)
            succ = sub["success_rate_pct"].to_numpy(dtype=np.float64)
            lens = sub["mean_length"].to_numpy(dtype=np.float64)
            across_seed_summary[method][condition] = {
                "return": compute_across_seed_t_ci(rets, conf_level, t_crit_use),
                "success_pct": compute_across_seed_t_ci(succ, conf_level, t_crit_use),
                "length": compute_across_seed_t_ci(lens, conf_level, t_crit_use),
            }
            if condition != "original":
                across_seed_deltas[method][condition] = {
                    "delta_return": compute_across_seed_t_ci(rets - orig_rets, conf_level, t_crit_use),
                    "delta_success_pct": compute_across_seed_t_ci(succ - orig_succ, conf_level, t_crit_use),
                    "delta_length": compute_across_seed_t_ci(lens - orig_lens, conf_level, t_crit_use),
                }

    # Build (n_seeds, m_episodes) score matrices for bootstrap
    def _build_matrix(col: str, scale: float = 1.0) -> dict[str, dict[str, np.ndarray]]:
        matrices: dict[str, dict[str, np.ndarray]] = {}
        for m in METHODS_ORDER:
            matrices[m] = {}
            for c in CONDITIONS_ORDER:
                mat = np.zeros((len(seeds), n_episodes), dtype=np.float64)
                for s_i, seed in enumerate(seeds):
                    sub = df[
                        (df["method"] == m) & (df["condition"] == c) & (df["seed"] == seed)
                    ].sort_values("episode_idx")
                    mat[s_i, :] = sub[col].to_numpy(dtype=np.float64) * scale
                matrices[m][c] = mat
        return matrices

    ret_boot = compute_bootstrap_summaries(
        _build_matrix("undiscounted_return", 1.0),
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=conf_level,
    )
    succ_boot = compute_bootstrap_summaries(
        _build_matrix("success", 100.0),
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=conf_level,
    )
    len_boot = compute_bootstrap_summaries(
        _build_matrix("length", 1.0),
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        confidence_level=conf_level,
    )

    rankings_by_condition: dict[str, list[dict[str, Any]]] = {}
    for cond in CONDITIONS_ORDER:
        ranked = sorted(
            [
                {
                    "method": m,
                    "mean_return": across_seed_summary[m][cond]["return"]["mean"],
                    "mean_success_pct": across_seed_summary[m][cond]["success_pct"]["mean"],
                    "mean_length": across_seed_summary[m][cond]["length"]["mean"],
                }
                for m in METHODS_ORDER
            ],
            key=lambda item: (-item["mean_return"], -item["mean_success_pct"], item["mean_length"]),
        )
        for rank_idx, item in enumerate(ranked, start=1):
            item["rank"] = rank_idx
        rankings_by_condition[cond] = ranked

    bootstrap_payload = {
        "quick_mode": bool(quick),
        "n_seeds": len(seeds),
        "n_episodes_per_seed_per_condition": n_episodes,
        "confidence_level": conf_level,
        "across_seed_summary": across_seed_summary,
        "across_seed_deltas": across_seed_deltas,
        "rankings_by_condition": rankings_by_condition,
        "return_bootstrap": ret_boot,
        "success_bootstrap": succ_boot,
        "length_bootstrap": len_boot,
    }
    with open(out_dir / "bootstrap_ci.json", "w", encoding="utf-8") as f:
        json.dump(bootstrap_payload, f, indent=2)

    return bootstrap_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen agents across 4 conditions.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--quick", action="store_true", help="Run tiny smoke-test into results_quick/")
    args = parser.parse_args()
    summary = run_evaluation(args.config, quick=args.quick)
    print(f"Evaluation completed (quick={args.quick}).")
    for cond, ranked in summary["rankings_by_condition"].items():
        top = ranked[0]
        print(f"  {cond}: #1={top['method']} (ret={top['mean_return']:.3f}, succ={top['mean_success_pct']:.1f}%)")


if __name__ == "__main__":
    main()
