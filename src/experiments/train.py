"""Final training pipeline on Original only across the five final seeds (M6)."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import torch

from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import GridworldEnv
from src.experiments.rng_utils import (
    compute_sha256_file,
    load_config,
    make_training_streams,
)


def _record_system_info(config_path: Path, out_dir: Path, quick: bool) -> dict[str, Any]:
    info = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "config_path": str(config_path),
        "config_sha256": compute_sha256_file(config_path),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": int(torch.get_num_threads()),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "torch_version": torch.__version__,
    }
    with open(out_dir / "system_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def run_training(config_path: str | Path, quick: bool = False) -> dict[str, Any]:
    """Train DP, Q-Learning, and REINFORCE on Original only and archive checkpoints & logs."""
    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    base_env_cfg = cfg["environment"]
    orig_variant_cfg = cfg["variants"]["original"]
    dp_cfg = cfg["dynamic_programming"]
    q_cfg = cfg["q_learning"]
    pg_cfg = cfg["reinforce"]

    if quick:
        qm = cfg["quick_mode"]
        seeds = [int(s) for s in qm["seeds"]]
        q_episodes = int(qm["q_episodes"])
        pg_episodes = int(qm["pg_episodes"])
        monitor_every = int(qm["monitor_every_episodes"])
        out_dir = Path(qm["output_dir"])
        ckpt_dir = Path(qm["checkpoints_dir"])
    else:
        seeds = [int(s) for s in cfg["seeds"]["final"]]
        q_episodes = int(q_cfg["episodes"])
        pg_episodes = int(pg_cfg["episodes"])
        monitor_every = int(q_cfg["monitor_every_episodes"])
        out_dir = Path("results")
        ckpt_dir = Path("checkpoints")

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sys_info = _record_system_info(cfg_path, out_dir, quick=quick)

    training_rows: list[dict[str, Any]] = []
    monitor_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    dp_policies_by_seed: dict[int, np.ndarray] = {}
    dp_horizon_rows: list[dict[str, Any]] = []

    # 1. Dynamic Programming (Exact planning on Original only)
    for seed in seeds:
        streams = make_training_streams(seed)
        env_orig = GridworldEnv(base_env_cfg, orig_variant_cfg, dynamics_rng=streams.env_dynamics_rng)
        dp = DPAgent(
            seed=seed,
            gamma=float(dp_cfg["gamma"]),
            planning_horizon=int(dp_cfg["planning_horizon"]),
            tie_break_tolerance=float(dp_cfg["tie_break_tolerance"]),
        )
        dp_summary = dp.plan(env_orig, tie_break_rng=streams.tie_break_rng)
        dp.save(ckpt_dir / f"dp_seed_{seed}.npz")
        dp_policies_by_seed[seed] = dp.policy_flat.copy()

        if seed == seeds[0]:
            h_eval = dp.evaluate_policy_vs_horizon(env_orig)
            for idx, h_row in enumerate(h_eval):
                dp_horizon_rows.append(
                    {
                        "seed": seed,
                        "horizon": int(h_row["horizon"]),
                        "v_start": float(h_row["v_start"]),
                        "horizon_increment": float(dp.horizon_increments[idx]),
                        "bellman_residual": float(dp.bellman_residuals[idx]),
                        "undiscounted_return": float(h_row["undiscounted_return"]),
                        "discounted_return": float(h_row["discounted_return"]),
                        "success": bool(h_row["success"]),
                        "length": int(h_row["length"]),
                    }
                )

        n_decision = int(np.sum(dp.decision_mask))
        coverage_rows.append(
            {
                "method": "dp",
                "seed": seed,
                "training_time_sec": float(dp_summary["planning_time_sec"]),
                "episodes": 0,
                "total_steps": 0,
                "num_sweeps": int(dp_summary["num_sweeps"]),
                "backup_count": int(dp_summary["backup_count"]),
                "gradient_updates": 0,
                "max_bellman_residual": float(dp_summary["max_bellman_residual"]),
                "tie_break_count": int(dp_summary["tie_break_count"]),
                "visited_unique_augmented_states": n_decision,
                "total_active_decision_states": n_decision,
                "active_state_coverage_pct": 100.0,
                "visited_unique_base_configs": len(env_orig.non_terminal_configs),
                "total_base_decision_configs": len(env_orig.non_terminal_configs),
                "visited_unique_sa_pairs": int(dp_summary["backup_count"]),
                "total_active_sa_pairs": int(dp_summary["backup_count"]),
                "active_pair_coverage_pct": 100.0,
                "visited_reachable_states": "model_planned",
                "total_reachable_states": "model_planned",
                "reachable_state_coverage_pct": 100.0,
                "visited_reachable_pairs": "model_planned",
                "total_reachable_pairs": "model_planned",
                "reachable_pair_coverage_pct": 100.0,
            }
        )

    # Check if DP policies are identical or differ only at ties
    ref_seed = seeds[0]
    ref_policy = dp_policies_by_seed[ref_seed]
    differing_entries = {
        str(s): int(np.sum(dp_policies_by_seed[s] != ref_policy))
        for s in seeds
    }
    dp_comparison = {
        "reference_seed": ref_seed,
        "differing_policy_entries_vs_ref": differing_entries,
        "all_policies_identical": all(v == 0 for v in differing_entries.values()),
    }
    with open(out_dir / "dp_seed_comparison.json", "w", encoding="utf-8") as f:
        json.dump(dp_comparison, f, indent=2)

    # 2. Tabular Q-Learning
    for seed in seeds:
        streams = make_training_streams(seed)
        env_orig = GridworldEnv(base_env_cfg, orig_variant_cfg, dynamics_rng=streams.env_dynamics_rng)
        td = QLearningAgent(
            seed=seed,
            alpha=float(q_cfg["alpha"]),
            gamma=float(q_cfg["gamma"]),
            epsilon_start=float(q_cfg["epsilon_start"]),
            epsilon_decay=float(q_cfg["epsilon_decay"]),
            epsilon_min=float(q_cfg["epsilon_min"]),
            state_mode=str(q_cfg["state_mode"]),
        )
        td_res = td.train(
            env=env_orig,
            episodes=q_episodes,
            exploration_rng=streams.agent_exploration_rng,
            monitor_every_episodes=monitor_every,
        )
        td.save(ckpt_dir / f"td_seed_{seed}.npz")

        for row in td_res["episode_logs"]:
            training_rows.append(
                {
                    "method": "q_learning",
                    "seed": seed,
                    "episode": int(row["episode"]),
                    "epsilon": float(row["epsilon"]),
                    "undiscounted_return": float(row["undiscounted_return"]),
                    "discounted_return": float(row["discounted_return"]),
                    "length": int(row["length"]),
                    "success": int(bool(row["success"])),
                }
            )
        for row in td_res["monitor_logs"]:
            monitor_rows.append(
                {
                    "method": "q_learning",
                    "seed": seed,
                    "episode": int(row["episode"]),
                    "total_steps": int(row["total_steps"]),
                    "epsilon": float(row["epsilon"]),
                    "rolling_max_abs_delta_q": float(row["rolling_max_abs_delta_q"]),
                    "gradient_updates": 0,
                    "policy_loss": np.nan,
                    "value_loss": np.nan,
                    "entropy": np.nan,
                    "greedy_return": float(row["greedy_return"]),
                    "greedy_discounted_return": float(row["greedy_discounted_return"]),
                    "greedy_length": int(row["greedy_length"]),
                    "greedy_success": int(bool(row["greedy_success"])),
                }
            )
        cov = td_res["coverage"]
        coverage_rows.append(
            {
                "method": "q_learning",
                "seed": seed,
                "training_time_sec": float(td_res["training_time_sec"]),
                "episodes": int(cov["episodes"]),
                "total_steps": int(cov["total_steps"]),
                "num_sweeps": 0,
                "backup_count": 0,
                "gradient_updates": 0,
                "max_bellman_residual": np.nan,
                "tie_break_count": 0,
                "visited_unique_augmented_states": int(cov["visited_unique_augmented_states"]),
                "total_active_decision_states": int(cov["total_active_decision_states"]),
                "active_state_coverage_pct": float(cov["active_state_coverage_pct"]),
                "visited_unique_base_configs": int(cov["visited_unique_base_configs"]),
                "total_base_decision_configs": int(cov["total_base_decision_configs"]),
                "visited_unique_sa_pairs": int(cov["visited_unique_sa_pairs"]),
                "total_active_sa_pairs": int(cov["total_active_sa_pairs"]),
                "active_pair_coverage_pct": float(cov["active_pair_coverage_pct"]),
                "visited_reachable_states": int(cov["visited_reachable_states"]),
                "total_reachable_states": int(cov["total_reachable_states"]),
                "reachable_state_coverage_pct": float(cov["reachable_state_coverage_pct"]),
                "visited_reachable_pairs": int(cov["visited_reachable_pairs"]),
                "total_reachable_pairs": int(cov["total_reachable_pairs"]),
                "reachable_pair_coverage_pct": float(cov["reachable_pair_coverage_pct"]),
            }
        )

    # 3. REINFORCE with baseline
    pg_monitor_every = monitor_every if quick else int(pg_cfg["monitor_every_episodes"])
    for seed in seeds:
        streams = make_training_streams(seed)
        env_orig = GridworldEnv(base_env_cfg, orig_variant_cfg, dynamics_rng=streams.env_dynamics_rng)
        pg = ReinforceAgent(
            seed=seed,
            torch_init_generator=streams.torch_init_generator,
            input_dim=int(pg_cfg["input_dim"]),
            hidden_sizes=tuple(pg_cfg["hidden_sizes"]),
            output_dim=int(pg_cfg["output_dim"]),
            policy_lr=float(pg_cfg["policy_lr"]),
            value_lr=float(pg_cfg["value_lr"]),
            batch_episodes=int(pg_cfg["batch_episodes"]),
            entropy_coef=float(pg_cfg["entropy_coef"]),
            grad_clip_norm=float(pg_cfg["grad_clip_norm"]),
            normalize_advantages=bool(pg_cfg["normalize_advantages"]),
            use_baseline=bool(pg_cfg["use_baseline"]),
            use_time_feature=bool(pg_cfg["use_time_feature"]),
            gamma=float(pg_cfg["gamma"]),
        )
        pg_res = pg.train(
            env=env_orig,
            episodes=pg_episodes,
            pg_action_rng=streams.pg_action_rng,
            monitor_every_episodes=pg_monitor_every,
        )
        pg.save(ckpt_dir / f"pg_seed_{seed}.pt")

        for row in pg_res["episode_logs"]:
            training_rows.append(
                {
                    "method": "reinforce",
                    "seed": seed,
                    "episode": int(row["episode"]),
                    "epsilon": np.nan,
                    "undiscounted_return": float(row["undiscounted_return"]),
                    "discounted_return": float(row["discounted_return"]),
                    "length": int(row["length"]),
                    "success": int(bool(row["success"])),
                }
            )
        for row in pg_res["monitor_logs"]:
            monitor_rows.append(
                {
                    "method": "reinforce",
                    "seed": seed,
                    "episode": int(row["episode"]),
                    "total_steps": int(row["total_steps"]),
                    "epsilon": np.nan,
                    "rolling_max_abs_delta_q": np.nan,
                    "gradient_updates": int(row["gradient_updates"]),
                    "policy_loss": float(row["policy_loss"]),
                    "value_loss": float(row["value_loss"]),
                    "entropy": float(row["entropy"]),
                    "greedy_return": float(row["greedy_return"]),
                    "greedy_discounted_return": float(row["greedy_discounted_return"]),
                    "greedy_length": int(row["greedy_length"]),
                    "greedy_success": int(bool(row["greedy_success"])),
                }
            )
        cov = pg_res["coverage"]
        coverage_rows.append(
            {
                "method": "reinforce",
                "seed": seed,
                "training_time_sec": float(pg_res["training_time_sec"]),
                "episodes": int(cov["episodes"]),
                "total_steps": int(cov["total_steps"]),
                "num_sweeps": 0,
                "backup_count": 0,
                "gradient_updates": int(cov["gradient_updates"]),
                "max_bellman_residual": np.nan,
                "tie_break_count": 0,
                "visited_unique_augmented_states": int(cov["visited_unique_augmented_states"]),
                "total_active_decision_states": int(cov["total_active_decision_states"]),
                "active_state_coverage_pct": float(cov["active_state_coverage_pct"]),
                "visited_unique_base_configs": int(cov["visited_unique_base_configs"]),
                "total_base_decision_configs": int(cov["total_base_decision_configs"]),
                "visited_unique_sa_pairs": "na",
                "total_active_sa_pairs": "na",
                "active_pair_coverage_pct": np.nan,
                "visited_reachable_states": int(cov["visited_reachable_states"]),
                "total_reachable_states": int(cov["total_reachable_states"]),
                "reachable_state_coverage_pct": float(cov["reachable_state_coverage_pct"]),
                "visited_reachable_pairs": "na",
                "total_reachable_pairs": "na",
                "reachable_pair_coverage_pct": np.nan,
            }
        )

    pd.DataFrame(training_rows).to_csv(out_dir / "training_logs.csv", index=False)
    pd.DataFrame(monitor_rows).to_csv(out_dir / "monitor_logs.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(out_dir / "coverage_summary.csv", index=False)
    pd.DataFrame(dp_horizon_rows).to_csv(out_dir / "dp_horizon_diagnostics.csv", index=False)

    return {
        "system_info": sys_info,
        "seeds": seeds,
        "dp_comparison": dp_comparison,
        "coverage_rows": coverage_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DP, Q-Learning, and REINFORCE on Original.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--quick", action="store_true", help="Run tiny smoke-test into results_quick/")
    args = parser.parse_args()
    res = run_training(args.config, quick=args.quick)
    print(f"Training completed for seeds={res['seeds']} (quick={args.quick}).")


if __name__ == "__main__":
    main()
