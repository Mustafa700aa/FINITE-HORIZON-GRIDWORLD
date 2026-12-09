"""Hyperparameter, representation, and reward-design ablations A1-A8 (Section 12.3)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import GridworldEnv
from src.experiments.rng_utils import load_config, make_training_streams


def _greedy_eval(agent: Any, env: GridworldEnv) -> dict[str, Any]:
    obs, _ = env.reset()
    done = False
    undisc = 0.0
    steps = 0
    success = False
    final_mask = 0
    while not done:
        action = agent.select_action(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)
        undisc += reward
        steps += 1
        final_mask = int(info["x"][2])
        success = bool(info["success"])
        done = term or trunc
    return {
        "greedy_return": float(undisc),
        "greedy_length": int(steps),
        "greedy_success": bool(success),
        "collected_c1": bool((final_mask & 1) != 0),
        "collected_c2": bool((final_mask & 2) != 0),
    }


def run_ablations(config_path: str | Path, quick: bool = False) -> pd.DataFrame:
    """Run ablations A1-A8 on tuning seeds in Original only."""
    cfg = load_config(config_path)
    base_env_cfg = cfg["environment"]
    orig_var_cfg = cfg["variants"]["original"]
    q_cfg = cfg["q_learning"]
    pg_cfg = cfg["reinforce"]
    dp_cfg = cfg["dynamic_programming"]
    abl_cfg = cfg["ablations"]

    if quick:
        qm = cfg["quick_mode"]
        seeds = [int(s) for s in qm["tuning_seeds"]]
        q_default_ep = int(qm["q_episodes"])
        pg_default_ep = int(qm["pg_episodes"])
        q_ep_sweep = [max(10, q_default_ep // 2), q_default_ep]
        monitor_every = int(qm["monitor_every_episodes"])
        out_dir = Path(qm["output_dir"])
    else:
        seeds = [int(s) for s in cfg["seeds"]["tuning"]]
        q_default_ep = int(q_cfg["episodes"])
        pg_default_ep = int(pg_cfg["episodes"])
        q_ep_sweep = [int(e) for e in abl_cfg["q_episodes"]]
        monitor_every = int(q_cfg["monitor_every_episodes"])
        out_dir = Path("results")

    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed_rows: list[dict[str, Any]] = []

    def _run_q_ablation(
        abl_id: str,
        factor: str,
        setting_label: str,
        alpha: float | None = None,
        epsilon_decay: float | None = None,
        episodes: int | None = None,
        state_mode: str | None = None,
    ) -> None:
        use_alpha = float(q_cfg["alpha"] if alpha is None else alpha)
        use_decay = float(q_cfg["epsilon_decay"] if epsilon_decay is None else epsilon_decay)
        use_episodes = int(q_default_ep if episodes is None else episodes)
        use_mode = str(q_cfg["state_mode"] if state_mode is None else state_mode)

        for seed in seeds:
            streams = make_training_streams(seed)
            env = GridworldEnv(base_env_cfg, orig_var_cfg, dynamics_rng=streams.env_dynamics_rng)
            agent = QLearningAgent(
                seed=seed,
                alpha=use_alpha,
                gamma=float(q_cfg["gamma"]),
                epsilon_start=float(q_cfg["epsilon_start"]),
                epsilon_decay=use_decay,
                epsilon_min=float(q_cfg["epsilon_min"]),
                state_mode=use_mode,
            )
            train_res = agent.train(
                env=env,
                episodes=use_episodes,
                exploration_rng=streams.agent_exploration_rng,
                monitor_every_episodes=monitor_every,
            )
            agent.freeze()
            ev = _greedy_eval(agent, env)
            cov = train_res["coverage"]
            per_seed_rows.append(
                {
                    "ablation_id": abl_id,
                    "method": "q_learning",
                    "factor": factor,
                    "setting": setting_label,
                    "seed": seed,
                    "episodes": use_episodes,
                    "total_steps": int(train_res["total_steps"]),
                    "training_time_sec": float(train_res["training_time_sec"]),
                    "greedy_return": ev["greedy_return"],
                    "greedy_length": ev["greedy_length"],
                    "greedy_success": int(ev["greedy_success"]),
                    "active_state_coverage_pct": float(cov["active_state_coverage_pct"]),
                    "reachable_state_coverage_pct": float(cov["reachable_state_coverage_pct"]),
                    "v_start": np.nan,
                    "collected_c1": int(ev["collected_c1"]),
                    "collected_c2": int(ev["collected_c2"]),
                }
            )

    def _run_pg_ablation(
        abl_id: str,
        factor: str,
        setting_label: str,
        use_baseline: bool | None = None,
        entropy_coef: float | None = None,
        use_time_feature: bool | None = None,
    ) -> None:
        ub = bool(pg_cfg["use_baseline"] if use_baseline is None else use_baseline)
        ec = float(pg_cfg["entropy_coef"] if entropy_coef is None else entropy_coef)
        utf = bool(pg_cfg["use_time_feature"] if use_time_feature is None else use_time_feature)

        for seed in seeds:
            streams = make_training_streams(seed)
            env = GridworldEnv(base_env_cfg, orig_var_cfg, dynamics_rng=streams.env_dynamics_rng)
            agent = ReinforceAgent(
                seed=seed,
                torch_init_generator=streams.torch_init_generator,
                input_dim=int(pg_cfg["input_dim"]),
                hidden_sizes=tuple(pg_cfg["hidden_sizes"]),
                output_dim=int(pg_cfg["output_dim"]),
                policy_lr=float(pg_cfg["policy_lr"]),
                value_lr=float(pg_cfg["value_lr"]),
                batch_episodes=int(pg_cfg["batch_episodes"]),
                entropy_coef=ec,
                grad_clip_norm=float(pg_cfg["grad_clip_norm"]),
                normalize_advantages=bool(pg_cfg["normalize_advantages"]),
                use_baseline=ub,
                use_time_feature=utf,
                gamma=float(pg_cfg["gamma"]),
            )
            train_res = agent.train(
                env=env,
                episodes=pg_default_ep,
                pg_action_rng=streams.pg_action_rng,
                monitor_every_episodes=monitor_every,
            )
            agent.freeze()
            ev = _greedy_eval(agent, env)
            cov = train_res["coverage"]
            per_seed_rows.append(
                {
                    "ablation_id": abl_id,
                    "method": "reinforce",
                    "factor": factor,
                    "setting": setting_label,
                    "seed": seed,
                    "episodes": pg_default_ep,
                    "total_steps": int(train_res["total_steps"]),
                    "training_time_sec": float(train_res["training_time_sec"]),
                    "greedy_return": ev["greedy_return"],
                    "greedy_length": ev["greedy_length"],
                    "greedy_success": int(ev["greedy_success"]),
                    "active_state_coverage_pct": float(cov["active_state_coverage_pct"]),
                    "reachable_state_coverage_pct": float(cov["reachable_state_coverage_pct"]),
                    "v_start": np.nan,
                    "collected_c1": int(ev["collected_c1"]),
                    "collected_c2": int(ev["collected_c2"]),
                }
            )

    # A1: Q-Learning alpha
    for val in abl_cfg["q_alpha"]:
        _run_q_ablation("A1", "alpha", f"{val}", alpha=float(val))

    # A2: Q-Learning epsilon decay
    for val in abl_cfg["q_epsilon_decay"]:
        _run_q_ablation("A2", "epsilon_decay", f"{val}", epsilon_decay=float(val))

    # A3: Q-Learning budget vs coverage
    for val in q_ep_sweep:
        _run_q_ablation("A3", "episodes", f"{val}", episodes=int(val))

    # A4: Q-Learning state representation
    for val in abl_cfg["q_state_mode"]:
        _run_q_ablation("A4", "state_mode", str(val), state_mode=str(val))

    # A5: REINFORCE baseline
    for val in abl_cfg["pg_use_baseline"]:
        _run_pg_ablation("A5", "use_baseline", str(bool(val)), use_baseline=bool(val))

    # A6: REINFORCE entropy coef
    for val in abl_cfg["pg_entropy_coef"]:
        _run_pg_ablation("A6", "entropy_coef", f"{val}", entropy_coef=float(val))

    # A7: REINFORCE time feature
    for val in abl_cfg["pg_use_time_feature"]:
        _run_pg_ablation("A7", "use_time_feature", str(bool(val)), use_time_feature=bool(val))

    # A8: DP reward-design sensitivity (gem_bonus x step_cost)
    dp_seed = int(cfg["seeds"]["final"][0])
    for step_cost in abl_cfg["dp_step_cost"]:
        for gem_bonus in abl_cfg["dp_gem_bonus"]:
            custom_env_cfg = copy.deepcopy(base_env_cfg)
            custom_env_cfg["rewards"]["step"] = float(step_cost)
            custom_var_cfg = copy.deepcopy(orig_var_cfg)
            custom_var_cfg["gem_bonus"] = float(gem_bonus)

            streams = make_training_streams(dp_seed)
            env = GridworldEnv(custom_env_cfg, custom_var_cfg, dynamics_rng=streams.env_dynamics_rng)
            dp = DPAgent(
                seed=dp_seed,
                gamma=float(dp_cfg["gamma"]),
                planning_horizon=int(dp_cfg["planning_horizon"]),
                tie_break_tolerance=float(dp_cfg["tie_break_tolerance"]),
            )
            dp_sum = dp.plan(env, tie_break_rng=streams.tie_break_rng)
            dp.freeze()
            ev = _greedy_eval(dp, env)
            per_seed_rows.append(
                {
                    "ablation_id": "A8",
                    "method": "dp",
                    "factor": "gem_bonus_and_step_cost",
                    "setting": f"gem={gem_bonus:.2f},step={step_cost:.2f}",
                    "seed": dp_seed,
                    "episodes": 0,
                    "total_steps": int(dp_sum["backup_count"]),
                    "training_time_sec": float(dp_sum["planning_time_sec"]),
                    "greedy_return": ev["greedy_return"],
                    "greedy_length": ev["greedy_length"],
                    "greedy_success": int(ev["greedy_success"]),
                    "active_state_coverage_pct": 100.0,
                    "reachable_state_coverage_pct": 100.0,
                    "v_start": float(dp_sum["v_start"]),
                    "collected_c1": int(ev["collected_c1"]),
                    "collected_c2": int(ev["collected_c2"]),
                }
            )

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "ablation_per_seed.csv", index=False)

    grouped = (
        per_seed_df.groupby(["ablation_id", "method", "factor", "setting"], sort=False)
        .agg(
            n_runs=("seed", "count"),
            mean_return=("greedy_return", "mean"),
            sd_return=("greedy_return", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
            success_rate_pct=("greedy_success", lambda x: 100.0 * float(np.mean(x))),
            mean_length=("greedy_length", "mean"),
            mean_total_steps=("total_steps", "mean"),
            mean_training_time_sec=("training_time_sec", "mean"),
            mean_active_coverage_pct=("active_state_coverage_pct", "mean"),
            mean_reachable_coverage_pct=("reachable_state_coverage_pct", "mean"),
            v_start=("v_start", "mean"),
            c1_rate=("collected_c1", "mean"),
            c2_rate=("collected_c2", "mean"),
        )
        .reset_index()
    )
    grouped.to_csv(out_dir / "ablation_summary.csv", index=False)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablations A1-A8 on tuning seeds in Original.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--quick", action="store_true", help="Run tiny smoke-test into results_quick/")
    args = parser.parse_args()
    summary = run_ablations(args.config, quick=args.quick)
    print(f"Ablations completed ({len(summary)} settings, quick={args.quick}).")


if __name__ == "__main__":
    main()
