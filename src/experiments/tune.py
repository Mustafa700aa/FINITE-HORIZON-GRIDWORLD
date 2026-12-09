"""Pre-registered hyperparameter tuning protocol on tuning seeds only (Section 12.2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import GridworldEnv
from src.experiments.rng_utils import load_config, make_training_streams


def _greedy_eval_original(agent: Any, env: GridworldEnv, gamma: float) -> dict[str, Any]:
    obs, _ = env.reset()
    done = False
    undisc = 0.0
    disc = 0.0
    discount = 1.0
    steps = 0
    success = False
    while not done:
        action = agent.select_action(obs, deterministic=True)
        obs, reward, term, trunc, info = env.step(action)
        undisc += reward
        disc += discount * reward
        discount *= gamma
        steps += 1
        success = bool(info["success"])
        done = term or trunc
    return {
        "greedy_return": float(undisc),
        "greedy_discounted_return": float(disc),
        "greedy_length": int(steps),
        "greedy_success": bool(success),
    }


def _select_candidate(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    for cand in candidates:
        if cand["all_seeds_succeeded"]:
            return cand, True
    ranked = sorted(
        candidates,
        key=lambda c: (-c["mean_success"], -c["mean_return"], c["mean_length"], c["candidate_index"]),
    )
    return ranked[0], False


def run_tuning(
    config_path: str | Path,
    quick: bool = False,
    write_config: bool = False,
) -> dict[str, Any]:
    """Execute pre-registered Q-Learning and REINFORCE escalation on tuning seeds."""
    cfg_path = Path(config_path)
    cfg = load_config(cfg_path)
    base_env_cfg = cfg["environment"]
    orig_variant_cfg = cfg["variants"]["original"]
    q_cfg = cfg["q_learning"]
    pg_cfg = cfg["reinforce"]
    tuning_cfg = cfg["tuning"]

    if quick:
        q_mode = cfg["quick_mode"]
        tuning_seeds = [int(s) for s in q_mode["tuning_seeds"]]
        q_candidates = [{"episodes": int(q_mode["q_episodes"])}]
        pg_candidates = [
            {"episodes": int(q_mode["pg_episodes"]), "policy_lr": float(pg_cfg["policy_lr"])},
        ]
        monitor_every = int(q_mode["monitor_every_episodes"])
        out_dir = Path(q_mode["output_dir"])
    else:
        tuning_seeds = [int(s) for s in cfg["seeds"]["tuning"]]
        q_candidates = [dict(c) for c in tuning_cfg["q_learning_escalation"]]
        pg_candidates = [dict(c) for c in tuning_cfg["reinforce_escalation"]]
        monitor_every = int(q_cfg["monitor_every_episodes"])
        out_dir = Path("results")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Q-Learning escalation
    q_records: list[dict[str, Any]] = []
    for idx, cand in enumerate(q_candidates):
        episodes = int(cand["episodes"])
        seed_results = []
        for seed in tuning_seeds:
            streams = make_training_streams(seed)
            env = GridworldEnv(base_env_cfg, orig_variant_cfg, dynamics_rng=streams.env_dynamics_rng)
            agent = QLearningAgent(
                seed=seed,
                alpha=float(q_cfg["alpha"]),
                gamma=float(q_cfg["gamma"]),
                epsilon_start=float(q_cfg["epsilon_start"]),
                epsilon_decay=float(q_cfg["epsilon_decay"]),
                epsilon_min=float(q_cfg["epsilon_min"]),
                state_mode=str(q_cfg["state_mode"]),
            )
            train_res = agent.train(
                env=env,
                episodes=episodes,
                exploration_rng=streams.agent_exploration_rng,
                monitor_every_episodes=monitor_every,
            )
            agent.freeze()
            eval_res = _greedy_eval_original(agent, env, float(q_cfg["gamma"]))
            seed_results.append(
                {
                    "seed": seed,
                    "episodes": episodes,
                    "actual_steps": int(train_res["total_steps"]),
                    "training_time_sec": float(train_res["training_time_sec"]),
                    **eval_res,
                }
            )
        all_ok = all(r["greedy_success"] for r in seed_results)
        q_records.append(
            {
                "candidate_index": idx,
                "params": {"episodes": episodes},
                "all_seeds_succeeded": bool(all_ok),
                "mean_success": float(np.mean([1.0 if r["greedy_success"] else 0.0 for r in seed_results])),
                "mean_return": float(np.mean([r["greedy_return"] for r in seed_results])),
                "mean_length": float(np.mean([r["greedy_length"] for r in seed_results])),
                "seed_results": seed_results,
            }
        )
        if all_ok:
            break

    q_selected, q_target_met = _select_candidate(q_records)

    # 2. REINFORCE escalation
    pg_records: list[dict[str, Any]] = []
    for idx, cand in enumerate(pg_candidates):
        episodes = int(cand["episodes"])
        policy_lr = float(cand["policy_lr"])
        seed_results = []
        for seed in tuning_seeds:
            streams = make_training_streams(seed)
            env = GridworldEnv(base_env_cfg, orig_variant_cfg, dynamics_rng=streams.env_dynamics_rng)
            agent = ReinforceAgent(
                seed=seed,
                torch_init_generator=streams.torch_init_generator,
                input_dim=int(pg_cfg["input_dim"]),
                hidden_sizes=tuple(pg_cfg["hidden_sizes"]),
                output_dim=int(pg_cfg["output_dim"]),
                policy_lr=policy_lr,
                value_lr=float(pg_cfg["value_lr"]),
                batch_episodes=int(pg_cfg["batch_episodes"]),
                entropy_coef=float(pg_cfg["entropy_coef"]),
                grad_clip_norm=float(pg_cfg["grad_clip_norm"]),
                normalize_advantages=bool(pg_cfg["normalize_advantages"]),
                use_baseline=bool(pg_cfg["use_baseline"]),
                use_time_feature=bool(pg_cfg["use_time_feature"]),
                gamma=float(pg_cfg["gamma"]),
            )
            train_res = agent.train(
                env=env,
                episodes=episodes,
                pg_action_rng=streams.pg_action_rng,
                monitor_every_episodes=monitor_every,
            )
            agent.freeze()
            eval_res = _greedy_eval_original(agent, env, float(pg_cfg["gamma"]))
            seed_results.append(
                {
                    "seed": seed,
                    "episodes": episodes,
                    "policy_lr": policy_lr,
                    "actual_steps": int(train_res["total_steps"]),
                    "gradient_updates": int(train_res["gradient_updates"]),
                    "training_time_sec": float(train_res["training_time_sec"]),
                    **eval_res,
                }
            )
        all_ok = all(r["greedy_success"] for r in seed_results)
        pg_records.append(
            {
                "candidate_index": idx,
                "params": {"episodes": episodes, "policy_lr": policy_lr},
                "all_seeds_succeeded": bool(all_ok),
                "mean_success": float(np.mean([1.0 if r["greedy_success"] else 0.0 for r in seed_results])),
                "mean_return": float(np.mean([r["greedy_return"] for r in seed_results])),
                "mean_length": float(np.mean([r["greedy_length"] for r in seed_results])),
                "seed_results": seed_results,
            }
        )
        if all_ok:
            break

    pg_selected, pg_target_met = _select_candidate(pg_records)

    tuning_log = {
        "quick_mode": bool(quick),
        "tuning_seeds": tuning_seeds,
        "variant": "original",
        "success_criterion": tuning_cfg["success_criterion"],
        "q_learning": {
            "tuning_target_met": bool(q_target_met),
            "selected_params": q_selected["params"],
            "selected_candidate_index": int(q_selected["candidate_index"]),
            "candidates": q_records,
        },
        "reinforce": {
            "tuning_target_met": bool(pg_target_met),
            "selected_params": pg_selected["params"],
            "selected_candidate_index": int(pg_selected["candidate_index"]),
            "candidates": pg_records,
        },
    }

    log_path = out_dir / "tuning_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(tuning_log, f, indent=2)

    if write_config and not quick:
        cfg["q_learning"]["episodes"] = int(q_selected["params"]["episodes"])
        cfg["reinforce"]["episodes"] = int(pg_selected["params"]["episodes"])
        cfg["reinforce"]["policy_lr"] = float(pg_selected["params"]["policy_lr"])
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")

    return tuning_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-registered tuning on Original tuning seeds.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--quick", action="store_true", help="Run small smoke-test budgets into results_quick/")
    parser.add_argument(
        "--write-config",
        action="store_true",
        help="Write selected final tuning values back to --config (ignored in --quick).",
    )
    args = parser.parse_args()
    log = run_tuning(args.config, quick=args.quick, write_config=args.write_config)
    print(
        f"Tuning finished (quick={args.quick}). "
        f"Q target met={log['q_learning']['tuning_target_met']} -> {log['q_learning']['selected_params']}; "
        f"PG target met={log['reinforce']['tuning_target_met']} -> {log['reinforce']['selected_params']}"
    )


if __name__ == "__main__":
    main()
