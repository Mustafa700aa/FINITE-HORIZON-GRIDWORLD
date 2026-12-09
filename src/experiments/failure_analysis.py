"""Failure and robustness-degradation trace extraction and exact replay verification (Section 15)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import ACTION_NAMES, GridworldEnv, decode_state
from src.experiments.rng_utils import load_config, make_eval_streams

CONDITIONS_ORDER = ["original", "var_start", "var_dynamics", "var_reward"]
METHODS_ORDER = ["dp", "q_learning", "reinforce"]


def _load_frozen_agent(method: str, seed: int, ckpt_dir: Path) -> Any:
    if method == "dp":
        agent = DPAgent.load(ckpt_dir / f"dp_seed_{seed}.npz")
    elif method == "q_learning":
        agent = QLearningAgent.load(ckpt_dir / f"td_seed_{seed}.npz")
    elif method == "reinforce":
        agent = ReinforceAgent.load(ckpt_dir / f"pg_seed_{seed}.pt")
    else:
        raise ValueError(f"Unknown method: {method!r}")
    agent.freeze()
    return agent


def _replay_and_verify_trace(
    agent: Any,
    cfg: dict[str, Any],
    condition: str,
    episode_idx: int,
    archived_steps_df: pd.DataFrame,
    start_pos_override: tuple[int, int] | None = None,
    dynamics_seed_override: int | None = None,
) -> list[dict[str, Any]]:
    """Replay episode from checkpoint + eval RNG and assert exact step-by-step parity."""
    eval_cfg = cfg["evaluation"]
    start_seed_base = int(eval_cfg["eval_scenario_seeds"]["start_seed_base"])
    dynamics_seed_base = (
        int(dynamics_seed_override)
        if dynamics_seed_override is not None
        else int(eval_cfg["eval_scenario_seeds"]["dynamics_seed_base"])
    )
    streams = make_eval_streams(
        episode_idx,
        start_seed_base=start_seed_base,
        dynamics_seed_base=dynamics_seed_base,
    )
    env = GridworldEnv(cfg["environment"], cfg["variants"][condition], dynamics_rng=streams.dynamics_rng)
    obs, _ = env.reset(start_pos=start_pos_override, start_rng=streams.start_rng)

    replayed: list[dict[str, Any]] = []
    done = False
    step_idx = 0
    while not done:
        sid_before = int(obs["state_id"])
        r_b, c_b, m_b, t_b = decode_state(sid_before)
        visited = bool(agent.is_state_visited(sid_before))
        action = agent.select_action(obs, deterministic=True)
        next_obs, reward, term, trunc, info = env.step(action)
        next_sid = int(next_obs["state_id"])
        nr, nc, nm, nt = decode_state(next_sid)
        replayed.append(
            {
                "step_idx": int(step_idx),
                "state_id_before": sid_before,
                "state_before": [r_b, c_b, m_b, t_b],
                "training_visited": visited,
                "action": int(action),
                "action_name": ACTION_NAMES[int(action)],
                "actual_dir": int(info["actual_dir"]),
                "actual_dir_name": ACTION_NAMES[int(info["actual_dir"])],
                "next_state_id": next_sid,
                "next_state": [nr, nc, nm, nt],
                "reward": float(reward),
                "remaining_steps": int(nt),
                "event": str(info["event"]),
                "terminated": bool(term),
                "truncated": bool(trunc),
            }
        )
        obs = next_obs
        step_idx += 1
        done = term or trunc

    # Assert exact parity with archived eval_steps.csv rows
    arch = archived_steps_df.sort_values("step_idx").reset_index(drop=True)
    if len(arch) != len(replayed):
        raise AssertionError(
            f"Replay length mismatch for ({condition}, ep={episode_idx}): "
            f"archived={len(arch)} vs replayed={len(replayed)}"
        )
    for idx, rep in enumerate(replayed):
        row = arch.iloc[idx]
        assert int(row["step_idx"]) == rep["step_idx"]
        assert int(row["state_id_before"]) == rep["state_id_before"]
        assert int(row["action"]) == rep["action"]
        assert int(row["actual_dir"]) == rep["actual_dir"]
        assert int(row["next_state_id"]) == rep["next_state_id"]
        assert abs(float(row["reward"]) - rep["reward"]) < 1e-6
        assert int(row["remaining_steps"]) == rep["remaining_steps"]
        assert str(row["event"]) == rep["event"]

    return replayed


def _classify_and_explain(
    ep_row: pd.Series,
    trace: list[dict[str, Any]],
    paired_orig_row: pd.Series | None,
) -> tuple[str, str, str]:
    condition = str(ep_row["condition"])
    method = str(ep_row["method"])
    seed = int(ep_row["seed"])
    outcome = str(ep_row["outcome"])
    undisc = float(ep_row["undiscounted_return"])
    length = int(ep_row["length"])
    init_pos = (int(ep_row["init_r"]), int(ep_row["init_c"]))

    if outcome == "hazard":
        final_task_outcome = "hazard_termination"
    elif outcome == "timeout":
        final_task_outcome = "timeout_truncation"
    else:
        final_task_outcome = "goal_success"

    n_unseen = sum(1 for st in trace if not st["training_visited"])
    slip_steps = [st for st in trace if st["actual_dir"] != st["action"]]
    collision_steps = [st for st in trace if st["event"] == "collision"]
    hazard_step = next((st for st in trace if st["event"] == "hazard"), None)

    orig_ret = float(paired_orig_row["undiscounted_return"]) if paired_orig_row is not None else None
    orig_len = int(paired_orig_row["length"]) if paired_orig_row is not None else None
    orig_c1 = int(paired_orig_row["gem_c1_collected"]) if paired_orig_row is not None else None

    if condition == "var_reward" and final_task_outcome == "goal_success":
        label = "reward_shift_sensitivity"
        c1_collected = bool(int(ep_row["gem_c1_collected"]))
        delta_ret = undisc - orig_ret if orig_ret is not None else 0.0
        explanation = (
            f"Frozen {method} (seed={seed}) executed its identical Original trajectory under var_reward "
            f"(length={length}, C1 collected={c1_collected}, C2 collected={bool(int(ep_row['gem_c2_collected']))}). "
            f"Because gem_bonus dropped from +2.00 to +0.10 (net +0.06 first pickup) without replanning, "
            f"undiscounted return fell from {orig_ret:.2f} to {undisc:.2f} (delta={delta_ret:+.2f}); "
            f"{'the 8-step C1 detour yields +0.06 while costing extra steps compared to the direct 10-step/C2 route (9.74).' if c1_collected else 'paired Original baseline comparison shows direct sensitivity to reduced collectible bonus.'}"
        )
    elif condition == "var_dynamics" and slip_steps:
        label = "stochastic_transition"
        first_slip = slip_steps[0]
        if hazard_step is not None:
            explanation = (
                f"Frozen {method} (seed={seed}) slipped {len(slip_steps)} time(s) under var_dynamics "
                f"(first slip at step {first_slip['step_idx']} from {tuple(first_slip['state_before'][:2])}: "
                f"intended {first_slip['action_name']} -> actual {first_slip['actual_dir_name']}), "
                f"terminating in hazard cell {tuple(hazard_step['next_state'][:2])} at step {hazard_step['step_idx']} "
                f"with reward {hazard_step['reward']:.2f} (episode return {undisc:.2f})."
            )
        else:
            explanation = (
                f"Frozen {method} (seed={seed}) experienced {len(slip_steps)} stochastic slip(s) and {len(collision_steps)} "
                f"collision(s) under var_dynamics, ending in {final_task_outcome} at step {length} "
                f"with return {undisc:.2f}"
                + (f" vs paired Original return {orig_ret:.2f} (len={orig_len})." if orig_ret is not None else ".")
            )
    elif condition == "var_start" and n_unseen > 0:
        label = "unseen_state_generalization"
        explanation = (
            f"Frozen {method} (seed={seed}) started at {init_pos} (start_visited={bool(int(ep_row['start_state_visited']))}) "
            f"and encountered {n_unseen}/{len(trace)} training-unseen states. "
            f"It incurred {len(collision_steps)} wall/OOB collision(s) and finished with {final_task_outcome} "
            f"in {length} steps (return={undisc:.2f}"
            + (f", paired Original={orig_ret:.2f}" if orig_ret is not None else "")
            + ")."
        )
    elif hazard_step is not None:
        label = "hazard_collision"
        explanation = (
            f"Frozen {method} (seed={seed}) in {condition} collided with hazard {tuple(hazard_step['next_state'][:2])} "
            f"at step {hazard_step['step_idx']} (total return {undisc:.2f})."
        )
    else:
        label = "time_limit"
        explanation = (
            f"Frozen {method} (seed={seed}) in {condition} from {init_pos} exhausted the 50-step horizon "
            f"(collisions={len(collision_steps)}, unseen_steps={n_unseen}, return={undisc:.2f})."
        )

    return final_task_outcome, label, explanation


def _run_supplementary_diagnostics(
    cfg: dict[str, Any],
    ckpt_dir: Path,
    supp_dir: Path,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """Run strictly frozen supplementary checks if primary eval yielded < 2 cases."""
    supp_dir.mkdir(parents=True, exist_ok=True)
    env_start = GridworldEnv(cfg["environment"], cfg["variants"]["var_start"])
    supplementary_cases: list[dict[str, Any]] = []

    for method in METHODS_ORDER:
        for seed in seeds:
            agent = _load_frozen_agent(method, seed, ckpt_dir)
            for pos in env_start.valid_start_cells:
                obs, _ = env_start.reset(start_pos=pos)
                done = False
                trace: list[dict[str, Any]] = []
                step_idx = 0
                undisc = 0.0
                outcome = "timeout"
                while not done:
                    sid_b = int(obs["state_id"])
                    rb, cb, mb, tb = decode_state(sid_b)
                    vis = bool(agent.is_state_visited(sid_b))
                    a = agent.select_action(obs, deterministic=True)
                    nobs, rew, term, trunc, info = env_start.step(a)
                    nsid = int(nobs["state_id"])
                    nr, nc, nm, nt = decode_state(nsid)
                    trace.append(
                        {
                            "step_idx": step_idx,
                            "state_id_before": sid_b,
                            "state_before": [rb, cb, mb, tb],
                            "training_visited": vis,
                            "action": int(a),
                            "action_name": ACTION_NAMES[int(a)],
                            "actual_dir": int(info["actual_dir"]),
                            "actual_dir_name": ACTION_NAMES[int(info["actual_dir"])],
                            "next_state_id": nsid,
                            "next_state": [nr, nc, nm, nt],
                            "reward": float(rew),
                            "remaining_steps": int(nt),
                            "event": str(info["event"]),
                            "terminated": bool(term),
                            "truncated": bool(trunc),
                        }
                    )
                    undisc += rew
                    obs = nobs
                    step_idx += 1
                    if term:
                        outcome = "goal" if info["success"] else "hazard"
                        done = True
                    elif trunc:
                        outcome = "timeout"
                        done = True
                if outcome != "goal":
                    supplementary_cases.append(
                        {
                            "source": "supplementary_var_start_all_cells",
                            "method": method,
                            "seed": seed,
                            "condition": "var_start",
                            "start_pos": list(pos),
                            "final_task_outcome": "hazard_termination" if outcome == "hazard" else "timeout_truncation",
                            "analysis_label": "unseen_state_generalization" if any(not s["training_visited"] for s in trace) else "time_limit",
                            "undiscounted_return": float(undisc),
                            "length": int(step_idx),
                            "trace": trace,
                        }
                    )
                    break

    with open(supp_dir / "supplementary_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(supplementary_cases, f, indent=2)
    return supplementary_cases


def run_failure_analysis(
    results_csv: str | Path,
    steps_csv: str | Path,
    config_path: str | Path = "configs/experiment_config.json",
    checkpoints_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Deterministically select, replay-verify, and explain failure & degradation cases."""
    cfg = load_config(config_path)
    results_path = Path(results_csv)
    steps_path = Path(steps_csv)

    if checkpoints_dir is not None:
        ckpt_dir = Path(checkpoints_dir)
    elif quick or "results_quick" in str(results_path):
        ckpt_dir = Path(cfg["quick_mode"]["checkpoints_dir"])
    else:
        ckpt_dir = Path("checkpoints")

    if output_path is not None:
        out_file = Path(output_path)
    else:
        out_file = results_path.parent / "failures.json"

    ep_df = pd.read_csv(results_path)
    steps_df = pd.read_csv(steps_path)

    cond_rank = {c: i for i, c in enumerate(CONDITIONS_ORDER)}
    meth_rank = {m: i for i, m in enumerate(METHODS_ORDER)}
    ep_df["_cond_ord"] = ep_df["condition"].map(cond_rank)
    ep_df["_meth_ord"] = ep_df["method"].map(meth_rank)
    ep_df = ep_df.sort_values(["_cond_ord", "_meth_ord", "seed", "episode_idx"]).reset_index(drop=True)

    selected_candidates: list[tuple[str, pd.Series, pd.Series | None]] = []

    # 1. First failure (hazard or timeout) per (condition, method)
    for cond in CONDITIONS_ORDER:
        for meth in METHODS_ORDER:
            sub = ep_df[(ep_df["condition"] == cond) & (ep_df["method"] == meth) & (ep_df["success"] == 0)]
            if not sub.empty:
                row = sub.iloc[0]
                orig_match = ep_df[
                    (ep_df["condition"] == "original")
                    & (ep_df["method"] == meth)
                    & (ep_df["seed"] == row["seed"])
                    & (ep_df["episode_idx"] == row["episode_idx"])
                ]
                orig_row = orig_match.iloc[0] if not orig_match.empty else None
                selected_candidates.append(("task_failure", row, orig_row))

    # 2. First clear robustness-degradation case per (variant condition, method) where episode succeeded
    for cond in ["var_reward", "var_dynamics", "var_start"]:
        for meth in METHODS_ORDER:
            sub = ep_df[(ep_df["condition"] == cond) & (ep_df["method"] == meth) & (ep_df["success"] == 1)]
            if sub.empty:
                continue
            orig_sub = ep_df[
                (ep_df["condition"] == "original") & (ep_df["method"] == meth)
            ].set_index(["seed", "episode_idx"])
            best_row = None
            best_orig = None
            worst_delta = 0.0
            for _, row in sub.iterrows():
                key = (int(row["seed"]), int(row["episode_idx"]))
                if key not in orig_sub.index:
                    continue
                o_row = orig_sub.loc[key]
                delta = float(row["undiscounted_return"]) - float(o_row["undiscounted_return"])
                if cond == "var_reward" and delta < -0.5:
                    best_row = row
                    best_orig = o_row
                    break
                if delta < worst_delta - 0.5:
                    worst_delta = delta
                    best_row = row
                    best_orig = o_row
            if best_row is not None:
                selected_candidates.append(("robustness_degradation", best_row, best_orig))

    # Deduplicate by (method, seed, condition, episode_idx) while keeping order
    seen_keys: set[tuple[str, int, str, int]] = set()
    cases: list[dict[str, Any]] = []

    for case_kind, row, orig_row in selected_candidates:
        meth = str(row["method"])
        seed = int(row["seed"])
        cond = str(row["condition"])
        ep_idx = int(row["episode_idx"])
        key = (meth, seed, cond, ep_idx)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        arch_steps = steps_df[
            (steps_df["method"] == meth)
            & (steps_df["seed"] == seed)
            & (steps_df["condition"] == cond)
            & (steps_df["episode_idx"] == ep_idx)
        ]
        agent = _load_frozen_agent(meth, seed, ckpt_dir)
        trace = _replay_and_verify_trace(agent, cfg, cond, ep_idx, arch_steps)
        final_outcome, label, explanation = _classify_and_explain(row, trace, orig_row)

        cases.append(
            {
                "case_index": len(cases) + 1,
                "case_kind": case_kind,
                "method": meth,
                "seed": seed,
                "condition": cond,
                "episode_idx": ep_idx,
                "initial_state": [
                    int(row["init_r"]),
                    int(row["init_c"]),
                    int(row["init_m"]),
                    int(row["init_t"]),
                ],
                "start_state_visited": bool(int(row["start_state_visited"])),
                "undiscounted_return": float(row["undiscounted_return"]),
                "paired_original_return": float(orig_row["undiscounted_return"]) if orig_row is not None else None,
                "length": int(row["length"]),
                "final_task_outcome": final_outcome,
                "analysis_label": label,
                "replay_verified": True,
                "root_cause_explanation": explanation,
                "trace": trace,
            }
        )

    supp_cases: list[dict[str, Any]] = []
    min_cases = int(cfg["failure_analysis"]["minimum_cases"])
    if len(cases) < min_cases and bool(cfg["failure_analysis"]["supplementary_diagnostics_if_needed"]):
        supp_dir = (
            Path(cfg["quick_mode"]["output_dir"]) / "failure_diagnostics"
            if quick
            else Path(cfg["failure_analysis"]["supplementary_results_dir"])
        )
        seeds_used = sorted(int(s) for s in ep_df["seed"].unique())
        supp_cases = _run_supplementary_diagnostics(cfg, ckpt_dir, supp_dir, seeds_used)

    payload = {
        "n_primary_cases": len(cases),
        "n_supplementary_cases": len(supp_cases),
        "minimum_cases_target": min_cases,
        "all_replays_verified": all(c["replay_verified"] for c in cases),
        "cases": cases,
        "supplementary_cases_summary": [
            {k: v for k, v in sc.items() if k != "trace"} for sc in supp_cases
        ],
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and verify failure and degradation traces.")
    parser.add_argument("--results", type=str, default="results/eval_episodes.csv")
    parser.add_argument("--steps", type=str, default="results/eval_steps.csv")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--checkpoints-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    payload = run_failure_analysis(
        results_csv=args.results,
        steps_csv=args.steps,
        config_path=args.config,
        checkpoints_dir=args.checkpoints_dir,
        output_path=args.out,
        quick=args.quick,
    )
    print(
        f"Failure analysis completed: {payload['n_primary_cases']} primary cases "
        f"(all_replays_verified={payload['all_replays_verified']})."
    )


if __name__ == "__main__":
    main()
