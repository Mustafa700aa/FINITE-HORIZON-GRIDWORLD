"""Agent correctness, reproducibility, and SHA-256 freeze tests (M2-M4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import GridworldEnv, encode_state
from src.experiments.rng_utils import load_config, make_eval_streams, make_training_streams
from tests.reference_impl import reference_value_iteration

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.json"


@pytest.fixture(scope="module")
def full_cfg() -> dict:
    return load_config(CONFIG_PATH)


def test_dp_exactness_reference_and_rollout_parity(full_cfg: dict, tmp_path: Path) -> None:
    env_orig = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])
    streams = make_training_streams(42)

    dp = DPAgent(
        seed=42,
        gamma=full_cfg["dynamic_programming"]["gamma"],
        planning_horizon=full_cfg["dynamic_programming"]["planning_horizon"],
        tie_break_tolerance=full_cfg["dynamic_programming"]["tie_break_tolerance"],
    )
    summary = dp.plan(env_orig, tie_break_rng=streams.tie_break_rng)
    assert summary["num_sweeps"] == 50
    assert summary["backup_count"] == 20800
    assert dp.max_bellman_residual < 1e-12

    # V_0 == 0 everywhere
    assert np.all(dp.V_grid[0] == 0.0)

    # Terminal and wall cells have V_t == 0 for all t
    cfg = env_orig.config
    for cell in [cfg.goal, *cfg.walls, *cfg.hazards]:
        assert np.all(dp.V_grid[:, cell[0], cell[1], :] == 0.0)

    # Independent reference implementation parity (< 1e-9)
    raw_orig = {
        **full_cfg["environment"],
        "start_mode": full_cfg["variants"]["original"]["start_mode"],
        "transition_probs": full_cfg["variants"]["original"]["transition_probs"],
        "rewards": {**full_cfg["environment"]["rewards"], "gem_bonus": full_cfg["variants"]["original"]["gem_bonus"]},
    }
    V_ref, Q_ref = reference_value_iteration(raw_orig, gamma=0.99, horizon=50)
    assert np.max(np.abs(dp.V_grid - V_ref)) < 1e-9
    assert np.max(np.abs(dp.Q_grid - Q_ref)) < 1e-9

    # Deterministic Original rollout discounted return == V_50((0,0,0)) within 1e-9
    obs, _ = env_orig.reset()
    done = False
    disc_ret = 0.0
    discount = 1.0
    while not done:
        a = dp.select_action(obs, deterministic=True)
        obs, rew, term, trunc, info = env_orig.step(a)
        disc_ret += discount * rew
        discount *= 0.99
        done = term or trunc
    assert info["success"] is True
    assert abs(disc_ret - dp.V_grid[50, 0, 0, 0]) < 1e-9

    # Policy-vs-horizon check across h=1..50
    horizon_rows = dp.evaluate_policy_vs_horizon(env_orig)
    assert len(horizon_rows) == 50
    for row in horizon_rows:
        assert abs(row["discounted_return"] - row["v_start"]) < 1e-9

    # Querying non-decision state must raise ValueError
    with pytest.raises(ValueError, match="non-decision state"):
        dp.select_action({"state_id": encode_state(0, 0, 0, 0)})
    with pytest.raises(ValueError, match="non-decision state"):
        dp.select_action({"state_id": encode_state(5, 5, 0, 50)})

    # Freeze + save/load hash check
    dp.freeze()
    pre_hash = dp.compute_freeze_hash()
    ckpt = dp.save(tmp_path / "dp.npz")
    dp_loaded = DPAgent.load(ckpt)
    dp_loaded.freeze()
    assert dp_loaded.compute_freeze_hash() == pre_hash

    with pytest.raises(RuntimeError, match="frozen"):
        dp.plan(env_orig, tie_break_rng=streams.tie_break_rng)


def test_dp_exact_var_dynamics_eval_matches_monte_carlo(full_cfg: dict) -> None:
    env_orig = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])
    streams = make_training_streams(42)
    dp = DPAgent(seed=42)
    dp.plan(env_orig, tie_break_rng=streams.tie_break_rng)
    dp.freeze()

    env_dyn = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["var_dynamics"])
    exact = dp.exact_policy_evaluation(env_dyn)
    exact_undisc = float(exact["V_undiscounted"][50, 0, 0, 0])
    exact_succ = float(exact["P_success"][50, 0, 0, 0])

    n_mc = 2000
    rets = []
    succs = []
    for ep_idx in range(n_mc):
        eval_s = make_eval_streams(ep_idx)
        env_dyn.set_dynamics_rng(eval_s.dynamics_rng)
        obs, _ = env_dyn.reset()
        done = False
        ep_ret = 0.0
        ep_succ = False
        while not done:
            a = dp.select_action(obs, deterministic=True)
            obs, rew, term, trunc, info = env_dyn.step(a)
            ep_ret += rew
            ep_succ = bool(info["success"])
            done = term or trunc
        rets.append(ep_ret)
        succs.append(1.0 if ep_succ else 0.0)

    mc_ret = float(np.mean(rets))
    mc_ret_se = float(np.std(rets, ddof=1) / np.sqrt(n_mc))
    mc_succ = float(np.mean(succs))
    mc_succ_se = float(np.sqrt(max(exact_succ * (1.0 - exact_succ), 1e-6) / n_mc))

    assert abs(mc_ret - exact_undisc) < 4.0 * max(mc_ret_se, 0.05)
    assert abs(mc_succ - exact_succ) < 4.0 * mc_succ_se


def test_q_learning_zero_bootstrap_and_freeze(tmp_path: Path) -> None:
    td = QLearningAgent(seed=42, alpha=0.5, gamma=0.99, state_mode="augmented")
    # Put large sentinel value in next state rows to prove zero bootstrap on terminal/truncated
    s_goal_next = encode_state(5, 5, 0, 40)
    s_haz_next = encode_state(1, 2, 0, 40)
    s_trunc_next = encode_state(1, 0, 0, 0)
    td.Q[s_goal_next, :] = 999.0
    td.Q[s_haz_next, :] = 999.0
    td.Q[s_trunc_next, :] = 999.0

    s0 = encode_state(5, 4, 0, 41)
    td.update(s0, 1, 10.0, s_goal_next, terminated=True, truncated=False)
    assert td.Q[s0, 1] == pytest.approx(5.0)  # 0 + 0.5 * (10.0 + 0 - 0)

    s1 = encode_state(1, 1, 0, 41)
    td.update(s1, 1, -5.0, s_haz_next, terminated=True, truncated=False)
    assert td.Q[s1, 1] == pytest.approx(-2.5)

    s2 = encode_state(0, 0, 0, 1)
    td.update(s2, 2, -0.04, s_trunc_next, terminated=False, truncated=True)
    assert td.Q[s2, 2] == pytest.approx(-0.02)

    # Non-terminal non-truncated DOES bootstrap
    s3 = encode_state(0, 0, 0, 41)
    s_next = encode_state(0, 1, 0, 40)
    td.Q[s_next, 2] = 10.0
    td.update(s3, 1, -0.04, s_next, terminated=False, truncated=False)
    assert td.Q[s3, 1] == pytest.approx(0.5 * (-0.04 + 0.99 * 10.0))

    # Freeze and hash verification
    td.freeze()
    pre_hash = td.compute_freeze_hash()
    _ = td.select_action({"state_id": s3}, deterministic=True)
    assert td.compute_freeze_hash() == pre_hash

    ckpt = td.save(tmp_path / "td.npz")
    td_loaded = QLearningAgent.load(ckpt)
    td_loaded.freeze()
    assert td_loaded.compute_freeze_hash() == pre_hash

    with pytest.raises(RuntimeError, match="frozen"):
        td.update(s3, 1, -0.04, s_next, False, False)

    # Spatial mode table size check
    td_sp = QLearningAgent(seed=42, state_mode="spatial")
    assert td_sp.Q.shape == (144, 4)


def test_reinforce_init_reproducibility_update_and_freeze(full_cfg: dict, tmp_path: Path) -> None:
    s_a = make_training_streams(42)
    s_b = make_training_streams(42)
    s_diff = make_training_streams(101)

    pg_a = ReinforceAgent(seed=42, torch_init_generator=s_a.torch_init_generator)
    pg_b = ReinforceAgent(seed=42, torch_init_generator=s_b.torch_init_generator)
    pg_diff = ReinforceAgent(seed=101, torch_init_generator=s_diff.torch_init_generator)

    # Bitwise identical state dicts for same seed
    for k in pg_a.policy_net.state_dict():
        assert torch.equal(pg_a.policy_net.state_dict()[k], pg_b.policy_net.state_dict()[k])
    for k in pg_a.value_net.state_dict():
        assert torch.equal(pg_a.value_net.state_dict()[k], pg_b.value_net.state_dict()[k])

    # Biases must be explicitly zero
    for layer in pg_a.policy_net.linear_layers() + pg_a.value_net.linear_layers():
        assert torch.all(layer.bias == 0.0)

    # Different seeds produce distinct weights
    assert not torch.equal(pg_a.policy_net.fc1.weight, pg_diff.policy_net.fc1.weight)

    # Train tiny episode run and verify freeze & no-mutation on evaluation
    env = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])
    train_res = pg_a.train(env, episodes=10, pg_action_rng=s_a.pg_action_rng, monitor_every_episodes=5)
    assert train_res["episodes_trained"] == 10
    assert train_res["gradient_updates"] == 1

    pg_a.freeze()
    pre_hash = pg_a.compute_freeze_hash()
    obs, _ = env.reset()
    _ = pg_a.select_action(obs, deterministic=True)
    assert pg_a.compute_freeze_hash() == pre_hash

    ckpt = pg_a.save(tmp_path / "pg.pt")
    pg_loaded = ReinforceAgent.load(ckpt)
    pg_loaded.freeze()
    assert pg_loaded.compute_freeze_hash() == pre_hash

    with pytest.raises(RuntimeError, match="frozen"):
        pg_a.train(env, episodes=2, pg_action_rng=s_a.pg_action_rng)

    # Check use_baseline=False and use_time_feature=False modes work cleanly
    s_nb = make_training_streams(7)
    pg_nb = ReinforceAgent(
        seed=7,
        torch_init_generator=s_nb.torch_init_generator,
        use_baseline=False,
        use_time_feature=False,
    )
    res_nb = pg_nb.train(env, episodes=4, pg_action_rng=s_nb.pg_action_rng, monitor_every_episodes=4)
    assert res_nb["gradient_updates"] == 1
    assert pg_nb._extract_feature(obs)[17] == 0.0
