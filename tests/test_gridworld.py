"""Unit and specification tests for the 6x6 Gridworld MDP environment (M1)."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chisquare

from src.env.gridworld import (
    ACTION_DELTAS,
    GridworldEnv,
    _compute_transition_outcomes,
    collapse_outcomes,
    resolve_env_config,
)
from src.experiments.rng_utils import load_config
from tests.reference_impl import reference_transition_outcomes

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.json"


@pytest.fixture(scope="module")
def full_cfg() -> dict:
    return load_config(CONFIG_PATH)


def _bfs_distances_to_goal(env_cfg: dict) -> dict[tuple[int, int], int]:
    rows, cols = env_cfg["grid_size"]
    goal = tuple(env_cfg["goal"])
    walls = {tuple(w) for w in env_cfg["walls"]}
    hazards = {tuple(h) for h in env_cfg["hazards"]}
    blocked = walls | hazards

    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in blocked and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                queue.append((nr, nc))
    return dist


def _bfs_shortest_with_mask(env_cfg: dict, target_mask: int) -> int:
    rows, cols = env_cfg["grid_size"]
    start = tuple(env_cfg["start"])
    goal = tuple(env_cfg["goal"])
    c1 = tuple(env_cfg["gems"][0])
    c2 = tuple(env_cfg["gems"][1])
    walls = {tuple(w) for w in env_cfg["walls"]}
    hazards = {tuple(h) for h in env_cfg["hazards"]}

    init = (start[0], start[1], 0)
    dist = {init: 0}
    queue = deque([init])
    while queue:
        r, c, m = queue.popleft()
        if (r, c) == goal and m == target_mask:
            return dist[(r, c, m)]
        if (r, c) == goal or (r, c) in hazards:
            continue
        for dr, dc in ACTION_DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or (nr, nc) in walls:
                continue
            nm = m
            if (nr, nc) == c1:
                nm |= 1
            elif (nr, nc) == c2:
                nm |= 2
            nxt = (nr, nc, nm)
            if nxt not in dist:
                dist[nxt] = dist[(r, c, m)] + 1
                queue.append(nxt)
    raise AssertionError(f"Unreachable goal with target_mask={target_mask}")


def test_map_disjointness_and_counts(full_cfg: dict) -> None:
    env_cfg = full_cfg["environment"]
    rows, cols = env_cfg["grid_size"]
    assert (rows, cols) == (6, 6)

    start = tuple(env_cfg["start"])
    goal = tuple(env_cfg["goal"])
    gems = [tuple(g) for g in env_cfg["gems"]]
    walls = [tuple(w) for w in env_cfg["walls"]]
    hazards = [tuple(h) for h in env_cfg["hazards"]]

    assert len(gems) == 2
    assert len(walls) == 5
    assert len(hazards) == 4

    special = [start, goal, *gems, *walls, *hazards]
    assert len(special) == 13
    assert len(set(special)) == 13
    for r, c in special:
        assert 0 <= r < 6 and 0 <= c < 6

    env = GridworldEnv(env_cfg, full_cfg["variants"]["original"])
    assert len(env.valid_start_cells) == 24  # S + 23 ordinary floor cells
    assert len(env.non_terminal_configs) == 104  # 26 non-terminal cells * 4 masks


def test_bfs_connectivity_and_route_lengths(full_cfg: dict) -> None:
    env_cfg = full_cfg["environment"]
    env = GridworldEnv(env_cfg, full_cfg["variants"]["original"])
    dist_to_goal = _bfs_distances_to_goal(env_cfg)

    # All 27 safe cells (S + 23 floors + 2 gems + G) form a single connected component
    assert len(dist_to_goal) == 27
    assert tuple(env_cfg["start"]) in dist_to_goal

    # Every one of the 24 valid var_start cells can reach G; max distance = 11 at (0, 1)
    valid_dists = {pos: dist_to_goal[pos] for pos in env.valid_start_cells}
    assert len(valid_dists) == 24
    max_dist = max(valid_dists.values())
    assert max_dist == 11
    assert valid_dists[(0, 1)] == 11

    # Shortest-path lengths in (r, c, m) space
    assert _bfs_shortest_with_mask(env_cfg, target_mask=0) == 10
    assert _bfs_shortest_with_mask(env_cfg, target_mask=2) == 10
    assert _bfs_shortest_with_mask(env_cfg, target_mask=3) == 18


def test_wall_and_oob_collision(full_cfg: dict) -> None:
    env = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])
    obs, _ = env.reset()
    assert obs["state_id"] // 51 == 0  # (0, 0, 0)

    # Out-of-bounds Up from (0, 0)
    obs, rew, term, trunc, info = env.step(0)
    assert info["x"] == (0, 0, 0)
    assert info["t"] == 49
    assert info["event"] == "collision"
    assert rew == pytest.approx(-0.10)
    assert not term and not trunc

    # Move Right to (0, 1), then collide with wall at (0, 2)
    obs, rew, term, trunc, info = env.step(1)
    assert info["x"] == (0, 1, 0)
    assert rew == pytest.approx(-0.04)

    obs, rew, term, trunc, info = env.step(1)
    assert info["x"] == (0, 1, 0)
    assert info["t"] == 47
    assert info["event"] == "collision"
    assert rew == pytest.approx(-0.10)
    assert not term and not trunc


def test_hazard_and_goal_termination(full_cfg: dict) -> None:
    env = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])
    # Start at (1, 1), move Right into hazard (1, 2)
    env.reset(start_pos=(1, 1))
    _, rew, term, trunc, info = env.step(1)
    assert info["x"] == (1, 2, 0)
    assert info["event"] == "hazard"
    assert rew == pytest.approx(-5.00)
    assert term is True
    assert trunc is False
    assert info["success"] is False

    # Start at (5, 4), move Right into goal (5, 5)
    env.reset(start_pos=(5, 4))
    _, rew, term, trunc, info = env.step(1)
    assert info["x"] == (5, 5, 0)
    assert info["event"] == "goal"
    assert rew == pytest.approx(10.00)
    assert term is True
    assert trunc is False
    assert info["success"] is True


def test_gem_bitmask_no_duplicate_and_var_reward(full_cfg: dict) -> None:
    for variant_name, expected_gem_reward in [("original", 1.96), ("var_reward", 0.06)]:
        env = GridworldEnv(full_cfg["environment"], full_cfg["variants"][variant_name])
        env.reset(start_pos=(4, 0))
        # Step Right onto C2=(4, 1)
        _, rew, term, trunc, info = env.step(1)
        assert info["x"] == (4, 1, 2)
        assert rew == pytest.approx(expected_gem_reward)
        assert not term and not trunc

        # Step Left to (4, 0), then Right back to C2=(4, 1) -> no duplicate gem reward
        env.step(3)
        _, rew2, term2, trunc2, info2 = env.step(1)
        assert info2["x"] == (4, 1, 2)
        assert rew2 == pytest.approx(-0.04)
        assert info2["event"] == "step"
        assert not term2 and not trunc2


def test_truncation_and_terminal_priority_at_horizon_one(full_cfg: dict) -> None:
    env = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])

    # Non-terminal step at t=1 triggers truncated=True, terminated=False
    env.reset(start_pos=(0, 0), horizon=1)
    _, rew, term, trunc, info = env.step(2)  # Down to (1, 0)
    assert info["t"] == 0
    assert rew == pytest.approx(-0.04)
    assert term is False
    assert trunc is True

    # Goal at t=1 triggers terminated=True, truncated=False
    env.reset(start_pos=(5, 4), horizon=1)
    _, rew, term, trunc, info = env.step(1)
    assert info["t"] == 0
    assert rew == pytest.approx(10.00)
    assert term is True
    assert trunc is False

    # Hazard at t=1 triggers terminated=True, truncated=False
    env.reset(start_pos=(1, 1), horizon=1)
    _, rew, term, trunc, info = env.step(1)
    assert info["t"] == 0
    assert rew == pytest.approx(-5.00)
    assert term is True
    assert trunc is False


def test_probability_validation_and_kernel_no_redistribution(full_cfg: dict) -> None:
    bad_variant = {
        "transition_probs": {"intended": 0.70, "perp_1": 0.15, "perp_2": 0.10}
    }
    with pytest.raises(ValueError, match="sum to 1.0"):
        resolve_env_config(full_cfg["environment"], bad_variant)

    # Check var_dynamics at (0, 0) taking action 0 (Up):
    # Intended Up (0.70) -> OOB collision at (0, 0)
    # Perp Left (0.15) -> OOB collision at (0, 0)
    # Perp Right (0.15) -> floor (0, 1)
    dyn_cfg = resolve_env_config(full_cfg["environment"], full_cfg["variants"]["var_dynamics"])
    outcomes = _compute_transition_outcomes((0, 0, 0), 50, 0, dyn_cfg)
    assert len(outcomes) == 3
    assert abs(sum(o.prob for o in outcomes) - 1.0) <= 1e-12
    assert outcomes[0].next_x == (0, 0, 0) and outcomes[0].prob == pytest.approx(0.70)
    assert outcomes[1].next_x == (0, 0, 0) and outcomes[1].prob == pytest.approx(0.15)
    assert outcomes[2].next_x == (0, 1, 0) and outcomes[2].prob == pytest.approx(0.15)

    collapsed = collapse_outcomes(outcomes)
    assert collapsed[((0, 0, 0), False, False)][0] == pytest.approx(0.85)
    assert collapsed[((0, 0, 0), False, False)][1] == pytest.approx(-0.10)
    assert collapsed[((0, 1, 0), False, False)][0] == pytest.approx(0.15)
    assert collapsed[((0, 1, 0), False, False)][1] == pytest.approx(-0.04)


def test_step_and_model_parity_across_all_original_states(full_cfg: dict) -> None:
    orig_resolved = resolve_env_config(full_cfg["environment"], full_cfg["variants"]["original"])
    env = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])

    # Verify all 104 * 50 * 4 = 20,800 (x, t, a) combinations against independent reference_impl
    raw_orig = {
        **full_cfg["environment"],
        "start_mode": full_cfg["variants"]["original"]["start_mode"],
        "transition_probs": full_cfg["variants"]["original"]["transition_probs"],
        "rewards": {**full_cfg["environment"]["rewards"], "gem_bonus": full_cfg["variants"]["original"]["gem_bonus"]},
    }

    checked = 0
    for x in env.non_terminal_configs:
        for t in range(1, 51):
            for a in range(4):
                prod = env.get_transition_outcomes(x, t, a)
                ref = reference_transition_outcomes(x, t, a, raw_orig)
                assert len(prod) == len(ref) == 1
                p_o = prod[0]
                r_p, r_nx, r_rew, r_term, r_trunc, r_dir, r_ev = ref[0]
                assert p_o.prob == pytest.approx(r_p)
                assert p_o.next_x == r_nx
                assert p_o.reward == pytest.approx(r_rew)
                assert p_o.terminated == r_term
                assert p_o.truncated == r_trunc
                assert p_o.actual_dir == r_dir
                assert p_o.event == r_ev
                checked += 1
    assert checked == 20800

    # Also verify step() parity on sample valid start positions
    for pos in [(0, 0), (1, 3), (4, 0)]:
        for a in range(4):
            env.reset(start_pos=pos, horizon=50)
            outcomes = env.get_transition_outcomes((pos[0], pos[1], 0), 50, a)
            _, rew, term, trunc, info = env.step(a)
            o = outcomes[0]
            assert info["x"] == o.next_x
            assert rew == pytest.approx(o.reward)
            assert term == o.terminated
            assert trunc == o.truncated
            assert info["event"] == o.event
            assert info["actual_dir"] == o.actual_dir
    assert orig_resolved.is_deterministic


def test_empirical_stochastic_sampling_chi_square(full_cfg: dict) -> None:
    rng = np.random.default_rng(np.random.SeedSequence(2026))
    env = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["var_dynamics"], dynamics_rng=rng)

    # At (3, 3), action 0 (Up) can go Up->(2,3), Left->(3,2), Right->(3,4) — all distinct floor cells
    n_samples = 10000
    counts = {0: 0, 3: 0, 1: 0}
    for _ in range(n_samples):
        env.reset(start_pos=(3, 3), horizon=50)
        _, _, _, _, info = env.step(0)
        counts[info["actual_dir"]] += 1

    observed = np.array([counts[0], counts[3], counts[1]], dtype=np.float64)
    expected = np.array([0.70 * n_samples, 0.15 * n_samples, 0.15 * n_samples], dtype=np.float64)
    chi2_stat, p_val = chisquare(f_obs=observed, f_exp=expected)
    assert p_val > 1e-4, f"Unexpected stochastic mismatch: chi2={chi2_stat}, p={p_val}, obs={observed}"

    # Also verify 4-sigma binomial bounds for each outcome
    for obs_c, p_exp in zip(observed, [0.70, 0.15, 0.15]):
        sigma = np.sqrt(n_samples * p_exp * (1.0 - p_exp))
        assert abs(obs_c - n_samples * p_exp) < 4.0 * sigma
