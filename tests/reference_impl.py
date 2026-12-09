"""Independent, deliberately simple oracle implementation of Gridworld and DP.

This module MUST NOT import or call any production modules from ``src/``.
It serves exclusively as a specification oracle in unit tests.
"""

from __future__ import annotations

from typing import Any
import numpy as np

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),  # Up
    1: (0, 1),   # Right
    2: (1, 0),   # Down
    3: (0, -1),  # Left
}

PERP_PAIR: dict[int, tuple[int, int]] = {
    0: (3, 1),  # Up -> Left, Right
    1: (0, 2),  # Right -> Up, Down
    2: (3, 1),  # Down -> Left, Right
    3: (0, 2),  # Left -> Up, Down
}


def reference_transition_outcomes(
    x: tuple[int, int, int],
    t: int,
    action: int,
    resolved_env_cfg: dict[str, Any],
) -> list[tuple[float, tuple[int, int, int], float, bool, bool, int, str]]:
    """Independent transition-outcome computation from raw config dict.

    Returns list of tuples:
      (prob, next_x, reward, terminated, truncated, actual_dir, event)
    """
    r, c, m = x
    rows, cols = resolved_env_cfg["grid_size"]
    max_steps = int(resolved_env_cfg["max_steps"])
    if not (1 <= t <= max_steps):
        raise ValueError(f"Remaining horizon t={t} outside [1, {max_steps}].")

    goal = tuple(resolved_env_cfg["goal"])
    walls = {tuple(w) for w in resolved_env_cfg["walls"]}
    hazards = {tuple(h) for h in resolved_env_cfg["hazards"]}
    c1 = tuple(resolved_env_cfg["gems"][0])
    c2 = tuple(resolved_env_cfg["gems"][1])

    if (r, c) == goal or (r, c) in hazards or (r, c) in walls:
        raise ValueError(f"Invalid decision cell {(r, c)}.")

    tp = resolved_env_cfg["transition_probs"]
    p_int = float(tp["intended"])
    p_p1 = float(tp["perp_1"])
    p_p2 = float(tp["perp_2"])

    if p_p1 == 0.0 and p_p2 == 0.0:
        action_dist = [(p_int, action)]
    else:
        a_p1, a_p2 = PERP_PAIR[action]
        action_dist = [(p_int, action), (p_p1, a_p1), (p_p2, a_p2)]

    rewards = resolved_env_cfg["rewards"]
    r_step = float(rewards["step"])
    r_coll = float(rewards["collision"])
    r_gem = float(rewards["gem_bonus"])
    r_goal = float(rewards["goal"])
    r_haz = float(rewards["hazard"])

    t_next = t - 1
    outcomes: list[tuple[float, tuple[int, int, int], float, bool, bool, int, str]] = []

    for prob, actual_dir in action_dist:
        dr, dc = ACTION_DELTAS[actual_dir]
        rc, cc = r + dr, c + dc

        if rc < 0 or rc >= rows or cc < 0 or cc >= cols or (rc, cc) in walls:
            next_x = (r, c, m)
            rew = r_coll
            term = False
            event = "collision"
        elif (rc, cc) == goal:
            next_x = (rc, cc, m)
            rew = r_goal
            term = True
            event = "goal"
        elif (rc, cc) in hazards:
            next_x = (rc, cc, m)
            rew = r_haz
            term = True
            event = "hazard"
        elif (rc, cc) == c1 and (m & 1) == 0:
            next_x = (rc, cc, m | 1)
            rew = r_gem + r_step
            term = False
            event = "gem_c1"
        elif (rc, cc) == c2 and (m & 2) == 0:
            next_x = (rc, cc, m | 2)
            rew = r_gem + r_step
            term = False
            event = "gem_c2"
        else:
            next_x = (rc, cc, m)
            rew = r_step
            term = False
            event = "step"

        trunc = (not term) and (t_next == 0)
        outcomes.append((prob, next_x, rew, term, trunc, actual_dir, event))

    return outcomes


def reference_step(
    x: tuple[int, int, int],
    t: int,
    action: int,
    resolved_env_cfg: dict[str, Any],
    rng: np.random.Generator | None = None,
) -> tuple[tuple[int, int, int], int, float, bool, bool, int, str]:
    """Independent step oracle matching Section 2.3 pseudocode."""
    outcomes = reference_transition_outcomes(x, t, action, resolved_env_cfg)
    if len(outcomes) == 1:
        _, next_x, rew, term, trunc, actual_dir, event = outcomes[0]
        return next_x, t - 1, rew, term, trunc, actual_dir, event

    if rng is None:
        raise ValueError("Stochastic step requires an explicit RNG.")
    u = float(rng.random())
    cum = 0.0
    chosen = outcomes[-1]
    for o in outcomes:
        cum += o[0]
        if u < cum:
            chosen = o
            break
    _, next_x, rew, term, trunc, actual_dir, event = chosen
    return next_x, t - 1, rew, term, trunc, actual_dir, event


def reference_value_iteration(
    resolved_env_cfg: dict[str, Any],
    gamma: float = 0.99,
    horizon: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Deliberately simple backward-induction oracle returning (V, Q).

    V has shape (horizon + 1, 6, 6, 4); Q has shape (horizon + 1, 6, 6, 4, 4).
    """
    rows, cols = resolved_env_cfg["grid_size"]
    goal = tuple(resolved_env_cfg["goal"])
    walls = {tuple(w) for w in resolved_env_cfg["walls"]}
    hazards = {tuple(h) for h in resolved_env_cfg["hazards"]}

    V = np.zeros((horizon + 1, rows, cols, 4), dtype=np.float64)
    Q = np.zeros((horizon + 1, rows, cols, 4, 4), dtype=np.float64)

    for t in range(1, horizon + 1):
        for r in range(rows):
            for c in range(cols):
                if (r, c) in walls or (r, c) == goal or (r, c) in hazards:
                    continue
                for m in range(4):
                    best_q = -np.inf
                    for a in range(4):
                        outcomes = reference_transition_outcomes((r, c, m), t, a, resolved_env_cfg)
                        q_val = 0.0
                        for prob, (nr, nc, nm), rew, term, trunc, _, _ in outcomes:
                            d = 1.0 if (term or trunc) else 0.0
                            q_val += prob * (rew + gamma * (1.0 - d) * V[t - 1, nr, nc, nm])
                        Q[t, r, c, m, a] = q_val
                        if q_val > best_q:
                            best_q = q_val
                    V[t, r, c, m] = best_q

    return V, Q
