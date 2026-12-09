"""Exact finite-horizon 6x6 Gridworld MDP environment and transition kernel.

Implements the canonical environment configuration resolution, bijective state
encoding, 18-D feature representation, unified transition kernel used by both
step() and get_transition_outcomes(), and forward reachability helpers.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

ACTION_NAMES: dict[int, str] = {
    0: "Up",
    1: "Right",
    2: "Down",
    3: "Left",
}

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}

# Fixed perpendicular pairing per Section 3.3:
# Up -> (Left, Right), Down -> (Left, Right), Left -> (Up, Down), Right -> (Up, Down)
PERP_PAIR: dict[int, tuple[int, int]] = {
    0: (3, 1),
    1: (0, 2),
    2: (3, 1),
    3: (0, 2),
}

ALLOWED_VARIANT_KEYS = frozenset({"start_mode", "transition_probs", "gem_bonus"})


@dataclass(frozen=True)
class TransitionOutcome:
    """Single uncollapsed transition outcome from (x, t, action)."""

    prob: float
    next_x: tuple[int, int, int]
    reward: float
    terminated: bool
    truncated: bool
    actual_dir: int
    event: str


@dataclass(frozen=True)
class ResolvedEnvConfig:
    """Immutable validated environment configuration after merging one variant."""

    rows: int
    cols: int
    max_steps: int
    start: tuple[int, int]
    goal: tuple[int, int]
    gems: tuple[tuple[int, int], tuple[int, int]]
    walls: frozenset[tuple[int, int]]
    hazards: frozenset[tuple[int, int]]
    start_mode: str
    prob_intended: float
    prob_perp_1: float
    prob_perp_2: float
    reward_step: float
    reward_collision: float
    reward_gem_bonus: float
    reward_goal: float
    reward_hazard: float

    @property
    def is_deterministic(self) -> bool:
        return self.prob_perp_1 == 0.0 and self.prob_perp_2 == 0.0

    @property
    def valid_start_cells(self) -> tuple[tuple[int, int], ...]:
        """Sorted 24 valid start cells: {Start} union ordinary floor cells."""
        excluded = {self.goal, *self.gems, *self.walls, *self.hazards}
        return tuple(
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in excluded
        )

    @property
    def non_terminal_cells(self) -> tuple[tuple[int, int], ...]:
        """Sorted 26 traversable non-terminal cells: {S, floors, C1, C2}."""
        blocked_or_terminal = {self.goal, *self.walls, *self.hazards}
        return tuple(
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in blocked_or_terminal
        )

    @property
    def non_terminal_configs(self) -> tuple[tuple[int, int, int], ...]:
        """Sorted 104 decision configurations (r, c, m)."""
        return tuple(
            (r, c, m)
            for (r, c) in self.non_terminal_cells
            for m in range(4)
        )


def _validate_coord(coord: Any, rows: int, cols: int, label: str) -> tuple[int, int]:
    if not isinstance(coord, (list, tuple)) or len(coord) != 2:
        raise ValueError(f"Coordinate for {label} must be a 2-element sequence, got {coord!r}.")
    r, c = int(coord[0]), int(coord[1])
    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError(f"Coordinate {label}={(r, c)} is out of bounds for {(rows, cols)}.")
    return (r, c)


def resolve_env_config(
    base_env_cfg: dict[str, Any],
    variant_cfg: dict[str, Any] | None = None,
) -> ResolvedEnvConfig:
    """Deep-copy base_env_cfg, apply allowed variant overrides, and validate once."""
    merged = copy.deepcopy(base_env_cfg)
    if variant_cfg:
        unknown_keys = set(variant_cfg.keys()) - ALLOWED_VARIANT_KEYS
        if unknown_keys:
            raise ValueError(f"Unsupported variant override keys: {sorted(unknown_keys)}")
        if "start_mode" in variant_cfg:
            merged["start_mode"] = variant_cfg["start_mode"]
        if "transition_probs" in variant_cfg:
            merged["transition_probs"] = copy.deepcopy(variant_cfg["transition_probs"])
        if "gem_bonus" in variant_cfg:
            merged["rewards"]["gem_bonus"] = float(variant_cfg["gem_bonus"])

    grid_size = merged["grid_size"]
    if len(grid_size) != 2:
        raise ValueError(f"grid_size must have 2 elements, got {grid_size!r}.")
    rows, cols = int(grid_size[0]), int(grid_size[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"grid_size must be positive, got {(rows, cols)}.")

    max_steps = int(merged["max_steps"])
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")

    start = _validate_coord(merged["start"], rows, cols, "start")
    goal = _validate_coord(merged["goal"], rows, cols, "goal")

    gems_raw = merged["gems"]
    if len(gems_raw) != 2:
        raise ValueError(f"Expected exactly 2 collectibles, got {len(gems_raw)}.")
    c1 = _validate_coord(gems_raw[0], rows, cols, "gems[0]")
    c2 = _validate_coord(gems_raw[1], rows, cols, "gems[1]")

    walls_list = [_validate_coord(w, rows, cols, f"walls[{i}]") for i, w in enumerate(merged["walls"])]
    hazards_list = [_validate_coord(h, rows, cols, f"hazards[{i}]") for i, h in enumerate(merged["hazards"])]

    all_special = [start, goal, c1, c2, *walls_list, *hazards_list]
    if len(set(all_special)) != len(all_special):
        raise ValueError("Grid entities (start, goal, gems, walls, hazards) must be pairwise disjoint.")

    start_mode = str(merged["start_mode"])
    if start_mode not in {"fixed", "uniform"}:
        raise ValueError(f"Invalid start_mode: {start_mode!r}.")

    tp = merged["transition_probs"]
    p_int = float(tp["intended"])
    p_p1 = float(tp["perp_1"])
    p_p2 = float(tp["perp_2"])
    if p_int < 0.0 or p_p1 < 0.0 or p_p2 < 0.0:
        raise ValueError(f"Transition probabilities must be non-negative, got {(p_int, p_p1, p_p2)}.")
    if abs((p_int + p_p1 + p_p2) - 1.0) > 1e-12:
        raise ValueError(f"Transition probabilities must sum to 1.0 within 1e-12, got {p_int + p_p1 + p_p2}.")

    rew = merged["rewards"]
    return ResolvedEnvConfig(
        rows=rows,
        cols=cols,
        max_steps=max_steps,
        start=start,
        goal=goal,
        gems=(c1, c2),
        walls=frozenset(walls_list),
        hazards=frozenset(hazards_list),
        start_mode=start_mode,
        prob_intended=p_int,
        prob_perp_1=p_p1,
        prob_perp_2=p_p2,
        reward_step=float(rew["step"]),
        reward_collision=float(rew["collision"]),
        reward_gem_bonus=float(rew["gem_bonus"]),
        reward_goal=float(rew["goal"]),
        reward_hazard=float(rew["hazard"]),
    )


def encode_state(
    r: int,
    c: int,
    m: int,
    t: int,
    rows: int = 6,
    cols: int = 6,
    max_steps: int = 50,
) -> int:
    """Bijectively map (r, c, m, t) -> state_id in {0, ..., 7343}."""
    if not (0 <= r < rows and 0 <= c < cols and 0 <= m < 4 and 0 <= t <= max_steps):
        raise ValueError(f"State {(r, c, m, t)} out of valid encoding range.")
    time_slots = max_steps + 1
    return ((r * cols + c) * 4 + m) * time_slots + t


def decode_state(
    state_id: int,
    rows: int = 6,
    cols: int = 6,
    max_steps: int = 50,
) -> tuple[int, int, int, int]:
    """Inverse bijection of encode_state: state_id -> (r, c, m, t)."""
    time_slots = max_steps + 1
    total_states = rows * cols * 4 * time_slots
    if not (0 <= state_id < total_states):
        raise ValueError(f"state_id={state_id} out of range [0, {total_states - 1}].")
    t = state_id % time_slots
    q1 = state_id // time_slots
    m = q1 % 4
    q2 = q1 // 4
    r = q2 // cols
    c = q2 % cols
    return (r, c, m, t)


def compute_feature_vector(
    r: int,
    c: int,
    m: int,
    t: int,
    cfg: ResolvedEnvConfig,
) -> np.ndarray:
    """Compute fixed 18-D float32 feature vector phi(r, c, m, t) per Section 4.3."""
    row_denom = float(cfg.rows - 1)
    col_denom = float(cfg.cols - 1)
    c1, c2 = cfg.gems
    goal_r, goal_c = cfg.goal

    # Nearest remaining gem delta (Manhattan distance, tie-break C1 first)
    if m == 3:
        gem_dr = 0.0
        gem_dc = 0.0
        any_gem = 0.0
    else:
        any_gem = 1.0
        rem: list[tuple[int, int, tuple[int, int]]] = []
        if (m & 1) == 0:
            d1 = abs(c1[0] - r) + abs(c1[1] - c)
            rem.append((d1, 0, c1))
        if (m & 2) == 0:
            d2 = abs(c2[0] - r) + abs(c2[1] - c)
            rem.append((d2, 1, c2))
        _, _, target_gem = min(rem)
        gem_dr = (target_gem[0] - r) / row_denom
        gem_dc = (target_gem[1] - c) / col_denom

    feats = np.empty(18, dtype=np.float32)
    feats[0] = r / row_denom
    feats[1] = c / col_denom
    feats[2] = 1.0 if (m & 1) else 0.0
    feats[3] = 1.0 if (m & 2) else 0.0
    feats[4] = (goal_r - r) / row_denom
    feats[5] = (goal_c - c) / col_denom
    feats[6] = gem_dr
    feats[7] = gem_dc
    feats[8] = any_gem

    for idx in range(4):
        dr, dc = ACTION_DELTAS[idx]
        nr, nc = r + dr, c + dc
        oob_or_wall = (
            nr < 0 or nr >= cfg.rows or nc < 0 or nc >= cfg.cols or (nr, nc) in cfg.walls
        )
        feats[9 + idx] = 1.0 if oob_or_wall else 0.0
        in_bounds_hazard = (0 <= nr < cfg.rows and 0 <= nc < cfg.cols and (nr, nc) in cfg.hazards)
        feats[13 + idx] = 1.0 if in_bounds_hazard else 0.0

    feats[17] = t / float(cfg.max_steps)
    return feats


def _compute_transition_outcomes(
    x: tuple[int, int, int],
    t: int,
    action: int,
    cfg: ResolvedEnvConfig,
) -> list[TransitionOutcome]:
    """Pure transition kernel shared by step() and get_transition_outcomes()."""
    if isinstance(action, bool) or not isinstance(action, (int, np.integer)) or int(action) not in ACTION_DELTAS:
        raise ValueError(f"Invalid action {action!r}; must be integer in {{0, 1, 2, 3}}.")
    action = int(action)
    if not (1 <= t <= cfg.max_steps):
        raise ValueError(f"Remaining horizon t={t} must satisfy 1 <= t <= {cfg.max_steps}.")

    r, c, m = x
    if not (0 <= r < cfg.rows and 0 <= c < cfg.cols and 0 <= m < 4):
        raise ValueError(f"Spatial-collectible state x={x} is out of bounds.")
    if (r, c) == cfg.goal or (r, c) in cfg.hazards or (r, c) in cfg.walls:
        raise ValueError(f"Cannot step from wall or terminal cell {(r, c)}.")

    if cfg.is_deterministic:
        dist = [(1.0, action)]
    else:
        a_p1, a_p2 = PERP_PAIR[action]
        dist = [
            (cfg.prob_intended, action),
            (cfg.prob_perp_1, a_p1),
            (cfg.prob_perp_2, a_p2),
        ]

    c1, c2 = cfg.gems
    t_next = t - 1
    outcomes: list[TransitionOutcome] = []

    for prob, actual_dir in dist:
        dr, dc = ACTION_DELTAS[actual_dir]
        rc, cc = r + dr, c + dc

        if rc < 0 or rc >= cfg.rows or cc < 0 or cc >= cfg.cols or (rc, cc) in cfg.walls:
            next_x = (r, c, m)
            reward = cfg.reward_collision
            terminated = False
            event = "collision"
        elif (rc, cc) == cfg.goal:
            next_x = (rc, cc, m)
            reward = cfg.reward_goal
            terminated = True
            event = "goal"
        elif (rc, cc) in cfg.hazards:
            next_x = (rc, cc, m)
            reward = cfg.reward_hazard
            terminated = True
            event = "hazard"
        elif (rc, cc) == c1 and (m & 1) == 0:
            next_x = (rc, cc, m | 1)
            reward = cfg.reward_gem_bonus + cfg.reward_step
            terminated = False
            event = "gem_c1"
        elif (rc, cc) == c2 and (m & 2) == 0:
            next_x = (rc, cc, m | 2)
            reward = cfg.reward_gem_bonus + cfg.reward_step
            terminated = False
            event = "gem_c2"
        else:
            next_x = (rc, cc, m)
            reward = cfg.reward_step
            terminated = False
            event = "step"

        truncated = (not terminated) and (t_next == 0)
        outcomes.append(
            TransitionOutcome(
                prob=prob,
                next_x=next_x,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
                actual_dir=actual_dir,
                event=event,
            )
        )

    return outcomes


def collapse_outcomes(
    outcomes: list[TransitionOutcome],
) -> dict[tuple[tuple[int, int, int], bool, bool], tuple[float, float]]:
    """Collapse uncollapsed outcomes into (P, conditional expected R) for inspection."""
    grouped: dict[tuple[tuple[int, int, int], bool, bool], list[TransitionOutcome]] = {}
    for o in outcomes:
        key = (o.next_x, o.terminated, o.truncated)
        grouped.setdefault(key, []).append(o)
    collapsed: dict[tuple[tuple[int, int, int], bool, bool], tuple[float, float]] = {}
    for key, items in grouped.items():
        total_p = sum(it.prob for it in items)
        exp_r = (1.0 / total_p) * sum(it.prob * it.reward for it in items) if total_p > 0.0 else 0.0
        collapsed[key] = (total_p, exp_r)
    return collapsed


def compute_forward_reachable_states(
    cfg: ResolvedEnvConfig,
    start_pos: tuple[int, int] | None = None,
) -> tuple[set[int], set[tuple[int, int, int]]]:
    """Return forward-reachable active decision state_ids and base configs (r, c, m).

    Traverses all positive-probability outcomes from (start_pos, 0, max_steps)
    along non-terminal, non-truncated transitions with t >= 1.
    """
    init_r, init_c = start_pos if start_pos is not None else cfg.start
    start_state = (init_r, init_c, 0, cfg.max_steps)
    visited_states: set[tuple[int, int, int, int]] = {start_state}
    queue = deque([start_state])

    while queue:
        r, c, m, t = queue.popleft()
        for a in range(4):
            for o in _compute_transition_outcomes((r, c, m), t, a, cfg):
                if o.prob <= 0.0 or o.terminated or o.truncated:
                    continue
                nr, nc, nm = o.next_x
                nt = t - 1
                nxt = (nr, nc, nm, nt)
                if nxt not in visited_states:
                    visited_states.add(nxt)
                    queue.append(nxt)

    reachable_ids = {
        encode_state(r, c, m, t, cfg.rows, cfg.cols, cfg.max_steps)
        for (r, c, m, t) in visited_states
    }
    reachable_base = {(r, c, m) for (r, c, m, _) in visited_states}
    return reachable_ids, reachable_base


class GridworldEnv:
    """Exact finite-horizon 6x6 Gridworld MDP environment."""

    def __init__(
        self,
        env_cfg: dict[str, Any],
        variant_cfg: dict[str, Any] | None = None,
        dynamics_rng: np.random.Generator | None = None,
    ) -> None:
        self._resolved_cfg: ResolvedEnvConfig = resolve_env_config(env_cfg, variant_cfg)
        self._dynamics_rng = dynamics_rng
        self._x: tuple[int, int, int] | None = None
        self._t: int = 0
        self._done: bool = True

    @property
    def config(self) -> ResolvedEnvConfig:
        """Return immutable resolved environment configuration."""
        return self._resolved_cfg

    @property
    def valid_start_cells(self) -> tuple[tuple[int, int], ...]:
        return self._resolved_cfg.valid_start_cells

    @property
    def non_terminal_configs(self) -> tuple[tuple[int, int, int], ...]:
        return self._resolved_cfg.non_terminal_configs

    def set_dynamics_rng(self, dynamics_rng: np.random.Generator | None) -> None:
        """Attach an explicit evaluation/training dynamics RNG without re-resolving config."""
        self._dynamics_rng = dynamics_rng

    def _build_obs(self, x: tuple[int, int, int], t: int) -> dict[str, Any]:
        cfg = self._resolved_cfg
        r, c, m = x
        return {
            "state_id": encode_state(r, c, m, t, cfg.rows, cfg.cols, cfg.max_steps),
            "feature_vector": compute_feature_vector(r, c, m, t, cfg),
        }

    def reset(
        self,
        start_pos: tuple[int, int] | None = None,
        start_rng: np.random.Generator | None = None,
        horizon: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = self._resolved_cfg
        if horizon is None:
            t_init = cfg.max_steps
        else:
            if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)):
                raise ValueError(f"horizon must be an integer, got {horizon!r}.")
            t_init = int(horizon)
            if not (1 <= t_init <= cfg.max_steps):
                raise ValueError(f"horizon={t_init} must satisfy 1 <= horizon <= {cfg.max_steps}.")

        if start_pos is not None:
            pos = (int(start_pos[0]), int(start_pos[1]))
            if pos not in cfg.valid_start_cells:
                raise ValueError(
                    f"start_pos={pos} is not one of the {len(cfg.valid_start_cells)} valid start cells."
                )
        elif cfg.start_mode == "fixed":
            pos = cfg.start
        elif cfg.start_mode == "uniform":
            if start_rng is None:
                raise ValueError("start_rng is required when start_mode='uniform'.")
            idx = int(start_rng.integers(0, len(cfg.valid_start_cells)))
            pos = cfg.valid_start_cells[idx]
        else:
            raise ValueError(f"Unsupported start_mode={cfg.start_mode!r}.")

        self._x = (pos[0], pos[1], 0)
        self._t = t_init
        self._done = False

        obs = self._build_obs(self._x, self._t)
        info = {
            "x": self._x,
            "t": self._t,
            "event": "reset",
            "actual_dir": None,
            "success": False,
        }
        return obs, info

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self._x is None or self._done:
            raise RuntimeError("Environment must be reset before calling step().")

        cfg = self._resolved_cfg
        outcomes = _compute_transition_outcomes(self._x, self._t, action, cfg)

        if len(outcomes) == 1:
            chosen = outcomes[0]
        else:
            if self._dynamics_rng is None:
                raise ValueError("dynamics_rng is required for stochastic transitions.")
            u = float(self._dynamics_rng.random())
            cum = 0.0
            chosen = outcomes[-1]
            for outcome in outcomes:
                cum += outcome.prob
                if u < cum:
                    chosen = outcome
                    break

        self._x = chosen.next_x
        self._t = self._t - 1
        self._done = chosen.terminated or chosen.truncated

        obs = self._build_obs(self._x, self._t)
        info = {
            "x": self._x,
            "t": self._t,
            "event": chosen.event,
            "actual_dir": chosen.actual_dir,
            "success": chosen.event == "goal",
            "transition_probability": chosen.prob,
        }
        return obs, float(chosen.reward), bool(chosen.terminated), bool(chosen.truncated), info

    def get_transition_outcomes(
        self,
        x: tuple[int, int, int],
        t: int,
        action: int,
    ) -> list[TransitionOutcome]:
        """Return exact uncollapsed transition outcomes for model-based planning/evaluation."""
        return _compute_transition_outcomes(x, t, action, self._resolved_cfg)

    def render_ascii(self) -> str:
        """Render current 6x6 board state as formatted ASCII grid."""
        cfg = self._resolved_cfg
        c1, c2 = cfg.gems
        agent_r, agent_c, m = self._x if self._x is not None else (-1, -1, 0)
        lines = []
        border = "+" + "---+" * cfg.cols
        for r in range(cfg.rows):
            lines.append(border)
            row_cells = []
            for c in range(cfg.cols):
                pos = (r, c)
                if pos == (agent_r, agent_c):
                    sym = "A"
                elif pos == cfg.goal:
                    sym = "G"
                elif pos in cfg.walls:
                    sym = "#"
                elif pos in cfg.hazards:
                    sym = "X"
                elif pos == c1:
                    sym = "." if (m & 1) else "C1"
                elif pos == c2:
                    sym = "." if (m & 2) else "C2"
                elif pos == cfg.start:
                    sym = "S"
                else:
                    sym = "."
                row_cells.append(f"{sym:^3}")
            lines.append("|" + "|".join(row_cells) + "|")
        lines.append(border)
        if self._x is not None:
            lines.append(f"State: x={self._x}, t={self._t}, done={self._done}")
        return "\n".join(lines)
