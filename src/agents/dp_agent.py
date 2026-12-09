"""Exact Finite-Horizon Value Iteration (Dynamic Programming) agent (M2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.base_agent import BaseAgent
from src.env.gridworld import GridworldEnv, decode_state, encode_state
from src.experiments.rng_utils import canonical_array_hash


class DPAgent(BaseAgent):
    """Finite-horizon backward induction over augmented state (r, c, m, t)."""

    def __init__(
        self,
        seed: int,
        gamma: float = 0.99,
        planning_horizon: int = 50,
        tie_break_tolerance: float = 1e-12,
    ) -> None:
        super().__init__(name="dp", seed=seed)
        self.gamma = float(gamma)
        self.planning_horizon = int(planning_horizon)
        self.tie_break_tolerance = float(tie_break_tolerance)

        self.rows = 6
        self.cols = 6
        self.n_masks = 4
        self.n_actions = 4
        self.n_time = self.planning_horizon + 1
        self.n_states = self.rows * self.cols * self.n_masks * self.n_time

        self.V_grid = np.zeros((self.n_time, self.rows, self.cols, self.n_masks), dtype=np.float64)
        self.Q_grid = np.zeros((self.n_time, self.rows, self.cols, self.n_masks, self.n_actions), dtype=np.float64)

        self.V_flat = np.zeros((self.n_states,), dtype=np.float64)
        self.Q_flat = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.policy_flat = np.zeros((self.n_states,), dtype=np.int64)
        self.decision_mask = np.zeros((self.n_states,), dtype=bool)

        self.horizon_increments = np.zeros((self.planning_horizon,), dtype=np.float64)
        self.bellman_residuals = np.zeros((self.planning_horizon,), dtype=np.float64)
        self.max_bellman_residual: float = 0.0
        self.backup_count: int = 0
        self.num_sweeps: int = 0
        self.planning_time_sec: float = 0.0
        self.tie_break_count: int = 0

    def plan(
        self,
        env: GridworldEnv,
        tie_break_rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Run exact backward induction on the supplied planning environment."""
        self._require_unfrozen()
        cfg = env.config
        if (cfg.rows, cfg.cols, cfg.max_steps) != (self.rows, self.cols, self.planning_horizon):
            raise ValueError("Environment dimensions/horizon do not match DPAgent configuration.")

        t_start = time.perf_counter()

        self.V_grid.fill(0.0)
        self.Q_grid.fill(0.0)
        self.V_flat.fill(0.0)
        self.Q_flat.fill(0.0)
        self.policy_flat.fill(0)
        self.decision_mask.fill(False)
        self.horizon_increments.fill(0.0)
        self.bellman_residuals.fill(0.0)
        self.backup_count = 0
        self.num_sweeps = 0
        self.tie_break_count = 0

        non_term_configs = cfg.non_terminal_configs

        # Backward induction across t = 1..H
        for t in range(1, self.planning_horizon + 1):
            self.num_sweeps += 1
            for r, c, m in non_term_configs:
                sid = encode_state(r, c, m, t, cfg.rows, cfg.cols, cfg.max_steps)
                self.decision_mask[sid] = True
                for a in range(self.n_actions):
                    outcomes = env.get_transition_outcomes((r, c, m), t, a)
                    q_val = 0.0
                    for o in outcomes:
                        d = 1.0 if (o.terminated or o.truncated) else 0.0
                        nr, nc, nm = o.next_x
                        q_val += o.prob * (o.reward + self.gamma * (1.0 - d) * self.V_grid[t - 1, nr, nc, nm])
                    self.Q_grid[t, r, c, m, a] = q_val
                    self.backup_count += 1

                q_row = self.Q_grid[t, r, c, m]
                v_best = float(np.max(q_row))
                self.V_grid[t, r, c, m] = v_best

                tied_actions = [
                    a for a in range(self.n_actions) if q_row[a] >= v_best - self.tie_break_tolerance
                ]
                if len(tied_actions) > 1:
                    self.tie_break_count += 1
                    chosen_action = int(tied_actions[int(tie_break_rng.integers(0, len(tied_actions)))])
                else:
                    chosen_action = int(tied_actions[0])

                self.V_flat[sid] = v_best
                self.Q_flat[sid, :] = q_row
                self.policy_flat[sid] = chosen_action

            self.horizon_increments[t - 1] = float(np.max(np.abs(self.V_grid[t] - self.V_grid[t - 1])))

        # Self-consistency Bellman backup residual check
        for t in range(1, self.planning_horizon + 1):
            max_res = 0.0
            for r, c, m in non_term_configs:
                best_q = -np.inf
                for a in range(self.n_actions):
                    outcomes = env.get_transition_outcomes((r, c, m), t, a)
                    q_val = 0.0
                    for o in outcomes:
                        d = 1.0 if (o.terminated or o.truncated) else 0.0
                        nr, nc, nm = o.next_x
                        q_val += o.prob * (o.reward + self.gamma * (1.0 - d) * self.V_grid[t - 1, nr, nc, nm])
                    if q_val > best_q:
                        best_q = q_val
                diff = abs(float(self.V_grid[t, r, c, m]) - float(best_q))
                if diff > max_res:
                    max_res = diff
            self.bellman_residuals[t - 1] = max_res

        self.max_bellman_residual = float(np.max(self.bellman_residuals))
        self.planning_time_sec = float(time.perf_counter() - t_start)

        return {
            "seed": self.seed,
            "num_sweeps": self.num_sweeps,
            "backup_count": self.backup_count,
            "planning_time_sec": self.planning_time_sec,
            "max_bellman_residual": self.max_bellman_residual,
            "v_start": float(self.V_grid[self.planning_horizon, cfg.start[0], cfg.start[1], 0]),
            "tie_break_count": self.tie_break_count,
        }

    def select_action(
        self,
        obs: dict[str, Any],
        deterministic: bool = True,
        **kwargs: Any,
    ) -> int:
        sid = int(obs["state_id"])
        if not (0 <= sid < self.n_states) or not self.decision_mask[sid]:
            r, c, m, t = decode_state(sid, self.rows, self.cols, self.planning_horizon)
            raise ValueError(
                f"DP policy queried on non-decision state id={sid} (r={r}, c={c}, m={m}, t={t})."
            )
        return int(self.policy_flat[sid])

    def is_state_visited(self, state_id: int) -> bool:
        sid = int(state_id)
        if not (0 <= sid < self.n_states):
            return False
        return bool(self.decision_mask[sid])

    def state_value(self, r: int, c: int, m: int, t: int) -> float:
        sid = encode_state(r, c, m, t, self.rows, self.cols, self.planning_horizon)
        return float(self.V_flat[sid])

    def evaluate_policy_vs_horizon(self, env: GridworldEnv) -> list[dict[str, Any]]:
        """Evaluate extracted policy slices at horizons h = 1..H from start (0,0)."""
        cfg = env.config
        rows: list[dict[str, Any]] = []
        for h in range(1, self.planning_horizon + 1):
            obs, _ = env.reset(start_pos=cfg.start, horizon=h)
            done = False
            undiscounted_ret = 0.0
            discounted_ret = 0.0
            discount = 1.0
            steps = 0
            success = False
            while not done:
                action = self.select_action(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                undiscounted_ret += reward
                discounted_ret += discount * reward
                discount *= self.gamma
                steps += 1
                success = bool(info["success"])
                done = term or trunc
            rows.append(
                {
                    "horizon": h,
                    "v_start": float(self.V_grid[h, cfg.start[0], cfg.start[1], 0]),
                    "undiscounted_return": undiscounted_ret,
                    "discounted_return": discounted_ret,
                    "success": success,
                    "length": steps,
                }
            )
        return rows

    def exact_policy_evaluation(self, env: GridworldEnv) -> dict[str, np.ndarray]:
        """Exact finite-horizon policy evaluation of frozen policy_flat under env's model.

        Returns arrays indexed at (t, r, c, m) for undiscounted return,
        discounted return, and goal-success probability.
        """
        cfg = env.config
        H = self.planning_horizon
        V_undisc = np.zeros((H + 1, self.rows, self.cols, self.n_masks), dtype=np.float64)
        V_disc = np.zeros((H + 1, self.rows, self.cols, self.n_masks), dtype=np.float64)
        P_succ = np.zeros((H + 1, self.rows, self.cols, self.n_masks), dtype=np.float64)

        for t in range(1, H + 1):
            for r, c, m in cfg.non_terminal_configs:
                sid = encode_state(r, c, m, t, cfg.rows, cfg.cols, cfg.max_steps)
                a = int(self.policy_flat[sid])
                outcomes = env.get_transition_outcomes((r, c, m), t, a)
                u_val = 0.0
                d_val = 0.0
                s_val = 0.0
                for o in outcomes:
                    nr, nc, nm = o.next_x
                    done_flag = 1.0 if (o.terminated or o.truncated) else 0.0
                    u_val += o.prob * (o.reward + (1.0 - done_flag) * V_undisc[t - 1, nr, nc, nm])
                    d_val += o.prob * (o.reward + self.gamma * (1.0 - done_flag) * V_disc[t - 1, nr, nc, nm])
                    if o.event == "goal":
                        s_val += o.prob
                    elif not done_flag:
                        s_val += o.prob * P_succ[t - 1, nr, nc, nm]
                V_undisc[t, r, c, m] = u_val
                V_disc[t, r, c, m] = d_val
                P_succ[t, r, c, m] = s_val

        return {
            "V_undiscounted": V_undisc,
            "V_discounted": V_disc,
            "P_success": P_succ,
        }

    def compute_freeze_hash(self) -> str:
        """Canonical SHA-256 over V_flat, Q_flat, and policy_flat (Section 14.2)."""
        return canonical_array_hash(
            [
                ("Q_flat", self.Q_flat),
                ("V_flat", self.V_flat),
                ("policy_flat", self.policy_flat),
            ]
        )

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            V_flat=self.V_flat,
            Q_flat=self.Q_flat,
            policy_flat=self.policy_flat,
            decision_mask=self.decision_mask,
            horizon_increments=self.horizon_increments,
            bellman_residuals=self.bellman_residuals,
            max_bellman_residual=np.array([self.max_bellman_residual], dtype=np.float64),
            backup_count=np.array([self.backup_count], dtype=np.int64),
            num_sweeps=np.array([self.num_sweeps], dtype=np.int64),
            planning_time_sec=np.array([self.planning_time_sec], dtype=np.float64),
            tie_break_count=np.array([self.tie_break_count], dtype=np.int64),
            seed=np.array([self.seed], dtype=np.int64),
            gamma=np.array([self.gamma], dtype=np.float64),
            planning_horizon=np.array([self.planning_horizon], dtype=np.int64),
            tie_break_tolerance=np.array([self.tie_break_tolerance], dtype=np.float64),
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "DPAgent":
        with np.load(path, allow_pickle=False) as data:
            agent = cls(
                seed=int(data["seed"][0]),
                gamma=float(data["gamma"][0]),
                planning_horizon=int(data["planning_horizon"][0]),
                tie_break_tolerance=float(data["tie_break_tolerance"][0]),
            )
            agent.V_flat = np.array(data["V_flat"], dtype=np.float64, copy=True)
            agent.Q_flat = np.array(data["Q_flat"], dtype=np.float64, copy=True)
            agent.policy_flat = np.array(data["policy_flat"], dtype=np.int64, copy=True)
            agent.decision_mask = np.array(data["decision_mask"], dtype=bool, copy=True)
            agent.horizon_increments = np.array(data["horizon_increments"], dtype=np.float64, copy=True)
            agent.bellman_residuals = np.array(data["bellman_residuals"], dtype=np.float64, copy=True)
            agent.max_bellman_residual = float(data["max_bellman_residual"][0])
            agent.backup_count = int(data["backup_count"][0])
            agent.num_sweeps = int(data["num_sweeps"][0])
            agent.planning_time_sec = float(data["planning_time_sec"][0])
            agent.tie_break_count = int(data["tie_break_count"][0])
            # Reconstruct V_grid and Q_grid from flat tables
            for sid in range(agent.n_states):
                r, c, m, t = decode_state(sid, agent.rows, agent.cols, agent.planning_horizon)
                agent.V_grid[t, r, c, m] = agent.V_flat[sid]
                agent.Q_grid[t, r, c, m, :] = agent.Q_flat[sid, :]
        return agent
