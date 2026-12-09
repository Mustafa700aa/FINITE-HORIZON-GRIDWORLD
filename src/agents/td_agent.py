"""Tabular Q-Learning agent supporting augmented (7,344) and spatial (144) modes (M3)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.base_agent import BaseAgent
from src.env.gridworld import GridworldEnv, compute_forward_reachable_states
from src.experiments.rng_utils import canonical_array_hash


class QLearningAgent(BaseAgent):
    """Off-policy tabular Q-Learning with exponential epsilon-greedy exploration."""

    def __init__(
        self,
        seed: int,
        alpha: float = 0.15,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_decay: float = 0.9994,
        epsilon_min: float = 0.05,
        state_mode: str = "augmented",
        n_time_slots: int = 51,
        n_spatial_configs: int = 144,
        n_actions: int = 4,
    ) -> None:
        super().__init__(name="q_learning", seed=seed)
        if state_mode not in {"augmented", "spatial"}:
            raise ValueError(f"Unsupported state_mode={state_mode!r}.")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_decay = float(epsilon_decay)
        self.epsilon_min = float(epsilon_min)
        self.state_mode = state_mode
        self.n_time_slots = int(n_time_slots)
        self.n_spatial_configs = int(n_spatial_configs)
        self.n_actions = int(n_actions)

        self.table_size = (
            self.n_spatial_configs * self.n_time_slots
            if state_mode == "augmented"
            else self.n_spatial_configs
        )
        self.Q = np.zeros((self.table_size, self.n_actions), dtype=np.float64)
        self.sa_visits = np.zeros((self.table_size, self.n_actions), dtype=np.int64)
        self.s_visits = np.zeros((self.table_size,), dtype=np.int64)

        self.episodes_trained: int = 0
        self.total_steps: int = 0
        self.training_time_sec: float = 0.0

    def _index(self, state_id: int) -> int:
        sid = int(state_id)
        if self.state_mode == "augmented":
            return sid
        return sid // self.n_time_slots

    def epsilon_for_episode(self, episode_idx: int) -> float:
        return float(max(self.epsilon_min, self.epsilon_start * (self.epsilon_decay ** int(episode_idx))))

    def select_action(
        self,
        obs: dict[str, Any],
        deterministic: bool = True,
        exploration_rng: np.random.Generator | None = None,
        epsilon: float = 0.0,
        **kwargs: Any,
    ) -> int:
        idx = self._index(obs["state_id"])
        if deterministic or epsilon <= 0.0:
            # Lowest-index tie-break fallback via NumPy argmax
            return int(np.argmax(self.Q[idx]))
        if exploration_rng is None:
            raise ValueError("exploration_rng is required for stochastic epsilon-greedy action selection.")
        if float(exploration_rng.random()) < float(epsilon):
            return int(exploration_rng.integers(0, self.n_actions))
        return int(np.argmax(self.Q[idx]))

    def update(
        self,
        state_id: int,
        action: int,
        reward: float,
        next_state_id: int,
        terminated: bool,
        truncated: bool,
    ) -> float:
        """Apply single-step Q-Learning update and return absolute Q-value delta."""
        self._require_unfrozen()
        idx = self._index(state_id)
        next_idx = self._index(next_state_id)
        d = 1.0 if (terminated or truncated) else 0.0
        next_best = float(np.max(self.Q[next_idx]))
        target = float(reward) + self.gamma * (1.0 - d) * next_best
        delta = self.alpha * (target - self.Q[idx, action])
        self.Q[idx, action] += delta
        self.sa_visits[idx, action] += 1
        self.s_visits[idx] += 1
        return abs(float(delta))

    def _greedy_rollout(self, env: GridworldEnv) -> dict[str, Any]:
        """Diagnostic greedy evaluation rollout on Original start (does not mutate tables)."""
        obs, _ = env.reset()
        done = False
        undisc = 0.0
        disc = 0.0
        discount = 1.0
        steps = 0
        success = False
        while not done:
            action = self.select_action(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            undisc += reward
            disc += discount * reward
            discount *= self.gamma
            steps += 1
            success = bool(info["success"])
            done = term or trunc
        return {
            "greedy_return": float(undisc),
            "greedy_discounted_return": float(disc),
            "greedy_length": int(steps),
            "greedy_success": bool(success),
        }

    def train(
        self,
        env: GridworldEnv,
        episodes: int,
        exploration_rng: np.random.Generator,
        monitor_every_episodes: int = 100,
    ) -> dict[str, Any]:
        """Train tabular Q-Learning for the specified number of episodes."""
        self._require_unfrozen()
        t_start = time.perf_counter()

        episode_logs: list[dict[str, Any]] = []
        monitor_logs: list[dict[str, Any]] = []
        window_max_delta = 0.0

        for ep_idx in range(int(episodes)):
            eps = self.epsilon_for_episode(ep_idx)
            obs, _ = env.reset()
            done = False
            undisc = 0.0
            disc = 0.0
            discount = 1.0
            ep_len = 0
            success = False

            while not done:
                sid = int(obs["state_id"])
                action = self.select_action(
                    obs,
                    deterministic=False,
                    exploration_rng=exploration_rng,
                    epsilon=eps,
                )
                next_obs, reward, term, trunc, info = env.step(action)
                abs_delta = self.update(
                    state_id=sid,
                    action=action,
                    reward=reward,
                    next_state_id=int(next_obs["state_id"]),
                    terminated=term,
                    truncated=trunc,
                )
                if abs_delta > window_max_delta:
                    window_max_delta = abs_delta

                obs = next_obs
                undisc += reward
                disc += discount * reward
                discount *= self.gamma
                ep_len += 1
                self.total_steps += 1
                success = bool(info["success"])
                done = term or trunc

            self.episodes_trained += 1
            episode_logs.append(
                {
                    "episode": ep_idx + 1,
                    "epsilon": eps,
                    "undiscounted_return": float(undisc),
                    "discounted_return": float(disc),
                    "length": int(ep_len),
                    "success": bool(success),
                }
            )

            if monitor_every_episodes > 0 and (
                (ep_idx + 1) % monitor_every_episodes == 0 or (ep_idx + 1) == episodes
            ):
                greedy_diag = self._greedy_rollout(env)
                monitor_logs.append(
                    {
                        "episode": ep_idx + 1,
                        "total_steps": int(self.total_steps),
                        "epsilon": eps,
                        "rolling_max_abs_delta_q": float(window_max_delta),
                        **greedy_diag,
                    }
                )
                window_max_delta = 0.0

        self.training_time_sec = float(time.perf_counter() - t_start)
        coverage = self.compute_coverage_summary(env)
        return {
            "episode_logs": episode_logs,
            "monitor_logs": monitor_logs,
            "coverage": coverage,
            "training_time_sec": self.training_time_sec,
            "total_steps": self.total_steps,
            "episodes_trained": self.episodes_trained,
        }

    def compute_coverage_summary(self, env: GridworldEnv) -> dict[str, Any]:
        """Compute active and forward-reachable state & state-action coverage metrics."""
        cfg = env.config
        reachable_ids, reachable_base = compute_forward_reachable_states(cfg)

        if self.state_mode == "augmented":
            active_decision_states = cfg.non_terminal_configs
            active_state_ids = [
                ((r * cfg.cols + c) * 4 + m) * (cfg.max_steps + 1) + t
                for (r, c, m) in active_decision_states
                for t in range(1, cfg.max_steps + 1)
            ]
            visited_active_states = sum(1 for sid in active_state_ids if self.s_visits[sid] > 0)
            visited_active_pairs = sum(
                1 for sid in active_state_ids for a in range(self.n_actions) if self.sa_visits[sid, a] > 0
            )
            visited_base_configs = sum(
                1
                for (r, c, m) in active_decision_states
                if any(
                    self.s_visits[((r * cfg.cols + c) * 4 + m) * (cfg.max_steps + 1) + t] > 0
                    for t in range(1, cfg.max_steps + 1)
                )
            )
            visited_reachable_states = sum(1 for sid in reachable_ids if self.s_visits[sid] > 0)
            visited_reachable_pairs = sum(
                1 for sid in reachable_ids for a in range(self.n_actions) if self.sa_visits[sid, a] > 0
            )
        else:
            active_decision_states = cfg.non_terminal_configs
            visited_base_configs = sum(
                1
                for (r, c, m) in active_decision_states
                if self.s_visits[(r * cfg.cols + c) * 4 + m] > 0
            )
            visited_active_states = visited_base_configs * cfg.max_steps
            visited_active_pairs = sum(
                1
                for (r, c, m) in active_decision_states
                for a in range(self.n_actions)
                if self.sa_visits[(r * cfg.cols + c) * 4 + m, a] > 0
            ) * cfg.max_steps
            visited_reachable_states = sum(
                1 for sid in reachable_ids if self.s_visits[sid // self.n_time_slots] > 0
            )
            visited_reachable_pairs = sum(
                1
                for sid in reachable_ids
                for a in range(self.n_actions)
                if self.sa_visits[sid // self.n_time_slots, a] > 0
            )

        total_active_states = len(cfg.non_terminal_configs) * cfg.max_steps
        total_active_pairs = total_active_states * self.n_actions
        total_reachable_states = len(reachable_ids)
        total_reachable_pairs = total_reachable_states * self.n_actions

        return {
            "state_mode": self.state_mode,
            "total_steps": int(self.total_steps),
            "episodes": int(self.episodes_trained),
            "visited_unique_augmented_states": int(visited_active_states),
            "total_active_decision_states": int(total_active_states),
            "active_state_coverage_pct": 100.0 * visited_active_states / total_active_states,
            "visited_unique_base_configs": int(visited_base_configs),
            "total_base_decision_configs": len(cfg.non_terminal_configs),
            "visited_unique_sa_pairs": int(visited_active_pairs),
            "total_active_sa_pairs": int(total_active_pairs),
            "active_pair_coverage_pct": 100.0 * visited_active_pairs / total_active_pairs,
            "visited_reachable_states": int(visited_reachable_states),
            "total_reachable_states": int(total_reachable_states),
            "reachable_state_coverage_pct": (
                100.0 * visited_reachable_states / total_reachable_states if total_reachable_states else 0.0
            ),
            "visited_reachable_pairs": int(visited_reachable_pairs),
            "total_reachable_pairs": int(total_reachable_pairs),
            "reachable_pair_coverage_pct": (
                100.0 * visited_reachable_pairs / total_reachable_pairs if total_reachable_pairs else 0.0
            ),
            "total_reachable_base_configs": len(reachable_base),
        }

    def is_state_visited(self, state_id: int) -> bool:
        idx = self._index(state_id)
        if not (0 <= idx < self.table_size):
            return False
        return bool(self.s_visits[idx] > 0)

    def state_value_at(self, state_id: int) -> float:
        return float(np.max(self.Q[self._index(state_id)]))

    def compute_freeze_hash(self) -> str:
        """Canonical SHA-256 over Q, sa_visits, and s_visits (Section 14.2)."""
        return canonical_array_hash(
            [
                ("Q", self.Q),
                ("s_visits", self.s_visits),
                ("sa_visits", self.sa_visits),
            ]
        )

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            Q=self.Q,
            sa_visits=self.sa_visits,
            s_visits=self.s_visits,
            state_mode=np.array([self.state_mode]),
            seed=np.array([self.seed], dtype=np.int64),
            alpha=np.array([self.alpha], dtype=np.float64),
            gamma=np.array([self.gamma], dtype=np.float64),
            epsilon_start=np.array([self.epsilon_start], dtype=np.float64),
            epsilon_decay=np.array([self.epsilon_decay], dtype=np.float64),
            epsilon_min=np.array([self.epsilon_min], dtype=np.float64),
            episodes_trained=np.array([self.episodes_trained], dtype=np.int64),
            total_steps=np.array([self.total_steps], dtype=np.int64),
            training_time_sec=np.array([self.training_time_sec], dtype=np.float64),
        )
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        with np.load(path, allow_pickle=False) as data:
            agent = cls(
                seed=int(data["seed"][0]),
                alpha=float(data["alpha"][0]),
                gamma=float(data["gamma"][0]),
                epsilon_start=float(data["epsilon_start"][0]),
                epsilon_decay=float(data["epsilon_decay"][0]),
                epsilon_min=float(data["epsilon_min"][0]),
                state_mode=str(data["state_mode"][0]),
            )
            agent.Q = np.array(data["Q"], dtype=np.float64, copy=True)
            agent.sa_visits = np.array(data["sa_visits"], dtype=np.int64, copy=True)
            agent.s_visits = np.array(data["s_visits"], dtype=np.int64, copy=True)
            agent.episodes_trained = int(data["episodes_trained"][0])
            agent.total_steps = int(data["total_steps"][0])
            agent.training_time_sec = float(data["training_time_sec"][0])
        return agent
