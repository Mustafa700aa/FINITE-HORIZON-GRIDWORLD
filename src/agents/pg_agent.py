"""REINFORCE with learned value baseline using pure PyTorch networks (M4)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.agents.base_agent import BaseAgent
from src.env.gridworld import GridworldEnv, compute_forward_reachable_states
from src.experiments.rng_utils import canonical_array_hash, configure_torch_determinism


def _init_orthogonal_mlp(
    layers: list[nn.Linear],
    hidden_gain: float,
    output_gain: float,
    generator: torch.Generator,
) -> None:
    """Explicitly overwrite every Linear weight and zero every bias using generator."""
    for idx, layer in enumerate(layers):
        gain = output_gain if idx == len(layers) - 1 else hidden_gain
        nn.init.orthogonal_(layer.weight, gain=gain, generator=generator)
        nn.init.zeros_(layer.bias)


class PolicyNet(nn.Module):
    """MLP policy network: Linear(18,64) -> Tanh -> Linear(64,64) -> Tanh -> Linear(64,4)."""

    def __init__(
        self,
        input_dim: int = 18,
        hidden_sizes: tuple[int, int] = (64, 64),
        output_dim: int = 4,
    ) -> None:
        super().__init__()
        h1, h2 = int(hidden_sizes[0]), int(hidden_sizes[1])
        self.fc1 = nn.Linear(input_dim, h1)
        self.act1 = nn.Tanh()
        self.fc2 = nn.Linear(h1, h2)
        self.act2 = nn.Tanh()
        self.fc_out = nn.Linear(h2, output_dim)

    def linear_layers(self) -> list[nn.Linear]:
        return [self.fc1, self.fc2, self.fc_out]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc_out(x)


class ValueNet(nn.Module):
    """MLP value baseline: Linear(18,64) -> Tanh -> Linear(64,64) -> Tanh -> Linear(64,1) -> squeeze(-1)."""

    def __init__(
        self,
        input_dim: int = 18,
        hidden_sizes: tuple[int, int] = (64, 64),
    ) -> None:
        super().__init__()
        h1, h2 = int(hidden_sizes[0]), int(hidden_sizes[1])
        self.fc1 = nn.Linear(input_dim, h1)
        self.act1 = nn.Tanh()
        self.fc2 = nn.Linear(h1, h2)
        self.act2 = nn.Tanh()
        self.fc_out = nn.Linear(h2, 1)

    def linear_layers(self) -> list[nn.Linear]:
        return [self.fc1, self.fc2, self.fc_out]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc_out(x).squeeze(-1)


class ReinforceAgent(BaseAgent):
    """On-policy REINFORCE with learned value baseline and explicit inverse-CDF sampling."""

    def __init__(
        self,
        seed: int,
        torch_init_generator: torch.Generator | None = None,
        input_dim: int = 18,
        hidden_sizes: tuple[int, int] = (64, 64),
        output_dim: int = 4,
        policy_lr: float = 5e-4,
        value_lr: float = 1e-3,
        batch_episodes: int = 10,
        entropy_coef: float = 0.01,
        grad_clip_norm: float = 0.5,
        normalize_advantages: bool = True,
        use_baseline: bool = True,
        use_time_feature: bool = True,
        gamma: float = 0.99,
    ) -> None:
        super().__init__(name="reinforce", seed=seed)
        configure_torch_determinism()

        self.input_dim = int(input_dim)
        self.hidden_sizes = (int(hidden_sizes[0]), int(hidden_sizes[1]))
        self.output_dim = int(output_dim)
        self.policy_lr = float(policy_lr)
        self.value_lr = float(value_lr)
        self.batch_episodes = int(batch_episodes)
        self.entropy_coef = float(entropy_coef)
        self.grad_clip_norm = float(grad_clip_norm)
        self.normalize_advantages = bool(normalize_advantages)
        self.use_baseline = bool(use_baseline)
        self.use_time_feature = bool(use_time_feature)
        self.gamma = float(gamma)

        self.policy_net = PolicyNet(self.input_dim, self.hidden_sizes, self.output_dim)
        self.value_net = ValueNet(self.input_dim, self.hidden_sizes)

        if torch_init_generator is None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
        else:
            gen = torch_init_generator

        _init_orthogonal_mlp(
            self.policy_net.linear_layers(),
            hidden_gain=math.sqrt(2.0),
            output_gain=0.01,
            generator=gen,
        )
        _init_orthogonal_mlp(
            self.value_net.linear_layers(),
            hidden_gain=math.sqrt(2.0),
            output_gain=1.0,
            generator=gen,
        )

        self.policy_optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.policy_lr)
        self.value_optimizer = torch.optim.Adam(self.value_net.parameters(), lr=self.value_lr)

        self.visited_state_ids: set[int] = set()
        self.episodes_trained: int = 0
        self.total_steps: int = 0
        self.gradient_updates: int = 0
        self.training_time_sec: float = 0.0

    def _extract_feature(self, obs: dict[str, Any]) -> np.ndarray:
        feat = np.asarray(obs["feature_vector"], dtype=np.float32)
        if not self.use_time_feature:
            feat = feat.copy()
            feat[17] = 0.0
        return feat

    def select_action(
        self,
        obs: dict[str, Any],
        deterministic: bool = True,
        pg_action_rng: np.random.Generator | None = None,
        **kwargs: Any,
    ) -> int:
        feat = self._extract_feature(obs)
        if deterministic:
            self.policy_net.eval()
            with torch.no_grad():
                feat_t = torch.from_numpy(feat).unsqueeze(0)
                logits = self.policy_net(feat_t).squeeze(0)
                return int(torch.argmax(logits, dim=-1).item())

        if pg_action_rng is None:
            raise ValueError("pg_action_rng is required for stochastic training action sampling.")

        with torch.no_grad():
            feat_t = torch.from_numpy(feat).unsqueeze(0)
            logits = self.policy_net(feat_t).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            probs = probs / np.sum(probs)

        u = float(pg_action_rng.random())
        cum = 0.0
        chosen = self.output_dim - 1
        for a in range(self.output_dim):
            cum += probs[a]
            if u < cum:
                chosen = a
                break
        return int(chosen)

    def state_value_from_obs(self, obs: dict[str, Any]) -> float:
        """Evaluate learned value baseline V_psi(phi(s)) under no_grad."""
        feat = self._extract_feature(obs)
        self.value_net.eval()
        with torch.no_grad():
            feat_t = torch.from_numpy(feat).unsqueeze(0)
            return float(self.value_net(feat_t).item())

    def update_batch(
        self,
        batch_feats: list[np.ndarray],
        batch_actions: list[int],
        batch_returns: list[float],
    ) -> dict[str, float]:
        """Perform one batched REINFORCE (+ baseline) update."""
        self._require_unfrozen()
        self.policy_net.train()
        self.value_net.train()

        feats_t = torch.from_numpy(np.stack(batch_feats, axis=0)).to(dtype=torch.float32)
        actions_t = torch.tensor(batch_actions, dtype=torch.long)
        returns_t = torch.tensor(batch_returns, dtype=torch.float32)

        logits_t = self.policy_net(feats_t)
        dist = torch.distributions.Categorical(logits=logits_t)
        log_probs_t = dist.log_prob(actions_t)
        entropy_t = dist.entropy()

        if self.use_baseline:
            with torch.no_grad():
                values_detached = self.value_net(feats_t)
            advantages_t = returns_t - values_detached
        else:
            advantages_t = returns_t.clone()

        if self.normalize_advantages:
            if advantages_t.numel() > 1:
                adv_mean = advantages_t.mean()
                adv_std = advantages_t.std(unbiased=False)  # ddof=0 per Section 7.3
                advantages_t = (advantages_t - adv_mean) / (adv_std + 1e-8)
            else:
                advantages_t = advantages_t - advantages_t.mean()

        policy_loss = -(log_probs_t * advantages_t).mean() - self.entropy_coef * entropy_t.mean()
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip_norm)
        self.policy_optimizer.step()

        value_loss_val = 0.0
        if self.use_baseline:
            values_pred = self.value_net(feats_t)
            value_loss = torch.mean((values_pred - returns_t) ** 2)
            self.value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.grad_clip_norm)
            self.value_optimizer.step()
            value_loss_val = float(value_loss.item())

        self.gradient_updates += 1
        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": value_loss_val,
            "entropy": float(entropy_t.mean().item()),
        }

    def _greedy_rollout(self, env: GridworldEnv) -> dict[str, Any]:
        """Diagnostic greedy evaluation rollout on Original start (does not mutate weights/sets)."""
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
        pg_action_rng: np.random.Generator,
        monitor_every_episodes: int = 100,
    ) -> dict[str, Any]:
        """Train REINFORCE with learned baseline for the specified episode budget."""
        self._require_unfrozen()
        t_start = time.perf_counter()

        episode_logs: list[dict[str, Any]] = []
        monitor_logs: list[dict[str, Any]] = []

        batch_feats: list[np.ndarray] = []
        batch_actions: list[int] = []
        batch_returns: list[float] = []
        last_update_stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        for ep_idx in range(int(episodes)):
            self.policy_net.train()
            self.value_net.train()
            obs, _ = env.reset()
            done = False
            ep_feats: list[np.ndarray] = []
            ep_actions: list[int] = []
            ep_rewards: list[float] = []
            success = False

            while not done:
                sid = int(obs["state_id"])
                self.visited_state_ids.add(sid)
                feat = self._extract_feature(obs)
                action = self.select_action(
                    obs,
                    deterministic=False,
                    pg_action_rng=pg_action_rng,
                )
                next_obs, reward, term, trunc, info = env.step(action)

                ep_feats.append(feat)
                ep_actions.append(action)
                ep_rewards.append(float(reward))

                obs = next_obs
                self.total_steps += 1
                success = bool(info["success"])
                done = term or trunc

            # Compute discounted returns G_k backward
            T = len(ep_rewards)
            returns = [0.0] * T
            g_acc = 0.0
            for k in range(T - 1, -1, -1):
                g_acc = ep_rewards[k] + self.gamma * g_acc
                returns[k] = g_acc

            batch_feats.extend(ep_feats)
            batch_actions.extend(ep_actions)
            batch_returns.extend(returns)

            undisc = float(sum(ep_rewards))
            disc = float(returns[0]) if T > 0 else 0.0

            self.episodes_trained += 1
            episode_logs.append(
                {
                    "episode": ep_idx + 1,
                    "undiscounted_return": undisc,
                    "discounted_return": disc,
                    "length": int(T),
                    "success": bool(success),
                }
            )

            if (ep_idx + 1) % self.batch_episodes == 0 or (ep_idx + 1) == episodes:
                last_update_stats = self.update_batch(batch_feats, batch_actions, batch_returns)
                batch_feats.clear()
                batch_actions.clear()
                batch_returns.clear()

            if monitor_every_episodes > 0 and (
                (ep_idx + 1) % monitor_every_episodes == 0 or (ep_idx + 1) == episodes
            ):
                greedy_diag = self._greedy_rollout(env)
                monitor_logs.append(
                    {
                        "episode": ep_idx + 1,
                        "total_steps": int(self.total_steps),
                        "gradient_updates": int(self.gradient_updates),
                        **last_update_stats,
                        **greedy_diag,
                    }
                )

        self.training_time_sec = float(time.perf_counter() - t_start)
        self.policy_net.eval()
        self.value_net.eval()
        coverage = self.compute_coverage_summary(env)
        return {
            "episode_logs": episode_logs,
            "monitor_logs": monitor_logs,
            "coverage": coverage,
            "training_time_sec": self.training_time_sec,
            "total_steps": self.total_steps,
            "episodes_trained": self.episodes_trained,
            "gradient_updates": self.gradient_updates,
        }

    def compute_coverage_summary(self, env: GridworldEnv) -> dict[str, Any]:
        """Compute empirical state coverage against active and reachable state sets."""
        cfg = env.config
        reachable_ids, reachable_base = compute_forward_reachable_states(cfg)
        active_decision_states = cfg.non_terminal_configs
        active_state_ids = {
            ((r * cfg.cols + c) * 4 + m) * (cfg.max_steps + 1) + t
            for (r, c, m) in active_decision_states
            for t in range(1, cfg.max_steps + 1)
        }
        visited_active = len(self.visited_state_ids & active_state_ids)
        visited_base = len({sid // (cfg.max_steps + 1) for sid in (self.visited_state_ids & active_state_ids)})
        visited_reachable = len(self.visited_state_ids & reachable_ids)
        total_active = len(active_state_ids)
        total_reachable = len(reachable_ids)
        return {
            "total_steps": int(self.total_steps),
            "episodes": int(self.episodes_trained),
            "gradient_updates": int(self.gradient_updates),
            "visited_unique_augmented_states": int(visited_active),
            "total_active_decision_states": int(total_active),
            "active_state_coverage_pct": 100.0 * visited_active / total_active,
            "visited_unique_base_configs": int(visited_base),
            "total_base_decision_configs": len(active_decision_states),
            "visited_reachable_states": int(visited_reachable),
            "total_reachable_states": int(total_reachable),
            "reachable_state_coverage_pct": (
                100.0 * visited_reachable / total_reachable if total_reachable else 0.0
            ),
            "total_reachable_base_configs": len(reachable_base),
        }

    def is_state_visited(self, state_id: int) -> bool:
        return int(state_id) in self.visited_state_ids

    def compute_freeze_hash(self) -> str:
        """Canonical SHA-256 over all policy and value state_dict tensors (Section 14.2)."""
        items = [
            (f"policy.{k}", v) for k, v in self.policy_net.state_dict().items()
        ] + [
            (f"value.{k}", v) for k, v in self.value_net.state_dict().items()
        ]
        return canonical_array_hash(items)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "policy_state_dict": self.policy_net.state_dict(),
            "value_state_dict": self.value_net.state_dict(),
            "visited_state_ids": sorted(self.visited_state_ids),
            "config": {
                "seed": int(self.seed),
                "input_dim": int(self.input_dim),
                "hidden_sizes": list(self.hidden_sizes),
                "output_dim": int(self.output_dim),
                "policy_lr": float(self.policy_lr),
                "value_lr": float(self.value_lr),
                "batch_episodes": int(self.batch_episodes),
                "entropy_coef": float(self.entropy_coef),
                "grad_clip_norm": float(self.grad_clip_norm),
                "normalize_advantages": bool(self.normalize_advantages),
                "use_baseline": bool(self.use_baseline),
                "use_time_feature": bool(self.use_time_feature),
                "gamma": float(self.gamma),
                "episodes_trained": int(self.episodes_trained),
                "total_steps": int(self.total_steps),
                "gradient_updates": int(self.gradient_updates),
                "training_time_sec": float(self.training_time_sec),
            },
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "ReinforceAgent":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        agent = cls(
            seed=int(cfg["seed"]),
            input_dim=int(cfg["input_dim"]),
            hidden_sizes=tuple(cfg["hidden_sizes"]),
            output_dim=int(cfg["output_dim"]),
            policy_lr=float(cfg["policy_lr"]),
            value_lr=float(cfg["value_lr"]),
            batch_episodes=int(cfg["batch_episodes"]),
            entropy_coef=float(cfg["entropy_coef"]),
            grad_clip_norm=float(cfg["grad_clip_norm"]),
            normalize_advantages=bool(cfg["normalize_advantages"]),
            use_baseline=bool(cfg["use_baseline"]),
            use_time_feature=bool(cfg["use_time_feature"]),
            gamma=float(cfg["gamma"]),
        )
        agent.policy_net.load_state_dict(payload["policy_state_dict"])
        agent.value_net.load_state_dict(payload["value_state_dict"])
        agent.visited_state_ids = set(int(s) for s in payload["visited_state_ids"])
        agent.episodes_trained = int(cfg["episodes_trained"])
        agent.total_steps = int(cfg["total_steps"])
        agent.gradient_updates = int(cfg["gradient_updates"])
        agent.training_time_sec = float(cfg["training_time_sec"])
        agent.policy_net.eval()
        agent.value_net.eval()
        return agent
