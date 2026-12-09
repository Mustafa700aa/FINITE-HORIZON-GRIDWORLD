"""Abstract base contract for all frozen-capable Gridworld RL agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseAgent(ABC):
    """Common interface for DP, Tabular Q-Learning, and REINFORCE agents."""

    def __init__(self, name: str, seed: int) -> None:
        self.name = name
        self.seed = int(seed)
        self._frozen = False

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        """Lock agent parameters/tables against further updates."""
        self._frozen = True

    def _require_unfrozen(self) -> None:
        if self._frozen:
            raise RuntimeError(f"Agent {self.name} (seed={self.seed}) is frozen and cannot be updated.")

    @abstractmethod
    def select_action(
        self,
        obs: dict[str, Any],
        deterministic: bool = True,
        **kwargs: Any,
    ) -> int:
        """Select action in {0, 1, 2, 3}. Deterministic mode must be side-effect free."""

    @abstractmethod
    def is_state_visited(self, state_id: int) -> bool:
        """Return whether state_id is covered/visited according to method semantics."""

    @abstractmethod
    def compute_freeze_hash(self) -> str:
        """Compute canonical SHA-256 hash over all policy-defining arrays/tensors."""

    @abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist checkpoint artifact to disk."""
