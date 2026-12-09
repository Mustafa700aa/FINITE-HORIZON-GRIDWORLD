"""Deterministic RNG stream management and canonical SHA-256 hashing utilities.

No global numpy.random.* or Python random.* calls are permitted anywhere in the
project. All stochastic operations derive explicit RNG streams from SeedSequence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class TrainingStreams:
    """Independent child RNG streams spawned in fixed order for one training seed."""

    seed: int
    env_dynamics_rng: np.random.Generator
    agent_exploration_rng: np.random.Generator
    torch_init_seed: int
    torch_init_generator: torch.Generator
    pg_action_rng: np.random.Generator
    train_episode_rng: np.random.Generator
    tie_break_rng: np.random.Generator


@dataclass(frozen=True)
class EvalStreams:
    """Common-random-numbers evaluation streams keyed solely by episode_idx."""

    episode_idx: int
    start_rng: np.random.Generator
    dynamics_rng: np.random.Generator


def make_training_streams(seed: int) -> TrainingStreams:
    """Create independent training RNG streams from a master integer seed.

    Child stream spawn order (fixed per Section 11.1):
      1. env_dynamics_rng
      2. agent_exploration_rng
      3. pg_parent_ss -> split into (torch_init_ss, pg_action_ss)
      4. train_episode_rng
      5. tie_break_rng
    """
    root_ss = np.random.SeedSequence(int(seed))
    child_env, child_exp, child_pg_parent, child_ep, child_tie = root_ss.spawn(5)
    torch_init_ss, pg_action_ss = child_pg_parent.spawn(2)

    # Mask to signed 63-bit integer so torch.Generator.manual_seed accepts it safely across platforms.
    raw_u64 = int(torch_init_ss.generate_state(1, dtype=np.uint64)[0])
    torch_init_seed = raw_u64 & ((1 << 63) - 1)
    torch_init_generator = torch.Generator(device="cpu").manual_seed(torch_init_seed)

    return TrainingStreams(
        seed=int(seed),
        env_dynamics_rng=np.random.default_rng(child_env),
        agent_exploration_rng=np.random.default_rng(child_exp),
        torch_init_seed=torch_init_seed,
        torch_init_generator=torch_init_generator,
        pg_action_rng=np.random.default_rng(pg_action_ss),
        train_episode_rng=np.random.default_rng(child_ep),
        tie_break_rng=np.random.default_rng(child_tie),
    )


def make_eval_streams(
    episode_idx: int,
    start_seed_base: int = 100000,
    dynamics_seed_base: int = 200000,
) -> EvalStreams:
    """Create common-random-numbers evaluation RNG streams for episode_idx.

    Streams depend only on episode_idx (never on method or training seed) so that
    scenario pairing holds across all methods and seeds.
    """
    ep_idx = int(episode_idx)
    start_rng = np.random.default_rng(np.random.SeedSequence(int(start_seed_base) + ep_idx))
    dynamics_rng = np.random.default_rng(np.random.SeedSequence(int(dynamics_seed_base) + ep_idx))
    return EvalStreams(
        episode_idx=ep_idx,
        start_rng=start_rng,
        dynamics_rng=dynamics_rng,
    )


def _to_canonical_numpy(value: Any) -> np.ndarray:
    """Convert numpy array or torch Tensor into a contiguous little-endian ndarray."""
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    if arr.dtype.byteorder == ">" or (
        arr.dtype.byteorder == "=" and np.little_endian is False and arr.dtype.itemsize > 1
    ):
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    elif arr.dtype.byteorder == "=" and arr.dtype.itemsize > 1:
        arr = arr.astype(arr.dtype.newbyteorder("<"), copy=False)
    return np.ascontiguousarray(arr)


def canonical_array_hash(named_items: Iterable[tuple[str, Any]]) -> str:
    """Compute canonical SHA-256 over sorted (name, array_or_tensor) pairs.

    For each entry sorted by name, hashes: name, dtype string, shape, and
    contiguous little-endian raw bytes.
    """
    hasher = hashlib.sha256()
    for name, value in sorted(named_items, key=lambda kv: kv[0]):
        arr = _to_canonical_numpy(value)
        dtype_tag = arr.dtype.str.encode("utf-8")
        shape_tag = repr(tuple(int(d) for d in arr.shape)).encode("utf-8")
        raw_bytes = arr.tobytes(order="C")

        name_bytes = name.encode("utf-8")
        hasher.update(len(name_bytes).to_bytes(4, "little"))
        hasher.update(name_bytes)
        hasher.update(len(dtype_tag).to_bytes(4, "little"))
        hasher.update(dtype_tag)
        hasher.update(len(shape_tag).to_bytes(4, "little"))
        hasher.update(shape_tag)
        hasher.update(len(raw_bytes).to_bytes(8, "little"))
        hasher.update(raw_bytes)
    return hasher.hexdigest()


def compute_sha256_file(path: str | Path) -> str:
    """Return hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load JSON configuration from disk."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def configure_torch_determinism() -> None:
    """Set CPU single-threaded deterministic execution for PyTorch operations."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
