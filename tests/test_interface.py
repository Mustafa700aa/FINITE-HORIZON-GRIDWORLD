"""Interface, encoding, feature vector, variant isolation, and RNG stream tests (M1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.env.gridworld import (
    GridworldEnv,
    compute_feature_vector,
    decode_state,
    encode_state,
    resolve_env_config,
)
from src.experiments.rng_utils import load_config, make_eval_streams, make_training_streams

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment_config.json"


@pytest.fixture(scope="module")
def full_cfg() -> dict:
    return load_config(CONFIG_PATH)


def test_encode_decode_bijection_all_7344_ids() -> None:
    seen_tuples: set[tuple[int, int, int, int]] = set()
    for sid in range(7344):
        r, c, m, t = decode_state(sid)
        assert 0 <= r < 6
        assert 0 <= c < 6
        assert 0 <= m < 4
        assert 0 <= t <= 50
        assert encode_state(r, c, m, t) == sid
        seen_tuples.add((r, c, m, t))
    assert len(seen_tuples) == 7344

    with pytest.raises(ValueError):
        decode_state(-1)
    with pytest.raises(ValueError):
        decode_state(7344)


def test_feature_vector_shape_dtype_and_semantics(full_cfg: dict) -> None:
    cfg = resolve_env_config(full_cfg["environment"], full_cfg["variants"]["original"])

    # Exhaustively check shape, dtype, and range across all 7344 states
    for sid in range(7344):
        r, c, m, t = decode_state(sid)
        fv = compute_feature_vector(r, c, m, t, cfg)
        assert fv.shape == (18,)
        assert fv.dtype == np.float32
        assert np.all(np.isfinite(fv))
        assert np.all((fv[0:6] >= 0.0) & (fv[0:6] <= 1.0))
        assert np.all((fv[6:8] >= -1.0) & (fv[6:8] <= 1.0))
        assert fv[8] in (0.0, 1.0)
        assert np.all(np.isin(fv[9:17], [0.0, 1.0]))
        assert 0.0 <= fv[17] <= 1.0

    # Check m==3 disables remaining-gem flag and zeroes nearest gem deltas
    fv_m3 = compute_feature_vector(2, 3, 3, 25, cfg)
    assert fv_m3[2] == 1.0 and fv_m3[3] == 1.0
    assert fv_m3[6] == 0.0 and fv_m3[7] == 0.0 and fv_m3[8] == 0.0
    assert fv_m3[17] == pytest.approx(0.5)

    # Tie-break check: from (0,0), dist to C1=(1,4) is 5, dist to C2=(4,1) is 5 -> C1 chosen
    fv_tie = compute_feature_vector(0, 0, 0, 50, cfg)
    assert fv_tie[6] == pytest.approx((1 - 0) / 5.0)
    assert fv_tie[7] == pytest.approx((4 - 0) / 5.0)
    assert fv_tie[8] == 1.0

    # Neighbor wall/OOB and hazard flags at (1, 1):
    # Up=(0,1) floor, Right=(1,2) hazard, Down=(2,1) wall, Left=(1,0) floor
    fv_nbr = compute_feature_vector(1, 1, 0, 50, cfg)
    assert list(fv_nbr[9:13]) == [0.0, 0.0, 1.0, 0.0]
    assert list(fv_nbr[13:17]) == [0.0, 1.0, 0.0, 0.0]


def test_variant_interface_compatibility_and_no_leakage(full_cfg: dict) -> None:
    for idx, vname in enumerate(["original", "var_start", "var_dynamics", "var_reward"]):
        eval_streams = make_eval_streams(idx)
        env = GridworldEnv(
            full_cfg["environment"],
            full_cfg["variants"][vname],
            dynamics_rng=eval_streams.dynamics_rng,
        )
        obs, info = env.reset(start_rng=eval_streams.start_rng)
        assert set(obs.keys()) == {"state_id", "feature_vector"}
        assert isinstance(obs["state_id"], int)
        assert 0 <= obs["state_id"] < 7344
        assert obs["feature_vector"].shape == (18,)
        assert obs["feature_vector"].dtype == np.float32
        assert "variant" not in info
        assert "gem_bonus" not in info
        assert "transition_probs" not in info

        obs2, _, _, _, info2 = env.step(1)
        assert obs2["feature_vector"].shape == (18,)
        assert "variant" not in info2
        assert "gem_bonus" not in info2
        assert "transition_probs" not in info2


def test_invalid_horizon_and_missing_rng_rejected(full_cfg: dict) -> None:
    env_orig = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["original"])
    for bad_h in [0, -1, 51, True, 10.5, "10"]:
        with pytest.raises(ValueError):
            env_orig.reset(horizon=bad_h)  # type: ignore[arg-type]

    env_start = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["var_start"])
    with pytest.raises(ValueError, match="start_rng"):
        env_start.reset()

    env_dyn = GridworldEnv(full_cfg["environment"], full_cfg["variants"]["var_dynamics"])
    env_dyn.reset()
    with pytest.raises(ValueError, match="dynamics_rng"):
        env_dyn.step(1)


def test_rng_reproducibility_and_pg_stream_independence(full_cfg: dict) -> None:
    def run_rollout(ep_idx: int) -> list[tuple]:
        s = make_eval_streams(ep_idx)
        env = GridworldEnv(
            full_cfg["environment"],
            full_cfg["variants"]["var_dynamics"],
            dynamics_rng=s.dynamics_rng,
        )
        env.reset()
        trace = []
        for a in [1, 2, 1, 2, 1, 2]:
            obs, rew, term, trunc, info = env.step(a)
            trace.append((obs["state_id"], rew, term, trunc, info["actual_dir"], info["event"]))
            if term or trunc:
                break
        return trace

    assert run_rollout(7) == run_rollout(7)

    # Verify torch_init_generator and pg_action_rng are independent child streams
    streams_a = make_training_streams(42)
    streams_b = make_training_streams(42)
    assert streams_a.torch_init_seed == streams_b.torch_init_seed
    t_a = torch.randn(10, generator=streams_a.torch_init_generator)
    t_b = torch.randn(10, generator=streams_b.torch_init_generator)
    assert torch.equal(t_a, t_b)

    # Consuming from torch_init_generator must not perturb pg_action_rng
    streams_c = make_training_streams(42)
    u_a = streams_a.pg_action_rng.random(5)
    u_c = streams_c.pg_action_rng.random(5)
    assert np.array_equal(u_a, u_c)
