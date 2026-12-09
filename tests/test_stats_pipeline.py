"""Statistical uncertainty, pairing, and bootstrap reproducibility tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.experiments.ablations import run_ablations
from src.experiments.evaluate import run_evaluation
from src.experiments.failure_analysis import run_failure_analysis
from src.experiments.plot_results import generate_all_plots
from src.experiments.rng_utils import load_config
from src.experiments.stats_utils import (
    compute_across_seed_t_ci,
    compute_bootstrap_summaries,
)
from src.experiments.train import run_training
from src.experiments.tune import run_tuning


def test_across_seed_t_ci_hand_computed_and_zero_variance() -> None:
    scores = [2.0, 4.0, 6.0, 8.0, 10.0]
    res = compute_across_seed_t_ci(scores, confidence_level=0.95, t_critical_override=2.7764)
    expected_sd = np.sqrt(10.0)
    expected_se = expected_sd / np.sqrt(5.0)
    assert res["mean"] == pytest.approx(6.0)
    assert res["sd"] == pytest.approx(expected_sd)
    assert res["ci_low"] == pytest.approx(6.0 - 2.7764 * expected_se)
    assert res["ci_high"] == pytest.approx(6.0 + 2.7764 * expected_se)

    zero_var = compute_across_seed_t_ci([9.64, 9.64, 9.64, 9.64, 9.64], t_critical_override=2.7764)
    assert zero_var["sd"] == 0.0
    assert zero_var["ci_low"] == pytest.approx(9.64)
    assert zero_var["ci_high"] == pytest.approx(9.64)


def test_paired_episode_bootstrap_and_hierarchical_independence() -> None:
    rng = np.random.default_rng(123)
    ep_base = rng.normal(loc=5.0, scale=4.0, size=100)

    # Method A and Method B share identical scenario variation, with exact +1.5 offset
    scores = {
        "dp": {
            "original": np.tile(ep_base, (5, 1)),
            "var_dynamics": np.tile(ep_base - 2.0, (5, 1)),
        },
        "q_learning": {
            "original": np.tile(ep_base - 1.5, (5, 1)),
            "var_dynamics": np.tile(ep_base - 3.5, (5, 1)),
        },
    }

    summary = compute_bootstrap_summaries(
        scores,
        n_resamples=500,
        bootstrap_seed=999999,
        confidence_level=0.95,
    )

    # Paired episode difference dp - q_learning must have exact zero-width CI [1.5, 1.5]
    diff_orig = summary["pairwise_method_diffs"]["original"]["dp_minus_q_learning"]
    assert diff_orig["point_diff"] == pytest.approx(1.5)
    assert diff_orig["episode_only_bootstrap"]["ci_low"] == pytest.approx(1.5)
    assert diff_orig["episode_only_bootstrap"]["ci_high"] == pytest.approx(1.5)
    assert diff_orig["hierarchical_bootstrap"]["ci_low"] == pytest.approx(1.5)
    assert diff_orig["hierarchical_bootstrap"]["ci_high"] == pytest.approx(1.5)
    assert diff_orig["hierarchical_bootstrap"]["includes_zero"] is False

    # Within-method delta var_dynamics - original must have exact zero-width CI [-2.0, -2.0]
    delta_dp = summary["variant_deltas"]["dp"]["var_dynamics"]
    assert delta_dp["point_delta"] == pytest.approx(-2.0)
    assert delta_dp["episode_only_bootstrap"]["ci_low"] == pytest.approx(-2.0)
    assert delta_dp["episode_only_bootstrap"]["ci_high"] == pytest.approx(-2.0)

    # Reproducibility check with identical bootstrap_seed
    summary_repeat = compute_bootstrap_summaries(
        scores,
        n_resamples=500,
        bootstrap_seed=999999,
        confidence_level=0.95,
    )
    assert summary == summary_repeat


def test_hierarchical_bootstrap_independent_method_seeds() -> None:
    # Each method has identical seed-level spread [0, 1, 2, 3, 4] and zero episode variance.
    # If seeds were wrongly paired across methods, diff CI would collapse to [0, 0].
    # With independent method-level seed resampling, diff CI must be strictly wider than 0.
    seed_vals = np.array([0.0, 1.0, 2.0, 3.0, 4.0])[:, None]
    mat = np.repeat(seed_vals, 20, axis=1)
    scores = {
        "q_learning": {"original": mat.copy()},
        "reinforce": {"original": mat.copy()},
    }
    summary = compute_bootstrap_summaries(scores, n_resamples=1000, bootstrap_seed=42)
    diff = summary["pairwise_method_diffs"]["original"]["q_learning_minus_reinforce"]
    hi = diff["hierarchical_bootstrap"]
    assert hi["ci_low"] < -0.5
    assert hi["ci_high"] > 0.5
    assert hi["includes_zero"] is True


def test_quick_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
    src_cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "experiment_config.json")
    out_dir = tmp_path / "results_quick"
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"

    src_cfg["quick_mode"]["output_dir"] = str(out_dir)
    src_cfg["quick_mode"]["checkpoints_dir"] = str(ckpt_dir)
    src_cfg["quick_mode"]["figures_dir"] = str(fig_dir)
    src_cfg["quick_mode"]["q_episodes"] = 12
    src_cfg["quick_mode"]["pg_episodes"] = 6
    src_cfg["quick_mode"]["eval_episodes"] = 4
    src_cfg["quick_mode"]["bootstrap_resamples"] = 50

    tmp_cfg_path = tmp_path / "experiment_config.json"
    with open(tmp_cfg_path, "w", encoding="utf-8") as f:
        json.dump(src_cfg, f, indent=2)

    tune_log = run_tuning(tmp_cfg_path, quick=True)
    assert (out_dir / "tuning_log.json").exists()
    assert "q_learning" in tune_log and "reinforce" in tune_log

    train_res = run_training(tmp_cfg_path, quick=True)
    assert len(train_res["seeds"]) == 2
    assert (out_dir / "training_logs.csv").exists()
    assert (out_dir / "coverage_summary.csv").exists()
    assert (out_dir / "system_info.json").exists()

    eval_res = run_evaluation(tmp_cfg_path, quick=True)
    assert eval_res["n_episodes_per_seed_per_condition"] == 4
    with open(out_dir / "freeze_verification.json", "r", encoding="utf-8") as f:
        fv = json.load(f)
    assert fv["all_verified"] is True
    assert fv["total_episodes_evaluated"] == 3 * 2 * 4 * 4

    run_failure_analysis(
        results_csv=out_dir / "eval_episodes.csv",
        steps_csv=out_dir / "eval_steps.csv",
        config_path=tmp_cfg_path,
        checkpoints_dir=ckpt_dir,
        output_path=out_dir / "failures.json",
        quick=True,
    )
    assert (out_dir / "failures.json").exists()

    ab_df = run_ablations(tmp_cfg_path, quick=True)
    assert not ab_df.empty
    assert (out_dir / "ablation_summary.csv").exists()

    fig_paths = generate_all_plots(tmp_cfg_path, quick=True)
    assert len(fig_paths) == 9
    for p in fig_paths:
        assert p.exists() and p.stat().st_size > 0

