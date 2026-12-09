"""Statistical uncertainty, paired bootstrap, and comparison utilities (Section 13.2).

Separately computes and labels:
  A. Across-seed t-confidence intervals (training variability, n=5).
  B. Across-episode paired bootstrap (evaluation-scenario variability, m=100).
  C. Combined hierarchical bootstrap (independent seed resampling within method +
     shared episode-index resampling across methods and conditions).
  Direct confidence intervals for pairwise method differences and within-method
  variant-vs-Original deltas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def compute_across_seed_t_ci(
    seed_scores: np.ndarray | list[float],
    confidence_level: float = 0.95,
    t_critical_override: float | None = None,
) -> dict[str, Any]:
    """Compute across-seed mean, sample SD (ddof=1), and exact t-CI."""
    arr = np.asarray(seed_scores, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("seed_scores must be non-empty.")
    mean_val = float(np.mean(arr))
    if n == 1 or bool(np.all(arr == arr[0])):
        return {
            "n_seeds": n,
            "mean": mean_val,
            "sd": 0.0,
            "se": 0.0,
            "t_critical": 0.0 if n == 1 else float(
                t_critical_override
                if t_critical_override is not None
                else stats.t.ppf((1.0 + confidence_level) / 2.0, df=n - 1)
            ),
            "ci_low": mean_val,
            "ci_high": mean_val,
        }

    sd_val = float(np.std(arr, ddof=1))
    se_val = sd_val / float(np.sqrt(n))
    if t_critical_override is not None:
        t_crit = float(t_critical_override)
    else:
        t_crit = float(stats.t.ppf((1.0 + confidence_level) / 2.0, df=n - 1))
    margin = t_crit * se_val
    return {
        "n_seeds": n,
        "mean": mean_val,
        "sd": sd_val,
        "se": se_val,
        "t_critical": t_crit,
        "ci_low": mean_val - margin,
        "ci_high": mean_val + margin,
    }


def _percentile_ci(samples: np.ndarray, confidence_level: float = 0.95) -> tuple[float, float, float]:
    alpha = 1.0 - confidence_level
    q_low = 100.0 * (alpha / 2.0)
    q_high = 100.0 * (1.0 - alpha / 2.0)
    low, high = np.percentile(samples, [q_low, q_high])
    return float(np.mean(samples)), float(low), float(high)


def compute_bootstrap_summaries(
    scores_by_method_condition: dict[str, dict[str, np.ndarray]],
    n_resamples: int = 10000,
    bootstrap_seed: int = 999999,
    confidence_level: float = 0.95,
    baseline_condition: str = "original",
) -> dict[str, Any]:
    """Compute episode-only paired bootstrap and combined hierarchical bootstrap CIs.

    Args:
        scores_by_method_condition:
            Mapping ``method -> condition -> ndarray`` of shape ``(n_seeds, m_episodes)``.
            Within every method, ``n_seeds`` and ``m_episodes`` are consistent across
            conditions, and ``m_episodes`` is identical across all methods.
    """
    methods = sorted(scores_by_method_condition.keys())
    if not methods:
        raise ValueError("scores_by_method_condition must not be empty.")
    conditions = sorted(scores_by_method_condition[methods[0]].keys())

    m_episodes = int(scores_by_method_condition[methods[0]][conditions[0]].shape[1])
    for m in methods:
        n_s = scores_by_method_condition[m][conditions[0]].shape[0]
        for c in conditions:
            shape = scores_by_method_condition[m][c].shape
            if shape != (n_s, m_episodes):
                raise ValueError(
                    f"Inconsistent shape for ({m}, {c}): expected {(n_s, m_episodes)}, got {shape}."
                )

    root_ss = np.random.SeedSequence(int(bootstrap_seed))
    ep_ss, *method_ss_list = root_ss.spawn(1 + len(methods))
    ep_rng = np.random.default_rng(ep_ss)
    ep_indices = ep_rng.integers(0, m_episodes, size=(int(n_resamples), m_episodes))

    seed_indices_by_method: dict[str, np.ndarray] = {}
    for m, m_ss in zip(methods, method_ss_list):
        n_s = int(scores_by_method_condition[m][conditions[0]].shape[0])
        m_rng = np.random.default_rng(m_ss)
        seed_indices_by_method[m] = m_rng.integers(0, n_s, size=(int(n_resamples), n_s))

    rep_arange = np.arange(int(n_resamples))[:, None]

    # Store full replicate vectors so deltas and pairwise differences preserve exact pairing
    ep_only_replicates: dict[tuple[str, str], np.ndarray] = {}
    hier_replicates: dict[tuple[str, str], np.ndarray] = {}

    for m in methods:
        s_idx = seed_indices_by_method[m]
        for c in conditions:
            mat = np.asarray(scores_by_method_condition[m][c], dtype=np.float64)
            # per_seed_ep_means: (n_resamples, n_seeds)
            per_seed_ep_means = mat[:, ep_indices].mean(axis=2).T
            ep_only_replicates[(m, c)] = per_seed_ep_means.mean(axis=1)
            hier_replicates[(m, c)] = per_seed_ep_means[rep_arange, s_idx].mean(axis=1)

    single_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    for m in methods:
        single_summaries[m] = {}
        for c in conditions:
            mat = np.asarray(scores_by_method_condition[m][c], dtype=np.float64)
            point_estimate = float(mat.mean(axis=1).mean())
            ep_mean, ep_lo, ep_hi = _percentile_ci(ep_only_replicates[(m, c)], confidence_level)
            hi_mean, hi_lo, hi_hi = _percentile_ci(hier_replicates[(m, c)], confidence_level)
            single_summaries[m][c] = {
                "point_estimate": point_estimate,
                "episode_only_bootstrap": {
                    "boot_mean": ep_mean,
                    "ci_low": ep_lo,
                    "ci_high": ep_hi,
                },
                "hierarchical_bootstrap": {
                    "boot_mean": hi_mean,
                    "ci_low": hi_lo,
                    "ci_high": hi_hi,
                },
            }

    # Within-method variant vs baseline deltas
    variant_deltas: dict[str, dict[str, dict[str, Any]]] = {}
    if baseline_condition in conditions:
        for m in methods:
            variant_deltas[m] = {}
            base_mat = np.asarray(scores_by_method_condition[m][baseline_condition], dtype=np.float64)
            for c in conditions:
                if c == baseline_condition:
                    continue
                var_mat = np.asarray(scores_by_method_condition[m][c], dtype=np.float64)
                point_delta = float(var_mat.mean(axis=1).mean() - base_mat.mean(axis=1).mean())
                ep_delta = ep_only_replicates[(m, c)] - ep_only_replicates[(m, baseline_condition)]
                hi_delta = hier_replicates[(m, c)] - hier_replicates[(m, baseline_condition)]
                ep_mean, ep_lo, ep_hi = _percentile_ci(ep_delta, confidence_level)
                hi_mean, hi_lo, hi_hi = _percentile_ci(hi_delta, confidence_level)
                variant_deltas[m][c] = {
                    "point_delta": point_delta,
                    "episode_only_bootstrap": {
                        "boot_mean": ep_mean,
                        "ci_low": ep_lo,
                        "ci_high": ep_hi,
                        "includes_zero": bool(ep_lo <= 0.0 <= ep_hi),
                    },
                    "hierarchical_bootstrap": {
                        "boot_mean": hi_mean,
                        "ci_low": hi_lo,
                        "ci_high": hi_hi,
                        "includes_zero": bool(hi_lo <= 0.0 <= hi_hi),
                    },
                }

    # Direct pairwise method differences per condition
    pairwise_method_diffs: dict[str, dict[str, dict[str, Any]]] = {}
    for c in conditions:
        pairwise_method_diffs[c] = {}
        for i in range(len(methods)):
            for j in range(i + 1, len(methods)):
                m_a = methods[i]
                m_b = methods[j]
                key = f"{m_a}_minus_{m_b}"
                point_a = float(scores_by_method_condition[m_a][c].mean(axis=1).mean())
                point_b = float(scores_by_method_condition[m_b][c].mean(axis=1).mean())
                ep_diff = ep_only_replicates[(m_a, c)] - ep_only_replicates[(m_b, c)]
                hi_diff = hier_replicates[(m_a, c)] - hier_replicates[(m_b, c)]
                ep_mean, ep_lo, ep_hi = _percentile_ci(ep_diff, confidence_level)
                hi_mean, hi_lo, hi_hi = _percentile_ci(hi_diff, confidence_level)
                pairwise_method_diffs[c][key] = {
                    "point_diff": point_a - point_b,
                    "episode_only_bootstrap": {
                        "boot_mean": ep_mean,
                        "ci_low": ep_lo,
                        "ci_high": ep_hi,
                        "includes_zero": bool(ep_lo <= 0.0 <= ep_hi),
                    },
                    "hierarchical_bootstrap": {
                        "boot_mean": hi_mean,
                        "ci_low": hi_lo,
                        "ci_high": hi_hi,
                        "includes_zero": bool(hi_lo <= 0.0 <= hi_hi),
                    },
                }

    return {
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(bootstrap_seed),
        "confidence_level": float(confidence_level),
        "single": single_summaries,
        "variant_deltas": variant_deltas,
        "pairwise_method_diffs": pairwise_method_diffs,
    }
