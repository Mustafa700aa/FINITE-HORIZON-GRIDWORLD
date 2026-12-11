# Team Contributions Log

**Project:** Fall 2026 AIE322 Advanced Machine Learning — Gridworld RL + Optional Robustness Bonus
**Configuration SHA-256:** `a6e506c61edc64fae96671adc9b7ccd6e66a87795eb606ae093843cf10da5ffe` (`configs/experiment_config.json`)
**Role source:** Aligned with the Team Contribution Table in `REPORT.md` / `Files/Gridworld_Report_Final.pdf`.

## Assigned Roles, Modules, and Verified Artifacts

| # / Student (ID) | Role & Owned Modules | Tests, Experiments & Figures | Report Sections & Recorded Evidence |
|---|---|---|---|
| **1. Mostafa Hossin Mohamed** (`23101483`) | REINFORCE approach and supporting training components (`src/agents/pg_agent.py`, `src/experiments/rng_utils.py`, `src/experiments/tune.py`). | PG initialization reproducibility and RNG-stream independence (`tests/test_interface.py`, `tests/test_agents_freeze.py`); tuning log `results/tuning_log.json`; 5 PG checkpoints; ablations A5–A7. | Sections 3.3 & 6. Verified artifacts include the PG/RNG/tuning modules, passing tuning candidates on seeds `[11,12,13]`, and A5–A7 rows in `results/ablation_summary.csv`. |
| **2. Ahmed Elsaadny Tawfek** (`23101349`) | Training, evaluation, and performance analysis (`src/experiments/train.py`, `src/experiments/evaluate.py`, `src/experiments/stats_utils.py`). | Statistical-pipeline and freeze tests; 6,000-episode evaluation; `results/bootstrap_ci.json`; `figures/fig5_baseline_comparison.png`; `figures/fig6_bonus_robustness_comparison.png`. | Section 5 and Robustness Bonus analysis. Verified artifacts include the full training/evaluation pipeline, 15/15 matching freeze hashes, and 10,000 paired hierarchical bootstrap resamples. |
| **3. Nourhan Ahmed Ahmed** (`23101496`) | Game environment and MDP design (`src/env/gridworld.py`, `configs/experiment_config.json`). | `tests/test_gridworld.py`; independent oracle `tests/reference_impl.py`; BFS connectivity and route proofs; `figures/fig1_gridworld_map_and_mdp.png`. | Sections 1–2. Verified artifacts include the exact transition kernel, 20,800-state oracle parity, the 10/10/18-step route proofs, and the N=10,000 stochastic chi-square check. |
| **4. Roaya Aly Elsayed Aly** (`23101391`) | Dynamic Programming approach and implementation (`src/agents/base_agent.py`, `src/agents/dp_agent.py`). | DP correctness and freeze checks; 5 seed-indexed planner runs; `results/dp_horizon_diagnostics.csv`; `results/dp_seed_comparison.json`; `figures/fig2_dp_planning_progress.png`; ablation A8. | Section 3.1 and DP analysis in Section 5. Verified artifacts include max Bellman residual `0.0 < 1e-12`, `<1e-9` reference parity, Monte Carlo `var_dynamics` parity, and A8 reward-sensitivity rows. |
| **5. Malak Ibrahim Anwar** (`23101487`) | Q-Learning approach and implementation (`src/agents/td_agent.py`, empirical coverage logging). | TD zero-bootstrap and freeze tests; 5 Q-Learning checkpoints; `results/coverage_summary.csv`; ablations A1–A4. | Section 3.2 and TD coverage/ablation analysis in Sections 4–5. Verified artifacts include 10,000 training episodes per seed, 27.78% active / 39.36% reachable coverage, and A1–A4 rows. |
| **6. Ali Hassan Mahmoud** (`23101422`) | Visualizations, failure analysis, and documentation (`src/env/visualizer.py`, `src/experiments/failure_analysis.py`, `src/experiments/plot_results.py`, `README.md`, `REPORT.md`). | Pipeline smoke tests; `results/failures.json`; Figures 3, 4, 7, and 8; `figures/demo_trajectories.gif`; interactive GUI (`src/env/gui.py`, `tests/test_gui.py`). | Sections 4, 5, and 7, plus README/report assembly. Verified artifacts include 12 replay-verified failure/degradation traces and all final visual deliverables. |


## Cross-Cutting Contribution Evidence

| Student (ID) | Design | Implementation | Testing | Analysis | Final Presentation |
|---|---|---|---|---|---|
| **Mostafa Hossin Mohamed** (`23101483`) | REINFORCE architecture, learned baseline, entropy/advantage normalization, and RNG stream design. | `pg_agent.py`, `rng_utils.py`, and `tune.py`. | PG reproducibility, freeze-hash, and RNG independence tests. | REINFORCE tuning, ablations A5–A7, and robustness interpretation. | Explains REINFORCE, RNG reproducibility, and tuning decisions. |
| **Ahmed Elsaadny Tawfek** (`23101349`) | Held-out evaluation protocol, seed/episode uncertainty separation, and paired bootstrap design. | `train.py`, `evaluate.py`, and `stats_utils.py`. | `test_stats_pipeline.py` and SHA-256 freeze verification. | Baseline, robustness, pairwise-difference, and ranking analysis. | Explains evaluation scale, statistics, freeze verification, and Bonus results. |
| **Nourhan Ahmed Ahmed** (`23101496`) | 6×6 map, finite-horizon state/action/reward/termination rules, and transition model. | `gridworld.py` and `configs/experiment_config.json`. | BFS, transition, reward, horizon, and oracle-parity tests. | Environment trade-off, route returns, and state-space interpretation. | Explains the MDP, map invariants, and environment API. |
| **Roaya Aly Elsayed Aly** (`23101391`) | Finite-horizon Bellman equations, backward-induction scope, and DP seed/tie-break interpretation. | `base_agent.py` and `dp_agent.py`. | DP reference parity, rollout equality, Bellman residual, and freeze tests. | DP diagnostics, planning horizon behavior, and A8 reward sensitivity. | Explains DP planning, diagnostics, and exactness checks. |
| **Malak Ibrahim Anwar** (`23101487`) | Q-Learning update, exploration schedule, state representation, and coverage metrics. | `td_agent.py` and training coverage logging. | Zero-bootstrap, spatial/augmented representation, and freeze tests. | Q-Learning coverage, ablations A1–A4, and `var_start` failure analysis. | Explains Q-Learning updates, exploration, coverage, and tabular robustness. |
| **Ali Hassan Mahmoud** (`23101422`) | Visualization/inspection design, failure-trace presentation, and report information architecture. | `visualizer.py`, `failure_analysis.py`, `plot_results.py`, and `gui.py`. | Pipeline smoke tests, exact replay checks, and GUI controller tests. | Failure/degradation traces, figures, and cross-method discussion. | Explains visual deliverables, failure cases, and the interactive GUI. |

## Verification Record

- Frozen-policy evaluation: `results/freeze_verification.json` records `15/15` matching pre/post SHA-256 hashes across 6,000 episodes.
- Failure/degradation analysis: `results/failures.json` records 12 replay-verified primary cases.
- Full test-suite execution record: `results/test_results.txt` — **26/26 tests passed in 99.99 s** on Python 3.12.10 / pytest 9.0.3.
