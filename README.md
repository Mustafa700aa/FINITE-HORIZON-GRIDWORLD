# AIE322 Gridworld Reinforcement Learning & Robustness Project

Implementation and reproducible experimental comparison of three from-scratch reinforcement learning paradigms—**Finite-Horizon Value Iteration (Dynamic Programming)**, **Tabular Q-Learning**, and **REINFORCE with a Learned Value Baseline**—in an exact finite-horizon 6×6 Gridworld Markov Decision Process (MDP), including the **Robustness Under Unseen Environment** bonus challenge across three single-factor held-out environment variants.

## Project Structure

```text
ADL_Project/
├── .gitignore                       # Ignores .venv, caches, results_quick, and OS/IDE temp files
├── .gitattributes                   # Consistent line endings and binary handling for GitHub
├── README.md
├── REPORT.md                        # Full technical report with verified experimental tables & figures
├── TEAM_CONTRIBUTIONS.md            # Six-member role mapping & verification evidence log
├── requirements.txt                 # Core Python dependencies (pygame optional)
├── configs/
│   └── experiment_config.json       # Single source of truth for map, rewards, seeds, and hyperparameters
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   ├── gridworld.py             # Resolved config, shared transition kernel, state encoding, 18-D features
│   │   ├── gui.py                   # Interactive Tkinter GUI for policy inspection & manual play
│   │   └── visualizer.py            # Grid map, policy/value heatmaps, failure overlays, trajectory GIF
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py            # Common frozen-policy & SHA-256 verification contract
│   │   ├── dp_agent.py              # Finite-Horizon Value Iteration by backward induction
│   │   ├── td_agent.py              # Tabular Q-Learning (augmented 7,344 and spatial 144 modes)
│   │   └── pg_agent.py              # REINFORCE with learned ValueNet baseline & orthogonal init
│   └── experiments/
│       ├── __init__.py
│       ├── rng_utils.py             # SeedSequence stream hierarchy & canonical SHA-256 hashing
│       ├── stats_utils.py           # Across-seed t-CIs, paired episode & hierarchical bootstrap CIs
│       ├── tune.py                  # Pre-registered escalation tuning on tuning seeds [11, 12, 13]
│       ├── train.py                 # Final training on Original across seeds [42, 101, 202, 303, 404]
│       ├── evaluate.py              # 6,000-episode frozen-policy evaluation & freeze verification
│       ├── failure_analysis.py      # Deterministic failure/degradation extraction & exact replay check
│       ├── ablations.py             # Ablations A1–A8 on tuning seeds / DP reward sensitivity
│       └── plot_results.py          # Generates figures/fig1..fig8 and figures/demo_trajectories.gif
├── tests/
│   ├── __init__.py
│   ├── reference_impl.py            # Independent oracle implementation (zero src/ imports)
│   ├── test_agents_freeze.py        # DP/MC parity, zero-bootstrap TD, PG init reproducibility, freeze hashes
│   ├── test_gridworld.py            # Map, BFS reachability, kernel parity, chi-square stochastic tests
│   ├── test_gui.py                  # Interactive GUI controller, replay parity, manual mode, Tk lifecycle
│   ├── test_interface.py            # 7,344 bijection, 18-D features, variant isolation, RNG streams
│   └── test_stats_pipeline.py       # t-CI, hierarchical bootstrap pairing, and --quick smoke test
├── checkpoints/                     # 15 trained checkpoints (3 methods x 5 seeds)
├── results/                         # Archived CSV/JSON logs, freeze hashes, bootstrap CIs, failure traces
└── figures/                         # Generated publication figures (fig1-fig8) & demo_trajectories.gif
```

## Setup

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the Full Pipeline

Run all stages from the repository root in the documented order:

```powershell
# 1. Run unit and end-to-end smoke tests
python -m pytest tests/ -v

# 2. Pre-registered tuning on Original using tuning seeds [11, 12, 13]
python -m src.experiments.tune --config configs/experiment_config.json

# 3. Train DP, Q-Learning, and REINFORCE across final seeds [42, 101, 202, 303, 404] on Original
python -m src.experiments.train --config configs/experiment_config.json

# 4. Evaluate all 15 frozen checkpoints across 4 conditions (6,000 episodes) + SHA-256 freeze checks
python -m src.experiments.evaluate --config configs/experiment_config.json

# 5. Extract and replay-verify failure and robustness-degradation traces
python -m src.experiments.failure_analysis --results results/eval_episodes.csv --steps results/eval_steps.csv

# 6. Run ablations A1-A8
python -m src.experiments.ablations --config configs/experiment_config.json

# 7. Generate all 8 figures and animated trajectory GIF
python -m src.experiments.plot_results --config configs/experiment_config.json
```

### Interactive GUI Inspector & Manual Play

Launch the Tkinter desktop GUI (uses standard-library `tkinter`, zero extra packages needed):

```powershell
python -m src.env.gui
```

The GUI supports:
- **Agents & Modes:** Switch between frozen **DP**, **Q-Learning**, **REINFORCE** (across seeds `[42, 101, 202, 303, 404]`), or **Manual Play** (arrow keys, `WASD`, or direction buttons).
- **Environment Variants & Presets:** Switch across `original`, `var_start`, `var_dynamics`, `var_reward`, click any valid cell to set a custom start, or replay verified cases directly from `results/failures.json`.
- **Overlays & Live Diagnostics:** Toggle Value Heatmaps and Greedy Policy Arrows for the active `(mask, remaining_t)`, inspect per-action Q-values / softmax probabilities, verify SHA-256 freeze status, and view the live step log. Pressing **Reset** always returns to the active scenario start and clears any clicked custom start.

### Quick Smoke Mode

Every pipeline script supports `--quick`, which uses tiny budgets and writes outputs exclusively to `results_quick/` without touching `results/`, `checkpoints/`, or `figures/`:

```powershell
python -m src.experiments.tune --config configs/experiment_config.json --quick
python -m src.experiments.train --config configs/experiment_config.json --quick
python -m src.experiments.evaluate --config configs/experiment_config.json --quick
python -m src.experiments.failure_analysis --results results_quick/eval_episodes.csv --steps results_quick/eval_steps.csv --quick
python -m src.experiments.ablations --config configs/experiment_config.json --quick
python -m src.experiments.plot_results --config configs/experiment_config.json --quick
```

## Key Verified Outputs

- **Test suite:** `python -m pytest tests/ -v` — **26/26 tests passed** covering BFS reachability, 20,800-state oracle parity, 10,000-sample stochastic chi-square validation, DP Monte Carlo parity, REINFORCE bitwise init reproducibility, SHA-256 freeze immutability, hierarchical bootstrap pairing, GUI replay parity, and end-to-end smoke execution. The latest verified run is archived in `results/test_results.txt`.
- **Freeze verification:** `results/freeze_verification.json` confirms `all_verified: true` across all 15 agents and 6,000 evaluation episodes.
- **Report:** See `REPORT.md` for all tables, uncertainty summaries, figures, ablations, and failure traces.
