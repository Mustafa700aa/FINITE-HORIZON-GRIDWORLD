# AIE322 Advanced Machine Learning Project Report: Finite-Horizon Gridworld RL and Held-Out Robustness

**Course:** AIE322 Advanced Machine Learning (Alamein International University, Faculty of Computer Science & Engineering)  
**Repository Configuration:** `configs/experiment_config.json` (SHA-256: `a6e506c61edc64fae96671adc9b7ccd6e66a87795eb606ae093843cf10da5ffe`)  
**Verification Status:** All **26/26** unit, GUI, and end-to-end smoke tests passed (archived in `results/test_results.txt`); 15/15 SHA-256 policy-freeze checks verified across 6,000 held-out test episodes; 12/12 primary failure and robustness-degradation traces replay-verified.

---

## 1. Project Objective and Game Description

### 1.1 Objective
This project builds an exact finite-horizon 2D Gridworld Markov Decision Process (MDP) in Python from scratch without external RL libraries and conducts a controlled comparative study of three reinforcement learning paradigms:

1. **Dynamic Programming (DP):** Exact Finite-Horizon Value Iteration via backward induction.
2. **Temporal-Difference (TD):** Off-policy Tabular Q-Learning.
3. **Policy Gradient (PG):** On-policy REINFORCE with a learned neural value baseline.

After training and tuning exclusively on the **Original** deterministic environment, all learned policies are frozen (verified via canonical SHA-256 hashing) and evaluated on 6,000 held-out episodes spanning the Original baseline and three single-factor unseen environment variants (`var_start`, `var_dynamics`, `var_reward`) for the Optional Robustness Bonus challenge.

### 1.2 Frozen 6×6 Gridworld Map and Reachability
The environment is a 6×6 grid (36 cells), zero-indexed `(row, col)` with row increasing South and column increasing East. Entity coordinates remain strictly invariant across Original and all three bonus variants:

| Symbol | Entity | Count | Coordinates `(row, col)` | Environment Behavior |
|---|---|---:|---|---|
| `S` | Start | 1 | `(0, 0)` | Fixed initial cell in `original`, `var_dynamics`, `var_reward`; ordinary floor after reset. `var_start` samples uniformly from the 24 valid `{S} ∪ Floor` cells. |
| `G` | Goal | 1 | `(5, 5)` | Terminal success; reward `+10.00`, `terminated=True`. |
| `C1` | Gem 1 | 1 | `(1, 4)` | Sets bit 0 of mask `m`; first pickup grants `gem_bonus + step` (`+1.96` in Original, `+0.06` in `var_reward`). |
| `C2` | Gem 2 | 1 | `(4, 1)` | Sets bit 1 of mask `m`; first pickup grants `gem_bonus + step`. |
| `#` | Wall | 5 | `(0, 2)`, `(1, 5)`, `(2, 1)`, `(2, 2)`, `(4, 3)` | Impassable obstacle; colliding agent stays in place, receives `-0.10`, and consumes one step. |
| `X` | Hazard | 4 | `(1, 2)`, `(2, 4)`, `(3, 1)`, `(4, 4)` | Lethal trap; reward `-5.00`, `terminated=True` (failure). |
| `.` | Floor | 23 | Remaining 23 cells | Traversable floor; step reward `-0.04`. |

BFS verification in `tests/test_gridworld.py` confirms that all 13 special cells are pairwise disjoint, all 27 safe cells (`S`, `.`, `C1`, `C2`, `G`) form one 4-connected component, and all 24 valid `var_start` cells reach `G` with a maximum shortest-path distance of **11 steps** (attained at `(0, 1)`). In the `(r, c, m)` state space from `(0, 0, 0)`:

- **Direct goal route (0 gems, 10 steps):** `(0,0) → (1,0) → … → (5,0) → (5,1) → … → (5,5)`, undiscounted return `9.64`.
- **C2-only route (1 gem, 10 steps):** `(0,0) → … → (4,0) → (4,1)[C2] → (4,2) → (5,2) → … → (5,5)`, undiscounted return `11.64` (`9.74` in `var_reward`).
- **Both-gems route (2 gems, 18 steps):** detours after `C2` via `(4,2) → (3,2) → (3,3) → (2,3) → (1,3) → (1,4)[C1]` and returns via `(1,3) → (2,3) → (3,3) → (3,4) → (3,5) → (4,5) → (5,5)[G]`, undiscounted return `13.32` (`9.52` in `var_reward`).

This map induces a nontrivial trade-off: collecting `C1` yields `+2.00` gross bonus in Original (outweighing 8 extra steps), but routes through hazard-adjacent corridors bordering `(2, 4)` and `(4, 4)` and becomes suboptimal under `var_reward` (`9.52 < 9.74`).

![Figure 1: Frozen 6x6 Gridworld Map, Shortest Routes, and MDP Transition Dynamics](figures/fig1_gridworld_map_and_mdp.png)

---

## 2. State, Action, Transition, Reward, and Termination Design

### 2.1 Formal Finite-Horizon MDP
We model the game as an exact finite-horizon MDP $\mathcal{M} = \langle \mathcal{X}, \mathcal{A}, O, \gamma, H \rangle$ with horizon $H = 50$ and discount factor $\gamma = 0.99$.

- **Spatial-Collectible Configuration:** $x = (r, c, m)$ where $r, c \in \{0, \dots, 5\}$ and collectible bitmask $m \in \{0, 1, 2, 3\}$ (bit 0 = `C1`, bit 1 = `C2`), giving $|\mathcal{X}| = 6 \times 6 \times 4 = 144$. Excluding 5 walls and 5 terminal cells (`G` + 4 `X`), there are $26 \times 4 = 104$ non-terminal decision configurations $\mathcal{X}_{\text{nt}}$.
- **Augmented Markov State and Bijective ID:** $s = (x, t)$ with remaining horizon $t \in \{0, \dots, 50\}$. The bijective state encoder maps:
  $$\text{encode}(r, c, m, t) = ((6r + c) \cdot 4 + m) \cdot 51 + t \in \{0, \dots, 7343\}$$
  yielding 7,344 total IDs and $104 \times 50 = 5,200$ active non-terminal decision states ($t \ge 1$).
- **Actions:** $\mathcal{A} = \{0: \text{Up } (-1,0),\; 1: \text{Right } (0,+1),\; 2: \text{Down } (+1,0),\; 3: \text{Left } (0,-1)\}$.
- **18-D Feature Vector $\phi(s) \in \mathbb{R}^{18}$ (used by REINFORCE):** normalized coordinates `(r/5, c/5)`, binary gem flags `(m&1, m&2)`, goal deltas `((5-r)/5, (5-c)/5)`, Manhattan-nearest remaining gem deltas (tie-break `C1` first; `0` if `m==3`), remaining-gem indicator `1[m!=3]`, 4 neighbor wall/OOB flags `(U,R,D,L)`, 4 neighbor hazard flags `(U,R,D,L)`, and normalized remaining horizon `t/50`.

### 2.2 Uncollapsed Transition Model and Strict Reward Precedence
Both `step()` and `get_transition_outcomes()` invoke one shared pure kernel `_compute_transition_outcomes(x, t, a, cfg)` returning uncollapsed outcomes $O(x, t, a) = \{(p_o, x'_o, r_o, \text{terminated}_o, \text{truncated}_o)\}$ summing to $1$. Under `original`, `var_start`, and `var_reward`, transitions are deterministic ($p_{\text{intended}} = 1.0$). Under `var_dynamics`, $p_{\text{intended}} = 0.70$ and perpendicular slips (`Up/Down -> (Left, Right)`, `Left/Right -> (Up, Down)`) each occur with probability $0.15$ without probability redistribution on wall/OOB collisions.

| Priority | Trigger | Next Configuration | Original / `var_start` / `var_dynamics` | `var_reward` | End Flags (`terminated` / `truncated`) |
|---:|---|---|---:|---:|---|
| 1 | Out-of-bounds or Wall `#` | `(r, c, m)` | `-0.10` | `-0.10` | `False` / `t_next == 0` |
| 2 | Goal `G` at `(5, 5)` | `(5, 5, m)` | `+10.00` | `+10.00` | `True` / `False` |
| 3 | Hazard `X` | `(r_c, c_c, m)` | `-5.00` | `-5.00` | `True` / `False` |
| 4 | First-time `C1` pickup | `(1, 4, m \| 1)` | `+1.96` | `+0.06` | `False` / `t_next == 0` |
| 5 | First-time `C2` pickup | `(4, 1, m \| 2)` | `+1.96` | `+0.06` | `False` / `t_next == 0` |
| 6 | Floor, `S`, or collected gem | `(r_c, c_c, m)` | `-0.04` | `-0.04` | `False` / `t_next == 0` |

### 2.3 Environment Step Pseudocode and Finite-Horizon Bellman Equations
```text
STEP(x=(r,c,m), t, action, cfg, rng):
  1. Build dist = [(1.0, action)] if deterministic else [(intended, action), (perp_1, a_p1), (perp_2, a_p2)]
  2. Sample actual_dir via one uniform draw u ~ Uniform[0,1) using inverse-CDF (no draw if deterministic)
  3. (r_c, c_c) = (r, c) + DELTA[actual_dir];  t_next = t - 1
  4. Resolve (x', reward, terminated) by strict priority 1..6 above
  5. truncated = (NOT terminated) AND (t_next == 0)
  6. Return obs(x', t_next), reward, terminated, truncated, info
```

The exact finite-horizon Bellman optimality equations solved by backward induction are:
$$V_0(x) = 0 \;\;\forall x, \qquad V_t(x_{\text{term}}) = 0 \;\;\forall t,$$
$$Q_t(x, a) = \sum_{o \in O(x, t, a)} p_o \Big[ r_o + \gamma (1 - d_o) V_{t-1}(x'_o) \Big], \qquad V_t(x) = \max_{a \in \mathcal{A}} Q_t(x, a),$$
where $d_o = \mathbb{I}[\text{terminated}_o \lor \text{truncated}_o]$ enforces zero continuation value upon termination or horizon exhaustion.

---

## 3. Algorithm Descriptions and Key Update Equations

### 3.1 Finite-Horizon Value Iteration (Dynamic Programming)
Implemented in `src/agents/dp_agent.py`. Planning operates strictly on the Original deterministic model across $t = 1, \dots, 50$ (50 sweeps $\times$ 104 non-terminal configurations $\times$ 4 actions = 20,800 exact Bellman backups). Optimal policies tie-break uniformly among actions within `1e-12` of $V_t(x)$ using `tie_break_rng`. Because DP is deterministic given $\mathcal{M}$, $V_t$ is invariant across seeds `[42, 101, 202, 303, 404]` ($V_{50}(0,0,0) = 11.531161$); seed indices affect only the 1,239 tied decision entries (`dp_seed_comparison.json` records 629–671 differing entries vs. seed 42 across the remaining 4 seeds). DP performs exact model-based planning rather than episodic learning.

### 3.2 Tabular Q-Learning
Implemented in `src/agents/td_agent.py`. Maintains $Q \in \mathbb{R}^{7344 \times 4}$ (`state_mode="augmented"` default) or $\mathbb{R}^{144 \times 4}$ (`state_mode="spatial"` ablation) initialized to zero. For every transition $(s, a, r, s', \text{terminated}, \text{truncated})$:
$$d = \mathbb{I}[\text{terminated} \lor \text{truncated}], \qquad Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ r + \gamma (1 - d) \max_{a'} Q(s', a') - Q(s, a) \Big].$$
Exploration decays exponentially per episode: $\varepsilon_k = \max(\varepsilon_{\min}, \varepsilon_0 \cdot \lambda^k)$ with $\alpha = 0.15$, $\gamma = 0.99$, $\varepsilon_0 = 1.0$, $\lambda = 0.9994$, $\varepsilon_{\min} = 0.05$. Greedy evaluation selects $\arg\max_a Q(s, a)$ with lowest-index fallback (action `0: Up` on unvisited zero rows).

### 3.3 REINFORCE with Learned Value Baseline
Implemented in `src/agents/pg_agent.py` using pure PyTorch MLPs (`Linear(18, 64) → Tanh → Linear(64, 64) → Tanh → Linear(64, 4|1)`) with explicit orthogonal weight initialization (hidden gain $\sqrt{2}$, policy output $0.01$, value output $1.0$, zero biases) seeded from a dedicated child generator. Every batch of $B = 10$ episodes collects $N = \sum_b T_b$ transitions with discounted returns $G_k = \sum_{j=0}^{T-1-k} \gamma^j r_{k+j}$ and batch-standardized advantages (`ddof=0`):
$$A_k = G_k - V_\psi(\phi(s_k)).\text{detach}(), \qquad \hat{A}_k = \frac{A_k - \mu_A}{\sigma_A + 10^{-8}},$$
$$\mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{N} \sum_{k=1}^N \log \pi_\theta(a_k \mid \phi(s_k)) \hat{A}_k - \beta_{\text{ent}} \frac{1}{N} \sum_{k=1}^N \mathcal{H}(\pi_\theta(\cdot \mid \phi(s_k))),$$
$$\mathcal{L}_{\text{value}}(\psi) = \frac{1}{N} \sum_{k=1}^N \big(V_\psi(\phi(s_k)) - G_k\big)^2,$$
optimized separately via Adam (`policy_lr=5e-4`, `value_lr=1e-3`, gradient clipping `0.5`, $\beta_{\text{ent}} = 0.01$). Training actions are sampled via inverse-CDF over softmax probabilities using NumPy `pg_action_rng`; evaluation uses greedy `argmax(logits)` under `torch.no_grad()`.

### 3.4 Method-Specific Differences

| Aspect | Dynamic Programming | Tabular Q-Learning | REINFORCE + Baseline |
|---|---|---|---|
| **Model access** | Yes; exact `get_transition_outcomes()` | No (model-free interaction) | No (model-free interaction) |
| **Paradigm** | Exact finite-horizon planning | Off-policy value-based TD | On-policy policy gradient |
| **Agent input** | `(x, t)` via model & frozen lookup | `obs["state_id"]` (7,344 rows) | 18-D `obs["feature_vector"]` |
| **Training unit** | 50 backward sweeps (20,800 backups) | 10,000 episodes (≤500k steps) | 6,000 episodes (600 batch updates) |
| **Seed effect** | Tie-breaking only (`1,239` ties) | Exploration randomness | Network init & action sampling |
| **Unseen states** | Exact planned lookup (`100%` covered) | Deterministic action-`0` (`Up`) fallback | Continuous neural generalization |

---

## 4. Implementation Structure and Training Setup

### 4.1 Software Architecture and Reproducibility
All hyperparameters, map coordinates, seeds, and evaluation settings reside in `configs/experiment_config.json` (SHA-256 `a6e506c61edc64fae96671adc9b7ccd6e66a87795eb606ae093843cf10da5ffe`). No global `np.random.*` or `random.*` calls are used: `src/experiments/rng_utils.py` derives independent child streams via `SeedSequence` (`env_dynamics_rng`, `agent_exploration_rng`, split `torch_init_generator` and `pg_action_rng`, `train_episode_rng`, `tie_break_rng`). Experiments ran on Windows 11 (`AMD64`, 4 CPU threads, Python 3.12.10, NumPy 2.5.1, Pandas 3.0.3, SciPy 1.18.0, PyTorch 2.13.0+cpu; `results/system_info.json`).

### 4.2 Pre-Registered Tuning (`results/tuning_log.json`)
Tuning used only Original and tuning seeds `[11, 12, 13]` under the pre-registered criterion that greedy rollouts reach `G` on all three tuning seeds:

- **Q-Learning Candidate 0 (`episodes=10000`):** Passed immediately (`3/3` success; mean greedy return `11.33`, mean length `16.33`; per-seed returns `11.38`, `11.30`, `11.30` in `15, 17, 17` steps; `168,372`, `184,410`, `175,080` training steps).
- **REINFORCE Candidate 0 (`episodes=6000, policy_lr=0.0005`):** Passed immediately (`3/3` success; mean greedy return `11.64`, length `10.0` across all 3 seeds; `96,618`, `87,586`, `93,758` training steps; `600` gradient updates).

### 4.3 Compute Cost and Empirical State Coverage (`results/coverage_summary.csv`)
Over the five final training seeds `[42, 101, 202, 303, 404]` on Original (3,670 forward-reachable non-terminal `(x, t)` states and 14,680 reachable `(s, a)` pairs):

| Method | Training Time (s) | Episodes | Total Steps | Updates / Backups | Unique `(x, t)` Visited | Active State Cov. (`5,200`) | Reachable State Cov. (`3,670`) | Base Config Cov. (`104`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DP** | `0.68 ± 0.10` | 0 | 0 | `20,800` backups | `5,200` (planned) | `100.0%` | `100.0%` (model) | `104 / 104` |
| **Q-Learning** | `11.73 ± 1.21` | `10,000` | `165,138 ± 10,971` | `165,138` TD updates | `1,444.4 ± 25.9` | `27.78 ± 0.50%` | `39.36 ± 0.70%` | `52.4 / 104` |
| **REINFORCE** | `49.65 ± 7.33` | `6,000` | `99,767 ± 12,268` | `600` PG updates | `1,201.0 ± 18.0` | `23.10 ± 0.35%` | `32.73 ± 0.49%` | `40.4 / 104` |

Q-Learning also visited `4,206.4` unique `(s, a)` pairs (`20.22%` of active pairs; `28.65%` of reachable pairs).

---

## 5. Evaluation Protocol, Results, and Comparative Analysis

### 5.1 Held-Out Protocol, Freeze Verification, and Planning/Learning Diagnostics
Each of the 15 checkpoints (`3 methods × 5 seeds`) was frozen and evaluated across 4 conditions × 100 episodes (`6,000` total episodes: `1,500` Original + `4,500` bonus variants) using paired common-random-numbers streams (`start_seed_base=100000`, `dynamics_seed_base=200000`). Canonical SHA-256 verification (`results/freeze_verification.json`) confirmed **`15/15` pre-evaluation hashes equaled post-evaluation hashes (`all_verified: true`)**.

- **DP Diagnostics (`fig2`):** `V_t(0,0,0)` stays negative through $t=4$, jumps to `+1.73` at $t=5$ (when `C2` is reachable), jumps to `+10.71` at $t=10$ (C2+Goal, undiscounted `11.64`), and reaches its plateau `+11.531161` at $t=18$ (both-gems route, undiscounted `13.32`). Max Bellman backup residual is `0.0` (`< 1e-12`), independent reference oracle agreement is `< 1e-9`, and deterministic rollout discounted return equals $V_{50}(0,0,0)$ to floating-point precision.
- **TD & PG Learning Curves (`fig3`):** Q-Learning achieves its first greedy-monitor goal success at episode `1,080` on average (`800–1,400`), with exploratory return asymptoting near `10.2–10.5` due to residual $\varepsilon_{\min}=0.05$ noise while its greedy policy stays at `11.30–11.46`. REINFORCE reaches first greedy success later (mean episode `1,860`, range `1,700–2,200`) with higher mid-training variance across seeds before locking onto the `11.64` 10-step C2 corridor by episode ~3,100.

![Figure 2: Dynamic Programming Backward Induction Diagnostics](figures/fig2_dp_planning_progress.png)

![Figure 3: Q-Learning and REINFORCE Learning Curves](figures/fig3_learning_curves.png)

![Figure 4: Learned Greedy Policies and Value Heatmaps at t=50](figures/fig4_learned_policies_and_values.png)

### 5.2 Original Baseline Results and Uncertainty Separation

| Condition / Method | Mean Return | Across-Seed SD | Across-Seed 95% t-CI (`df=4`) | Ep-Only Boot 95% CI | Hierarchical Boot 95% CI | Success (%) | Mean Length | Rank |
|---|---:|---:|---|---|---|---|---:|---:|
| **Original — DP** | **13.32** | `0.00` | `[13.32, 13.32]` | `[13.32, 13.32]` | `[13.32, 13.32]` | **100.0%** | `18.00` | **1** |
| **Original — REINFORCE** | **11.64** | `0.00` | `[11.64, 11.64]` | `[11.64, 11.64]` | `[11.64, 11.64]` | **100.0%** | `10.00` | **2** |
| **Original — Q-Learning** | **11.39** | `0.06` | `[11.32, 11.46]` | `[11.39, 11.39]` | `[11.34, 11.43]` | **100.0%** | `15.40` | **3** |

Because Original is deterministic, within-seed SD across the 100 episodes is zero (episode-only bootstrap intervals have zero width); uncertainty for Q-Learning stems solely from training-seed variability (seeds `42, 101, 202, 303, 404` yield returns `11.46, 11.40, 11.40, 11.30, 11.38` with `0.60` mean collisions). Direct pairwise hierarchical bootstrap CIs confirm DP beats REINFORCE (`+1.68`, `[+1.68, +1.68]`) and Q-Learning (`+1.93`, `[+1.89, +1.98]`), and REINFORCE beats Q-Learning (`+0.25`, `[+0.21, +0.30]`).

![Figure 5: Original Baseline Return and Success Comparison](figures/fig5_baseline_comparison.png)

### 5.3 Robustness Bonus: Four-Condition Performance, Deltas, and Ranking Shifts

| Condition | Method | Mean Return | Across-Seed 95% t-CI | Hier. Boot 95% CI | $\Delta\text{Return}$ vs Orig (Hier. CI) | Success (%) | $\Delta\text{Success}$ (pp) | Length | Rank |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| **`var_start`** | **DP** | **13.44** | `[13.44, 13.44]` | `[13.43, 13.46]` | `+0.12` (`[+0.11, +0.14]`) | **100.0%** | `0.0` | `14.90` | **1** |
| **`var_start`** | **REINFORCE** | **6.78** | `[4.60, 8.96]` | `[4.98, 8.44]` | `-4.86` (`[-6.66, -3.20]`) | **76.6%** | `-23.4` (`[-35.2, -12.2]`) | `8.81` | **2** |
| **`var_start`** | **Q-Learning** | **-0.94** | `[-1.01, -0.87]` | `[-2.28, +0.42]` | `-12.33` (`[-13.67, -10.96]`) | **24.0%** | `-76.0` (`[-84.0, -68.0]`) | `31.65` | **3** |
| **`var_dynamics`** | **Q-Learning** | **4.23** | `[3.33, 5.13]` | `[3.01, 5.41]` | `-7.16` (`[-8.36, -5.99]`) | **57.0%** | `-43.0` (`[-50.6, -35.6]`) | `17.40` | **1*** |
| **`var_dynamics`** | **REINFORCE** | **4.06** | `[3.98, 4.14]` | `[2.52, 5.61]` | `-7.58` (`[-9.12, -6.03]`) | **56.8%** | `-43.2` (`[-53.0, -33.4]`) | `12.31` | **2*** |
| **`var_dynamics`** | **DP** | **-0.42** | `[-0.51, -0.33]` | `[-1.59, +0.83]` | `-13.74` (`[-14.91, -12.49]`) | **18.2%** | `-81.8` (`[-89.0, -74.2]`) | `17.77` | **3** |
| **`var_reward`** | **REINFORCE** | **9.74** | `[9.74, 9.74]` | `[9.74, 9.74]` | `-1.90` (`[-1.90, -1.90]`) | **100.0%** | `0.0` | `10.00` | **1** |
| **`var_reward`** | **DP** | **9.52** | `[9.52, 9.52]` | `[9.52, 9.52]` | `-3.80` (`[-3.80, -3.80]`) | **100.0%** | `0.0` | `18.00` | **2** |
| **`var_reward`** | **Q-Learning** | **9.49** | `[9.42, 9.56]` | `[9.44, 9.53]` | `-1.90` (`[-1.90, -1.90]`) | **100.0%** | `0.0` | `15.40` | **3** |

\* *Pairwise statistical note:* Under `var_dynamics`, the direct pairwise difference `q_learning - reinforce` is `+0.17` return (hierarchical 95% CI `[-1.62, +1.96]`, includes `0`) and `+0.2 pp` success (CI `[-11.0, +11.4]`, includes `0`), so the difference between Q-Learning and REINFORCE under stochastic dynamics is **not statistically resolved at 95% confidence**, whereas both decisively outperform DP (`dp - q_learning`: `-4.65`, CI `[-6.21, -3.04]`; `dp - reinforce`: `-4.49`, CI `[-6.11, -2.81]`). Under `var_reward`, REINFORCE strictly outperforms both DP (`+0.22`) and Q-Learning (`+0.25`), while `dp - q_learning` (`+0.032`) has an episode-only CI `[+0.032, +0.032]` excluding zero but a hierarchical CI `[-0.012, +0.080]` including zero.

![Figure 6: Four-Condition Robustness Comparison and Paired Deltas](figures/fig6_bonus_robustness_comparison.png)

### 5.4 Hyperparameter, Representation, and Reward-Design Ablations (`results/ablation_summary.csv`, `fig8`)
Run on Original with tuning seeds `[11, 12, 13]` (and exact DP for A8):

- **A1 (Q-Learning $\alpha \in \{0.05, 0.15, 0.5\}$):** Lower $\alpha=0.05$ improves return and lowers variance (`11.47 ± 0.01`, `13.33` steps) vs. `0.15` (`11.33 ± 0.05`, `16.33` steps) and `0.50` (`11.15 ± 0.21`, `21.33` steps).
- **A2 (Q-Learning $\varepsilon$-decay $\in \{0.999, 0.9994, 0.9998\}$):** Faster decay `0.999` achieves `11.42 ± 0.03` (`15.0` steps, `36.57%` reachable state coverage) vs. slower `0.9998` (`11.20 ± 0.05`, `20.0` steps, `40.78%` coverage).
- **A3 (Q-Learning Budget `{2500, 5000, 10000}`):** Reachable-state coverage saturates by 5,000 episodes (`38.87% → 38.94% → 38.94%`), showing fixed-start exploration stays confined to the learned corridor once $\varepsilon$ decays.
- **A4 (Q-Learning Representation `augmented` vs `spatial`):** Collapsing time (`144` spatial-gem states vs `7,344`) jumps greedy performance from `11.33 ± 0.05` (`16.33` steps) to optimal stationary C2 return **`11.64 ± 0.00` (`10.0` steps)** with `47.48%` reachable-state projection coverage.
- **A5–A7 (REINFORCE Baseline, Entropy `{0, 0.01, 0.05}`, Time Feature):** All tested REINFORCE variants reach `11.64 ± 0.00` (`10.0` steps) by 6,000 episodes on deterministic Original; disabling the baseline slightly reduces compute time (`56.7s` vs `72.4s`), while higher entropy (`0.05`) modestly increases state coverage (`34.60%` vs `33.12%`).
- **A8 (DP Reward Sensitivity):** Under `step=-0.04`, optimal DP collects `C2` only for `gem_bonus ∈ {0.10, 0.50, 1.00}` (`V_50 = 8.89, 9.27, 9.75`, `10` steps) and transitions to collecting both `C1 + C2` at `gem_bonus ∈ {2.00, 4.00}` (`V_50 = 11.53, 15.26`, `18` steps). Raising step penalty to `step=-0.20` pushes this phase transition higher: `gem_bonus = 2.00` reverts to `C2` only (`10` steps, return `10.20`), collecting both gems only at `gem_bonus = 4.00` (`18` steps, return `14.60`).

![Figure 8: Ablations A1-A8 Summary](figures/fig8_ablations.png)

### 5.5 Failure and Robustness-Degradation Analysis (`results/failures.json`, `fig7`)
All 12 archived traces passed exact step-by-step replay verification (`all_replays_verified: true`). Key representative cases:

1. **Unseen-State Generalization Timeout (`Case 1`, Q-Learning seed 42, `var_start`, ep 0):** Starting at unseen `(0, 4, 0, 50)` (`start_state_visited=False`), all 50 steps hit unvisited states (`Q = [0, 0, 0, 0]`). Lowest-index tie-breaking repeatedly picks `action=0 (Up)` into the top OOB boundary (`50` collisions), terminating by `timeout_truncation` at return `-5.00` vs. paired Original `11.46`. Across all 500 `var_start` episodes, Q-Learning sees `start_state_visited = 4.0%`, `26.35` collisions/episode, and `265` timeouts + `115` hazards (`24.0%` success).
2. **Unseen-State Hazard Collision (`Case 2`, REINFORCE seed 42, `var_start`, ep 0):** Starting at unseen `(0, 4, 0, 50)`, REINFORCE moves `Down` toward `C1` (`(1, 4)`) and then `Down` into hazard `(2, 4)` at step 2 (`hazard_termination`, return `-3.04` vs. `11.64`). Yet across all 24 starts, REINFORCE averages only `5.09` collisions and achieves `76.6%` goal success despite visiting only `10.72%` of encountered states during training.
3. **Stochastic Slip into Hazard (`Case 3`, DP seed 42, `var_dynamics`, ep 0):** Intended `Down` slips `Right` or `Left` multiple times until stepping from `(3, 0)` intended `Down` into `Right` toward hazard `(3, 1)` at step 10 (`hazard_termination`, return `-5.48` vs. `13.32`). More broadly, DP's frozen Original path routes along the narrow corridor bordering hazards `(2, 4)` and `(4, 4)` to reach `C1` (`gem_c1_collected = 51.4%`), causing `409/500` (`81.8%`) hazard terminations in `var_dynamics`.
4. **Reward-Shift Degradation (`Case 6`, DP seed 42, `var_reward`, ep 0):** DP's frozen policy executes the exact 18-step `C2 + C1` detour (`goal_success`), dropping from `13.32` in Original to `9.52` (`-3.80` delta) because `C1` adds only `+0.06` net while costing 8 extra `-0.04` steps relative to REINFORCE's 10-step `C2`-only route (`9.74`).

![Figure 7: Verified Failure and Robustness-Degradation Trajectory Overlays](figures/fig7_failure_trajectories.png)

*(Animated side-by-side rollouts across Original and `var_dynamics` are archived in `figures/demo_trajectories.gif`.)*

### 5.6 Discussion
The experiments cleanly isolate how **information structure**, **state representation**, and **policy conservatism** govern performance across seen and unseen regimes:

- **Planning vs. Off-Policy TD vs. On-Policy PG on Original:** With full transition/reward model access, DP trivially discovers the global 18-step both-gems optimum (`13.32`), outperforming both model-free learners (`+1.68` over REINFORCE, `+1.93` over Q-Learning). Interestingly, both model-free agents converge to the shorter 10-step `C2`-only optimum (`11.64` / `11.39`) rather than the 18-step `C1` detour because finding the detour past central walls `#` and hazards `X` requires sustained deep exploration after collecting `C2`, whereas `C2` lies directly along the shortest safe path to `G`.
- **Coverage Limits and Tabular Brittleness (`var_start`):** In `var_start`, Q-Learning's `7,344`-row augmented table becomes a severe liability: because fixed-start training visits only `27.78%` of active states (`4%` of `t=50` start cells), `96%` of `var_start` episodes begin on unvisited zero rows that deterministically fire `Up`, dropping success from `100%` to `24.0%` (`-76.0 pp`). By contrast, REINFORCE's 18-D feature representation (`goal_delta`, `nearest_gem_delta`, local wall/hazard indicators) supports zero-shot spatial generalization (`76.6%` success; `q_learning - reinforce = -7.72`, CI `[-9.85, -5.62]`), trailing only DP (`100%`), which computed values over all `5,200` states offline.
- **Stochastic Hazard Exposure (`var_dynamics`):** Method rankings invert completely under stochastic transitions. DP plunges to `#3` (`18.2%` success, `-0.42` return) precisely because its deterministic optimum maximizes reward by threading a hazard-lined corridor to `C1` (`(2,4)` and `(4,4)`). Neither Q-Learning (`57.0%`, `4.23`) nor REINFORCE (`56.8%`, `4.06`) visits `C1` (`0.2%` and `0.0%`), inadvertently inheriting safer left/bottom paths and decisively outperforming DP by `+4.49` to `+4.65` return. Because their direct pairwise hierarchical CI (`[-1.62, +1.96]`) spans zero, Q-Learning and REINFORCE are statistically indistinguishable under `var_dynamics`.
- **Reward-Shift Sensitivity (`var_reward`):** REINFORCE rises to `#1` (`9.74`, `0.0` loss beyond `-1.90`) because its 10-step `C2` path remains optimal under `gem_bonus=0.10` (confirmed by ablation A8), whereas DP (`9.52`) wastes 8 steps on `C1`. Thus, an agent that under-explored to a simpler 1-gem heuristic proved structurally more robust to both stochastic dynamics and gem-bonus devaluation than the brittle deterministic global optimum.

---

## 6. Challenges, Limitations, Conclusion, and References

### 6.1 Challenges and Limitations
1. **Horizon Dimensionality vs. Empirical Coverage:** Augmenting spatial states `(r, c, m)` with `t ∈ {0..50}` multiplies tabular state space 51× (`144 → 7,344`), capping model-free active-state coverage at `27.78%` (Q-Learning) and `23.10%` (REINFORCE) and directly causing Q-Learning's `var_start` collapse.
2. **Unequal Computational Units:** DP operates via exact model sweeps (`0.68s`, `0` env steps), whereas Q-Learning (`11.73s`, `165k` steps) and REINFORCE (`49.65s`, `99.8k` steps, `600` gradient updates) learn via sampled trajectories; training time and step counts cannot be equated 1-to-1 with Bellman sweeps.
3. **DP Seed Interpretation:** Because DP values are deterministic given $\mathcal{M}$, the five DP seed runs measure only tie-breaking sensitivity (`1,239` tied states), which yields `0.0` variance on deterministic conditions and small tie-path variance (`SD = 0.072`) on `var_dynamics` rather than independent learning variance.
4. **Reward Sensitivity & Unmodeled Risks:** Deterministic planning optimizes purely for expected Original return, producing brittle hazard-adjacent policies when dynamics or reward schedules shift.

### 6.2 Conclusion
No single algorithm dominates all four conditions: **DP** achieves exact optimality (`13.32` Original, `13.44` `var_start`) whenever the transition model and rewards match deployment; **Q-Learning** learns quickly on fixed starts (`11.39`) and avoids the hazard-heavy `C1` detour under `var_dynamics` (`57.0%`, tied with REINFORCE at 95% CI) but suffers catastrophic tabular non-generalization under `var_start` (`24.0%`); and **REINFORCE with a learned baseline** achieves the best overall balance across unseen shifts (`11.64` Original, `76.6%` `var_start`, `56.8%` `var_dynamics`, and `#1` at `9.74` on `var_reward`), demonstrating the decisive advantage of relational feature representations under distribution shift.

### 6.3 References
1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
2. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
3. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.

---

## 7. Team Contribution Table

Full cross-cutting evidence and verification artifacts are archived in `TEAM_CONTRIBUTIONS.md`.

| # / Student (ID) | Role Description & Owned Modules | Verification Tests, Experiments & Figures | Report Sections & Current Status |
|---|---|---|---|
| **1. Mostafa Hossin Mohamed** (`23101483`) | Responsible for the REINFORCE approach and supporting training components (`src/agents/pg_agent.py`, `src/experiments/rng_utils.py`, `tune.py`) | PG init reproducibility & RNG checks, `tuning_log.json`, 5 PG checkpoints, ablations A5–A7 | Sections 3.3 & 6; code/tests/tuning verified (*oral rehearsal pending*). |
| **2. Ahmed Elsaadny Tawfek** (`23101349`) | Responsible for coordinating model training, evaluation, and performance analysis (`train.py`, `evaluate.py`, `stats_utils.py`) | `tests/test_stats_pipeline.py`, 6,000-episode eval, `freeze_verification.json`, `bootstrap_ci.json`, `fig5`, `fig6` | Section 5 & Robustness Bonus; code/tests/eval verified (*oral rehearsal pending*). |
| **3. Nourhan Ahmed Ahmed** (`23101496`) | Responsible for the game environment and overall MDP design (`src/env/gridworld.py`, `configs/experiment_config.json`) | `tests/test_gridworld.py`, `tests/reference_impl.py`, BFS proofs, `fig1_gridworld_map_and_mdp.png` | Sections 1–2; code/tests/fig verified (*oral rehearsal pending*). |
| **4. Roaya Aly Elsayed Aly** (`23101391`) | Responsible for the Dynamic Programming approach and its implementation (`src/agents/base_agent.py`, `src/agents/dp_agent.py`) | `tests/test_agents_freeze.py`, `tests/test_interface.py`, 5 DP checkpoints, `fig2_dp_planning_progress.png`, ablation A8 | Section 3.1 & DP diagnostics; code/tests/fig verified (*oral rehearsal pending*). |
| **5. Malak Ibrahim Anwar** (`23101487`) | Responsible for the Q-learning approach and its implementation (`src/agents/td_agent.py`, empirical coverage logging) | TD zero-bootstrap & freeze tests, 5 TD checkpoints, `coverage_summary.csv`, ablations A1–A4 | Section 3.2 & TD coverage/ablations; code/tests verified (*oral rehearsal pending*). |
| **6. Ali Hassan Mahmoud** (`23101422`) | Responsible for project visualizations, results presentation, and supporting analysis (`visualizer.py`, `failure_analysis.py`, `plot_results.py`, `README.md`) | End-to-end smoke test, `failures.json`, `fig3`, `fig4`, `fig7`, `fig8`, `demo_trajectories.gif`, `REPORT.md` | Sections 4, 7 & report assembly; code/figs/replay verified (*oral rehearsal pending*). |
