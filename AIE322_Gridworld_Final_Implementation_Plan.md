# AIE322 Gridworld RL Project: Final Implementation Plan (V2.3)

**Project:** AIE322 Advanced Machine Learning: Gridworld RL + Optional Robustness Bonus  
**Source specification:** Fall 2026 AIE322 Advanced Machine Learning Project PDF  
**Document status:** Specification and planning document only. No code has been executed and no experimental results have been generated. Every numerical result in `REPORT.md` must be derived from actual, archived logs in `results/`.


## 1. Project Overview and Rubric Alignment

### 1.1 Objective

Build a 2D Gridworld as an exact finite-horizon Markov Decision Process (MDP) in Python. Implement three reinforcement-learning methods from scratch, without RL libraries:

1. **Dynamic Programming:** Finite-Horizon Value Iteration by backward induction.
2. **Temporal-Difference:** Tabular Q-Learning.
3. **Policy Gradient:** REINFORCE with a learned value baseline.

Compare the methods on the Original environment using a consistent evaluation protocol. Distinguish training-run variability from evaluation-scenario variability. Then execute the optional Robustness Bonus by testing strictly frozen policies, without retraining or replanning, on three single-factor held-out environment variants.

### 1.2 Rubric-to-Deliverable Mapping

| Course requirement | Marks | Planned deliverable and verification |
|---|---:|---|
| Design the game environment | 3 | Frozen 6x6 map with walls, hazards, two collectibles and a goal; formal finite-horizon MDP; transition-outcome model; map illustration; BFS reachability validation; step/reset pseudocode. |
| Implement environment and agents | 3 | Modular `src/` package with reset/step API; from-scratch DP, Q-Learning and REINFORCE with baseline; Matplotlib visualizations and trajectory GIF. |
| Agent evaluation | 2 | Five final training seeds; 100 held-out evaluation episodes per seed per condition; across-seed and across-episode uncertainty intervals; DP planning diagnostics; TD/PG learning curves; compute metrics; hyperparameter, representation and reward-design analysis. |
| Written report | 2 | `REPORT.md` with all seven required report components, labeled figures/tables and results populated only from real experiment outputs. |
| Team work | 2 | Six-role contribution log mapped to modules, tests, experiments, figures and report sections; evidence of each member's contribution across the required work domains. |
| Discussion | 3 | Evidence-based comparison of planning, off-policy TD and on-policy PG; horizon and coverage effects; representation generalization; robustness and failure analysis. |
| **Base total** | **15** | |
| Optional robustness bonus | Up to 5 | 3 methods x 5 seeds x 4 conditions x 100 episodes = 6,000 frozen-policy test episodes; SHA-256 freeze verification; paired baseline deltas; ranking-shift analysis; at least two evidence-based failure/robustness-degradation traces; reproducible evaluation code and data. |
| **Total with bonus** | **Up to 20** | |


## 2. Gridworld Map and Environment Design

### 2.1 Coordinates and frozen map

- Grid dimensions: 6 rows x 6 columns (36 cells).
- Coordinates are zero-indexed `(row, col)`. Row increases downward (North to South); column increases rightward (West to East).
- **Map invariance:** grid dimensions and all entity coordinates remain unchanged in Original and all three bonus variants.

| Symbol | Entity | Count | Coordinates `(row, col)` | Behavior |
|---|---|---:|---|---|
| S | Start | 1 | `(0,0)` | Fixed initial cell in Original, `var_dynamics` and `var_reward`; ordinary floor after reset. `var_start` samples from the 24 valid floor/start cells. |
| G | Goal | 1 | `(5,5)` | Reward +10.00; `terminated=True`; success. |
| C1 | Gem 1 | 1 | `(1,4)` | Bit 0 of mask `m`; first pickup gives `gem_bonus + step`. |
| C2 | Gem 2 | 1 | `(4,1)` | Bit 1 of mask `m`; first pickup gives `gem_bonus + step`. |
| # | Wall | 5 | `(0,2)`, `(1,5)`, `(2,1)`, `(2,2)`, `(4,3)` | Impassable; agent stays in place, receives -0.10 and consumes one step. |
| X | Hazard | 4 | `(1,2)`, `(2,4)`, `(3,1)`, `(4,4)` | Lethal; reward -5.00; `terminated=True`; failure. |
| . | Ordinary floor | 23 | All remaining cells | Step reward -0.04. |


```text
      col 0   col 1   col 2   col 3   col 4   col 5
    +-------+-------+-------+-------+-------+-------+
r 0 |   S   |   .   |   #   |   .   |   .   |   .   |
    +-------+-------+-------+-------+-------+-------+
r 1 |   .   |   .   |   X   |   .   |  C1   |   #   |
    +-------+-------+-------+-------+-------+-------+
r 2 |   .   |   #   |   #   |   .   |   X   |   .   |
    +-------+-------+-------+-------+-------+-------+
r 3 |   .   |   X   |   .   |   .   |   .   |   .   |
    +-------+-------+-------+-------+-------+-------+
r 4 |   .   |  C2   |   .   |   #   |   X   |   .   |
    +-------+-------+-------+-------+-------+-------+
r 5 |   .   |   .   |   .   |   .   |   .   |   G   |
    +-------+-------+-------+-------+-------+-------+
```

### 2.2 BFS validation (`tests/test_gridworld.py`)

1. Verify that all 13 special cells (1 S + 1 G + 2 collectibles + 5 walls + 4 hazards) are pairwise disjoint and in bounds, leaving exactly 23 ordinary floor cells.
2. Run BFS from `S=(0,0)` over the 4-connected safe-cell graph `{S, ., C1, C2, G}`, excluding walls and hazards. Assert that all 27 safe cells form one connected component.
3. Recompute and assert the following shortest-path lengths:
   - **Direct goal route, 0 gems, 10 steps:** `(0,0) > (1,0) > (2,0) > (3,0) > (4,0) > (5,0) > (5,1) > (5,2) > (5,3) > (5,4) > (5,5)`.
   - **C2-only route, 10 steps:** `(0,0) > (1,0) > (2,0) > (3,0) > (4,0) > (4,1)[C2] > (4,2) > (5,2) > (5,3) > (5,4) > (5,5)`.
   - **Both-gems route, 18 steps:** `(0,0) > (1,0) > (2,0) > (3,0) > (4,0) > (4,1)[C2] > (4,2) > (3,2) > (3,3) > (2,3) > (1,3) > (1,4)[C1] > (1,3) > (2,3) > (3,3) > (3,4) > (3,5) > (4,5) > (5,5)[G]`.
4. **Decision trade-off:** the displayed both-gems route is 8 steps longer than the direct route (18 vs. 10), passing around the central obstacle block. Its collectible reward therefore has to compensate for additional step costs. The corridors near `(3,4)` and C1 border hazards `(2,4)` and `(4,4)`, exposing deterministic hazard-adjacent routes to stochastic slips in `var_dynamics`.
5. **Valid `var_start` cells:** `{S}` plus the 23 ordinary floor cells = 24 cells. Exclude collectibles, goal, walls and hazards. Assert that every valid start can reach G and log the exact maximum BFS distance. The verified maximum is 11 steps, attained at `(0,1)`.

### 2.3 Step pseudocode and canonical configuration resolution

All runtime environment code uses one **resolved environment configuration**. Before constructing an environment, `_resolve_env_config(base_env_cfg, variant_cfg)` creates a deep copy of the base configuration and applies only the variant overrides:

- `start_mode` is overridden when present.
- `transition_probs` is replaced as a complete object when present.
- `variant_cfg.gem_bonus`, when present, overrides `resolved_cfg.rewards.gem_bonus`.
- All other rewards, coordinates, dimensions and horizon settings remain inherited from the base configuration.

The resolved configuration is validated once: transition probabilities are nonnegative and sum to 1 within `1e-12`; all coordinates are in bounds; and the grid entities are disjoint. Both `step()` and `get_transition_outcomes()` receive the same immutable resolved configuration. The kernel always reads the gem bonus from `cfg.rewards.gem_bonus`, not from a second variant-specific path.

```text
FUNCTION STEP(x=(r,c,m), t, action, cfg, rng):
    ASSERT 1 <= t <= cfg.max_steps
    ASSERT (r,c) NOT IN {Goal} U Hazards

    1. Read (intended, perp_1, perp_2) from cfg.transition_probs.
       (a_p1, a_p2) = PERP_PAIR[action]
       If perp_1 == 0 and perp_2 == 0:
           dist = [(1.0, action)]
       Else:
           dist = [(intended, action), (perp_1, a_p1), (perp_2, a_p2)]

    2. If the distribution is deterministic, draw nothing.
       Otherwise draw exactly one u ~ Uniform[0,1) from rng and select
       actual_dir by inverse-CDF sampling in the listed outcome order.

    3. (r_c, c_c) = (r,c) + DELTA[actual_dir]
       t_next = t - 1

    4. Resolve the event by strict priority:
       IF out_of_bounds(r_c,c_c) OR (r_c,c_c) IN Walls:
           x'=(r,c,m); reward=cfg.rewards.collision; terminated=False
       ELIF (r_c,c_c)==Goal:
           x'=(r_c,c_c,m); reward=cfg.rewards.goal; terminated=True
       ELIF (r_c,c_c) IN Hazards:
           x'=(r_c,c_c,m); reward=cfg.rewards.hazard; terminated=True
       ELIF (r_c,c_c)==C1 AND (m & 1)==0:
           x'=(r_c,c_c,m|1); reward=cfg.rewards.gem_bonus+cfg.rewards.step
           terminated=False
       ELIF (r_c,c_c)==C2 AND (m & 2)==0:
           x'=(r_c,c_c,m|2); reward=cfg.rewards.gem_bonus+cfg.rewards.step
           terminated=False
       ELSE:
           x'=(r_c,c_c,m); reward=cfg.rewards.step; terminated=False

    5. truncated = (NOT terminated) AND (t_next == 0)
    6. Return obs(x',t_next), reward, terminated, truncated, info
```

The `info` dictionary records the actual event and sampled direction, but never reveals the variant name or its configuration to an agent.


## 3. Formal Finite-Horizon MDP

All three agents use the same finite-horizon task definition:

`M = <X, A, O, gamma, H>`, with `H=50` and `gamma=0.99`.

### 3.1 States

- Spatial-collectible configuration: `x=(r,c,m)`, where `r,c in {0,...,5}` and `m in {0,1,2,3}`. Bit 0 records C1 collection; bit 1 records C2 collection. Thus `|X| = 6*6*4 = 144`.
- `X_term` contains configurations whose position is G or a hazard.
- `X_nt` contains 26 non-terminal traversable cells (S, 23 floors and two collectibles) times four masks = 104 decision configurations.
- Remaining horizon `t in {0,...,50}`. The augmented Markov state is `s=(x,t)`. The theoretical state-ID space has `144*51=7,344` IDs (0 through 7343); at most `104*50=5,200` are active non-terminal decision states.
- Every attempted action, including a wall bump, consumes one step. At `t=0`, the episode has ended and continuation value is zero.

### 3.2 Actions

`A = {0: Up (-1,0), 1: Right (0,+1), 2: Down (+1,0), 3: Left (0,-1)}`.

### 3.3 Transition outcome model `O(x,t,a)`

Represent the model as an explicit list:

`O(x,t,a) = {(p_o, x'_o, r_o, terminated_o, truncated_o)}` with `sum_o p_o = 1`.

- Original, `var_start` and `var_reward`: deterministic intended action with probability 1.
- `var_dynamics`: intended probability 0.70, perpendicular outcome 1 probability 0.15, and perpendicular outcome 2 probability 0.15.
- `PERP_PAIR`: Up -> (Left, Right); Down -> (Left, Right); Left -> (Up, Down); Right -> (Up, Down).
- If a sampled direction leads out of bounds or into a wall, do not redistribute its probability. The agent stays in place, receives -0.10 and consumes one step.
- Keep outcomes uncollapsed for DP backups. If collapsed `P(x'|x,a)` and conditional expected `R(x,a,x')` are exported for inspection, compute `R=(1/P)*sum_{o:x'_o=x'} p_o*r_o`.

### 3.4 Reward precedence (`gamma=0.99`)

| Priority | Trigger | Next configuration | Original / `var_start` / `var_dynamics` | `var_reward` | End flags (terminated / truncated) |
|---:|---|---|---:|---:|---|
| 1 | Out of bounds or wall | `(r,c,m)` | -0.10 | -0.10 | False / `t_next==0` |
| 2 | Goal | `(5,5,m)` | +10.00 | +10.00 | True / False |
| 3 | Hazard | `(r_c,c_c,m)` | -5.00 | -5.00 | True / False |
| 4 | First-time C1 pickup | `(1,4,m|1)` | +1.96 | +0.06 | False / `t_next==0` |
| 5 | First-time C2 pickup | `(4,1,m|2)` | +1.96 | +0.06 | False / `t_next==0` |
| 6 | Floor, S or collected gem | `(r_c,c_c,m)` | -0.04 | -0.04 | False / `t_next==0` |

The first-time collectible reward equals `gem_bonus + step`, so it is +1.96 in Original and +0.06 in `var_reward`. Terminal rewards (+10 and -5) do not include the step cost. A collision replaces, rather than adds to, the ordinary step cost.

### 3.5 Return and success definitions

- **Reported episode return:** the undiscounted sum of all rewards in the episode. This is the project's primary “average total reward per episode” metric and matches the course wording.
- **Discounted return:** `G_0 = sum_k gamma^k r_k`, also logged. It is used for DP validation; the discounted return of a deterministic Original-environment rollout under the DP policy must equal `V_50((0,0,0))` within numerical tolerance.
- **Success:** the episode reaches G, recorded as a goal event with `terminated=True`. Hazard termination and timeout truncation are failures. Apply this definition identically to all methods and conditions.

Illustrative undiscounted path returns, using the route lengths above:

| Route | Original return | `var_reward` return |
|---|---:|---:|
| Direct goal route, 10 steps, no gems | 9.64 | 9.64 |
| C2 pickup then goal, 10 steps | 11.64 | 9.74 |
| Both gems then goal, 18 steps | 13.32 | 9.52 |

These are arithmetic examples derived from the specified paths and rewards, not experimental results. In particular, the both-gems path includes the longer C1 detour; its return under `var_reward` is lower than the direct route by 0.12.

### 3.6 Finite-Horizon Bellman equations

```text
V_0(x) = 0 for all x
V_t(x_term) = 0 for all t

For t = 1,...,H and x in X_nt:
    Q_t(x,a) = sum_{o in O(x,t,a)} p_o * [r_o + gamma*(1-d_o)*V_{t-1}(x'_o)]
    V_t(x)   = max_a Q_t(x,a)
    d_o      = 1 if terminated_o or truncated_o else 0
```

This definition gives zero continuation value after goal/hazard termination and after horizon exhaustion.


## 4. Environment API and Observations

### 4.1 Contract (`src/env/gridworld.py`)

```python
class GridworldEnv:
    def __init__(self, env_cfg: dict, variant_cfg: dict,
                 dynamics_rng: np.random.Generator | None = None): ...
    def reset(self, start_pos=None, start_rng=None,
              horizon: int | None = None) -> tuple[dict, dict]: ...
    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]: ...
    def get_transition_outcomes(self, x, t, action) -> list[TransitionOutcome]: ...
    def render_ascii(self) -> str: ...
```

- `reset()` and `step()` return `obs = {"state_id": int, "feature_vector": np.ndarray}`. The feature array has shape `(18,)` and dtype `float32`.
- `reset()` uses `(0,0)` when `start_mode="fixed"`. When `start_mode="uniform"`, it samples uniformly from the 24 valid start cells using the supplied `start_rng`; raise an error if the RNG is missing. `horizon` defaults to 50 and is accepted only when `1 <= horizon <= 50`. It is used for DP horizon diagnostics; the state-ID encoding always uses 51 time slots.
- The constructor resolves and validates the environment/variant merge once. It stores an immutable canonical configuration. Both the sampled `step()` path and exact `get_transition_outcomes()` model use the same pure `_compute_transition_outcomes(x,t,action,resolved_cfg)` kernel.
- `info` contains `x`, `t`, `event`, `actual_dir`, `success`, and, when applicable, `transition_probability`. It never contains a variant name or variant parameters. Agents use only `obs`; evaluation/logging code may use `info`.
- **Interface compatibility:** observation shapes, state-ID range and action IDs 0..3 remain identical across all four conditions.

**Information note:** the encoded state and 18-D features represent the same task-relevant state variables (position, gem mask and remaining horizon). DP additionally has access to the known transition/reward model for planning; Q-Learning and REINFORCE learn from sampled interactions and do not receive that model as agent input. This is a method-specific information difference and must be stated in the report.

### 4.2 Bijective state ID

```text
encode(r,c,m,t) = ((r*6 + c)*4 + m)*51 + t   in {0,...,7343}

decode(id):
    t  = id % 51
    q1 = id // 51
    m  = q1 % 4
    q2 = q1 // 4
    r  = q2 // 6
    c  = q2 % 6
```

### 4.3 Fixed 18-D feature vector

Computed deterministically from `(r,c,m,t)` and the frozen map:

| Index | Feature | Formula | Range |
|---|---|---|---|
| 0 | Normalized row | `r/5` | [0,1] |
| 1 | Normalized column | `c/5` | [0,1] |
| 2 | Gem 1 collected | `1 if (m&1) else 0` | {0,1} |
| 3 | Gem 2 collected | `1 if (m&2) else 0` | {0,1} |
| 4 | Goal delta row | `(5-r)/5` | [0,1] |
| 5 | Goal delta column | `(5-c)/5` | [0,1] |
| 6 | Nearest remaining gem delta row | `(r_gem-r)/5`; Manhattan-nearest, tie-break C1 first; 0 if `m==3` | [-1,1] (map values [-0.8,0.8]) |
| 7 | Nearest remaining gem delta column | `(c_gem-c)/5`; 0 if `m==3` | [-1,1] (map values [-0.8,0.8]) |
| 8 | Any gem remains | `1 if m != 3 else 0` | {0,1} |
| 9-12 | Neighbor wall/OOB (U,R,D,L) | 1 if adjacent cell is out of bounds or a wall | {0,1} |
| 13-16 | Neighbor hazard (U,R,D,L) | 1 if adjacent in-bounds cell is a hazard | {0,1} |
| 17 | Normalized remaining horizon | `t/50` | [0,1] |

Agent usage:

- **DP:** uses `(x,t)` and `get_transition_outcomes()` for planning, then a frozen lookup policy.
- **Q-Learning:** uses `obs["state_id"]` to index a table of shape `[7344,4]` in the augmented-state configuration.
- **REINFORCE:** uses only `obs["feature_vector"]` as its 18-D network input.


## 5. Dynamic Programming (`src/agents/dp_agent.py`)

### 5.1 Backward induction

- **Planning scope:** Original only (`intended=1.0`, `gem_bonus=2.00`). Never re-plan on a bonus variant.
- Initialize `V_grid` with shape `(51,6,6,4)` and `Q_grid` with shape `(51,6,6,4,4)` to zero.
- For `t=1..50`, every `x in X_nt` (104 configurations) and every action (4), compute the Bellman backup in Section 3.6. This yields 50 sweeps, 416 state-action backups per sweep and 20,800 total backups.
- Extract the optimal-action set `A*_t(x)={a: Q_t(x,a) >= V_t(x)-1e-12}`. Use a dedicated `tie_break_rng` to select uniformly among tied actions. Serialize `V_flat[7344]`, `Q_flat[7344,4]` and `policy_flat[7344]` using the common encoder. For non-decision entries (walls, terminal positions and t=0), store V=0, Q=0 and policy=0 as documented placeholders; a live policy query must never consult these entries.

### 5.2 Diagnostics and independent validation

- **Horizon Value Increment:** `delta_t = max_x |V_t(x)-V_{t-1}(x)|`. This describes how the optimal value changes as the allowed horizon grows. It is not a convergence criterion because the two values correspond to different horizons.
- **Bellman backup residual:** recompute each `V_t` from the stored `V_{t-1}` and report the maximum discrepancy. This is a self-consistency audit expected to be approximately zero (target `<1e-12`); it is not, by itself, an independent correctness proof.
- **Independent DP reference:** compare every `V_t` value against a separate, deliberately simple reference implementation in `tests/reference_impl.py`; maximum absolute difference must be `<1e-9`.
- **Environment rollout validation:** roll out the DP policy in the actual deterministic Original environment. Its discounted return must equal `V_50((0,0,0))` within `1e-9`.
- **Policy performance vs. planning horizon:** for each `h=1..50`, evaluate the policy slice corresponding to horizon `h` from `(0,0,0)` using `reset(horizon=h)`. Record undiscounted return, discounted return and success alongside `V_h((0,0,0))`.
- **Compute metrics:** wall-clock planning time, 50 sweeps, 20,800 backups and 7,344 state-ID table entries.

### 5.3 Honest seed interpretation

DP is deterministic given M. The optimal values `V_t` are invariant across seeds; seed-dependent variation can occur only through tie-breaking among equally optimal actions. Five seed-indexed planner runs `[42,101,202,303,404]` are retained for experimental bookkeeping and tie-break sensitivity, not described as five episodic training trajectories. `REPORT.md` must state whether the resulting policies are identical or differ only at ties and that DP does not perform episodic learning. Confirm with the instructor whether this planner-run interpretation satisfies the course's independent-seed wording; do not add artificial randomness to DP to imitate training.

Artifact: `checkpoints/dp_seed_{seed}.npz` containing `V_flat`, `Q_flat`, `policy_flat`, horizon increments, Bellman residual, backup count and planning time.


## 6. Q-Learning (`src/agents/td_agent.py`)

### 6.1 Tabular update

Default arrays: `Q[7344,4]` (`float64`), `sa_visits[7344,4]` (`int64`) and `s_visits[7344]` (`int64`). For transition `(s,a,r,s',terminated,truncated)`:

```text
d = 1 if (terminated or truncated) else 0
Q(s,a) <- Q(s,a) + alpha * [r + gamma*(1-d)*max_a' Q(s',a') - Q(s,a)]
```

No bootstrap is performed after goal/hazard termination or horizon truncation. Exploration is epsilon-greedy with `eps_k=max(eps_min, 1.0*0.9994^k)` per episode. Greedy tie-breaking uses `int(np.argmax(Q[state_id]))`; NumPy's first-maximum behavior means action 0 (Up) is selected for unseen/all-zero states.

Optional representation ablation: `state_mode="spatial"` indexes `Q[144,4]` by `state_id // 51`, sharing one value row across remaining-time slices. Default final mode is `state_mode="augmented"`.

### 6.2 Budget and empirical coverage logging

Default budget: 10,000 training episodes per seed, with a theoretical maximum of 500,000 environment steps per seed. Do not pre-estimate actual steps or claim complete coverage. `train.py` must log per seed:

- actual total environment steps;
- unique visited augmented states `(x,t)` and unique base configurations `(r,c,m)`;
- unique visited state-action pairs `(s,a)`;
- coverage percentages over the 5,200 active decision states and 20,800 active decision pairs, and over their reachable subsets computed by forward reachability;
- per-episode undiscounted return, discounted return, length and success;
- rolling maximum `|delta Q|` per 100 episodes;
- training wall-clock time.

Use the final-iterate policy. Do not select the best checkpoint and do not apply early stopping. Artifact: `checkpoints/td_seed_{seed}.npz` containing Q, visit counters, configuration and training metrics.


## 7. REINFORCE with Value Baseline (`src/agents/pg_agent.py`)

### 7.1 Networks and deterministic initialization

Use separate PyTorch networks, with no RL library:

- **PolicyNet:** `Linear(18,64) -> Tanh -> Linear(64,64) -> Tanh -> Linear(64,4)` producing logits.
- **ValueNet:** `Linear(18,64) -> Tanh -> Linear(64,64) -> Tanh -> Linear(64,1) -> squeeze(-1)`.

Initialize every Linear weight explicitly with `torch.nn.init.orthogonal_(weight, gain=..., generator=torch_init_generator)`: gain `sqrt(2)` for hidden layers, `0.01` for the policy output and `1.0` for the value output. Set every Linear bias explicitly to zero. The default random initialization performed internally by `nn.Linear` is overwritten in full; no default-initialized parameter is retained. Use CPU and `torch.set_num_threads(1)`. Enable deterministic algorithms where supported by the installed PyTorch CPU operations.

**Initialization reproducibility test:** constructing both networks twice with the same initialization seed must produce bitwise-identical `state_dict` tensors. Different seeds must be allowed to produce different initializations. The training code must not rely on the global PyTorch RNG for any retained stochastic operation.

### 7.2 Explicit action sampling

During training, calculate `probs = softmax(logits)` and sample actions using the dedicated NumPy `pg_action_rng` with inverse-CDF sampling from one uniform draw. Do not use `torch.distributions.Categorical.sample()` for training action selection because it does not accept the dedicated generator used here. Compute `log_prob` and entropy from the policy distribution for the loss. During evaluation, use greedy `argmax(logits)` under `torch.no_grad()`.

### 7.3 REINFORCE update

Collect batches of `B=10` complete episodes, containing `N=sum_b T_b` transitions. For each episode and step:

```text
G_k = sum_{j=0}^{T-1-k} gamma^j * r_{k+j}
A_k = G_k - V_psi(phi(s_k)).detach()
Ahat_k = (A_k - mean(A)) / (std(A) + 1e-8)

L_policy = -(1/N) sum_k log pi_theta(a_k|phi(s_k))*Ahat_k
           - beta_ent*(1/N) sum_k H(pi_theta(.|phi(s_k)))
L_value  = (1/N) sum_k (V_psi(phi(s_k))-G_k)^2
```

Use population standard deviation (`ddof=0`) for batch advantage normalization; this convention is fixed for reproducibility. Use unstandardized returns as value targets. Use separate Adam optimizers (`policy_lr=5e-4`, `value_lr=1e-3`), gradient-norm clipping of 0.5 separately for policy and value parameters, and `beta_ent=0.01`. For the baseline ablation only (`use_baseline=false`), set `A_k=G_k` and do not use the value network to compute the advantage.

Default budget: 6,000 episodes (600 batch updates), subject to the pre-registered tuning protocol in Section 12. Evaluation uses `.eval()`, `torch.no_grad()` and greedy actions. Record visited `state_id`s during training for coverage diagnostics. Use the final-iterate policy. Artifact: `checkpoints/pg_seed_{seed}.pt` containing policy/value state dictionaries, visited state IDs and configuration.


## 8. Method-Specific Differences

| Aspect | DP | Q-Learning | REINFORCE |
|---|---|---|---|
| Needs model of M | Yes; exact `get_transition_outcomes()` | No | No |
| Learning paradigm | Exact model-based planning | Off-policy value-based TD | On-policy policy gradient |
| Agent input | `(x,t)` through model and frozen lookup | `state_id` | 18-D `feature_vector` |
| Main computational unit | 50 horizon sweeps | 10,000 episodes by default | Tuned episode budget, batches of 10 |
| Seed effect | Tie-breaking only | Exploration/training randomness | Initialization and action sampling |
| Unseen-state behavior | Full planned lookup for all modeled decision states | Unseen table rows use deterministic action-0 fallback | Feature-based network may generalize, but this must be measured |

Because the methods have different training units, compare actual environment steps where applicable and wall-clock time. Do not imply that 50 DP sweeps are equivalent to a fixed number of episodic updates.


## 9. Project Directory Structure

```text
AIE322_Gridworld_RL/
├── README.md
├── requirements.txt                 # numpy, pandas, scipy, torch>=2.1, matplotlib, pytest, pillow; pygame optional
├── REPORT.md                       # completed only after experiments
├── TEAM_CONTRIBUTIONS.md           # contribution log with real evidence
├── configs/
│   └── experiment_config.json
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   ├── gridworld.py             # environment, resolved config and shared transition kernel
│   │   └── visualizer.py            # map, policies, trajectories and GIF
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py
│   │   ├── dp_agent.py
│   │   ├── td_agent.py
│   │   └── pg_agent.py
│   └── experiments/
│       ├── __init__.py
│       ├── rng_utils.py
│       ├── stats_utils.py
│       ├── tune.py
│       ├── train.py
│       ├── evaluate.py
│       ├── ablations.py
│       ├── failure_analysis.py
│       └── plot_results.py
├── tests/
│   ├── __init__.py
│   ├── reference_impl.py
│   ├── test_gridworld.py
│   ├── test_interface.py
│   ├── test_agents_freeze.py
│   └── test_stats_pipeline.py
├── checkpoints/
├── results/
├── results_quick/
└── figures/
```

`results/` must include, at minimum: `tuning_log.json`, `training_logs.csv`, `coverage_summary.csv`, `eval_episodes.csv`, `eval_steps.csv`, `seed_summary.csv`, `bootstrap_ci.json`, `ablation_summary.csv`, `failures.json`, `freeze_verification.json` and `system_info.json`.


## 10. Central Configuration (`configs/experiment_config.json`)

This is the single source of truth for coordinates, rewards, probabilities, seeds, algorithm settings and evaluation. Do not scatter tunable constants through source files. The resolved runtime environment configuration is produced from the base `environment` object plus exactly one entry from `variants`, using the merge rules in Section 2.3.

```json
{
  "seeds": {"final": [42, 101, 202, 303, 404], "tuning": [11, 12, 13]},
  "environment": {
    "grid_size": [6, 6], "max_steps": 50,
    "start": [0, 0], "goal": [5, 5],
    "gems": [[1, 4], [4, 1]],
    "walls": [[0, 2], [1, 5], [2, 1], [2, 2], [4, 3]],
    "hazards": [[1, 2], [2, 4], [3, 1], [4, 4]],
    "start_mode": "fixed",
    "transition_probs": {"intended": 1.0, "perp_1": 0.0, "perp_2": 0.0},
    "rewards": {"step": -0.04, "collision": -0.10, "gem_bonus": 2.00,
                "goal": 10.00, "hazard": -5.00}
  },
  "variants": {
    "original": {"start_mode": "fixed",
      "transition_probs": {"intended": 1.00, "perp_1": 0.00, "perp_2": 0.00},
      "gem_bonus": 2.00},
    "var_start": {"start_mode": "uniform",
      "transition_probs": {"intended": 1.00, "perp_1": 0.00, "perp_2": 0.00},
      "gem_bonus": 2.00},
    "var_dynamics": {"start_mode": "fixed",
      "transition_probs": {"intended": 0.70, "perp_1": 0.15, "perp_2": 0.15},
      "gem_bonus": 2.00},
    "var_reward": {"start_mode": "fixed",
      "transition_probs": {"intended": 1.00, "perp_1": 0.00, "perp_2": 0.00},
      "gem_bonus": 0.10}
  },
  "dynamic_programming": {"gamma": 0.99, "planning_horizon": 50,
    "tie_break_tolerance": 1e-12},
  "q_learning": {
    "episodes": 10000, "alpha": 0.15, "gamma": 0.99,
    "epsilon_start": 1.0, "epsilon_decay": 0.9994, "epsilon_min": 0.05,
    "exploration_type": "epsilon_greedy_exponential",
    "eval_tie_break_fallback": "lowest_index", "state_mode": "augmented",
    "monitor_every_episodes": 100
  },
  "reinforce": {
    "input_dim": 18, "hidden_sizes": [64, 64], "activation": "tanh", "output_dim": 4,
    "policy_lr": 0.0005, "value_lr": 0.001, "batch_episodes": 10,
    "entropy_coef": 0.01, "grad_clip_norm": 0.5,
    "normalize_advantages": true, "use_baseline": true, "use_time_feature": true,
    "gamma": 0.99, "episodes": 6000, "device": "cpu",
    "monitor_every_episodes": 100
  },
  "tuning": {
    "success_criterion": "greedy rollout reaches goal on all tuning seeds",
    "q_learning_escalation": [{"episodes": 10000}, {"episodes": 20000}],
    "reinforce_escalation": [
      {"episodes": 6000, "policy_lr": 0.0005},
      {"episodes": 12000, "policy_lr": 0.0005},
      {"episodes": 12000, "policy_lr": 0.001},
      {"episodes": 20000, "policy_lr": 0.001}
    ],
    "fallback_tie_break": ["mean_success_desc", "mean_return_desc", "mean_length_asc"]
  },
  "ablations": {
    "q_alpha": [0.05, 0.15, 0.5],
    "q_epsilon_decay": [0.999, 0.9994, 0.9998],
    "q_episodes": [2500, 5000, 10000],
    "q_state_mode": ["augmented", "spatial"],
    "pg_use_baseline": [true, false],
    "pg_entropy_coef": [0.0, 0.01, 0.05],
    "pg_use_time_feature": [true, false],
    "dp_gem_bonus": [0.10, 0.5, 1.0, 2.0, 4.0],
    "dp_step_cost": [-0.04, -0.20]
  },
  "evaluation": {
    "episodes_per_seed_per_condition": 100,
    "eval_scenario_seeds": {"start_seed_base": 100000, "dynamics_seed_base": 200000},
    "confidence_level": 0.95,
    "t_critical_df4": 2.7764,
    "bootstrap": {"n_resamples": 10000, "method": "paired_hierarchical",
      "bootstrap_seed": 999999}
  },
  "failure_analysis": {
    "minimum_cases": 2,
    "supplementary_diagnostics_if_needed": true,
    "supplementary_results_dir": "results/failure_diagnostics"
  }
}
```

The selected final tuning values must be written back to the committed config before final training. The committed config and its hash are archived with the results.


## 11. Reproducible RNG Architecture (`src/experiments/rng_utils.py`)

No global `np.random.*` or Python `random.*` calls are permitted. All stochastic operations use explicit RNG objects.

### 11.1 Training streams

`make_training_streams(seed)` creates `SeedSequence(seed)` and spawns independent child streams in a fixed, documented order:

1. `env_dynamics_rng`;
2. `agent_exploration_rng`;
3. `pg_parent_ss`, which is itself split into independent `torch_init_ss` and `pg_action_ss` children;
4. `train_episode_rng`;
5. `tie_break_rng`.

The PyTorch initialization child produces a seed used to construct `torch_init_generator`. The PG action child constructs the NumPy `pg_action_rng`. These two streams must be independent. DP uses only `tie_break_rng`; Q-Learning uses `agent_exploration_rng`; REINFORCE uses its explicit initialization and action streams.

### 11.2 Evaluation streams and common random numbers

`make_eval_streams(episode_idx)` derives:

- `start_rng = default_rng(SeedSequence(start_seed_base + episode_idx))`;
- `dynamics_rng = default_rng(SeedSequence(dynamics_seed_base + episode_idx))`.

The streams depend only on `episode_idx`, not method or training seed. Thus, across methods and training seeds, each `var_start` episode receives the same start-cell scenario, and each `var_dynamics` episode receives the same underlying uniform-random-number stream. This is common-random-numbers pairing. The sampled paths may still differ because the policies choose different actions and visit different states.

For Original-only training, instantiate only the Original variant. No bonus variant may be used for training, tuning or hyperparameter selection.


## 12. Training Protocol (`tune.py`, `train.py`, `ablations.py`)

### 12.1 Order of operations

`tests -> tune.py (tuning seeds only) -> freeze/commit final config -> train.py (final seeds) -> evaluate.py -> failure_analysis.py -> ablations.py -> plot_results.py`.

All scripts support `--quick` with small budgets and outputs redirected to `results_quick/`. Quick-mode outputs must never be mixed into final `results/`.

### 12.2 Pre-registered tuning protocol

- Use tuning seeds `[11,12,13]` and Original only. Do not use any bonus variant.
- For Q-Learning and REINFORCE, train using the default candidate and evaluate the resulting greedy policy on the fixed Original start. The pass criterion is that all three tuning-seed policies reach the goal.
- If the criterion fails, try the next pre-registered escalation candidate in order. Do not change the candidate list after examining final-seed results.
- Log every attempted candidate, seed, episode budget, learning rate, greedy return, success and actual step count in `results/tuning_log.json`.
- If at least one candidate passes, select the first passing candidate.
- **If no candidate passes:** do not silently claim success or invent another setting. Select the best tested candidate using the pre-registered fallback ordering: highest mean success rate across tuning seeds, then highest mean undiscounted return, then lowest mean episode length. Mark `tuning_target_met=false` in the log and disclose this limitation in the report. Do not use final seeds to resolve the tuning outcome.
- Write the selected values into `experiment_config.json`, commit that file, and archive its SHA-256 hash before final training. Use final seeds `[42,101,202,303,404]` only after this point.

### 12.3 Hyperparameter, representation and reward-design analysis

Run these analyses on tuning seeds `[11,12,13]` in Original only. They are separate from the final-seed confirmatory evaluation. Use a consistent greedy evaluation rule and report mean return, success and actual steps.

| ID | Factor | Settings |
|---|---|---|
| A1 | Q-Learning learning rate | `alpha` in {0.05, 0.15, 0.5} |
| A2 | Q-Learning exploration decay | {0.999, 0.9994, 0.9998} |
| A3 | Q-Learning budget vs. coverage | {2,500, 5,000, 10,000} episodes |
| A4 | Q-Learning state representation | augmented (7,344 IDs) vs. spatial (144 configurations) |
| A5 | REINFORCE baseline | on vs. off |
| A6 | REINFORCE entropy coefficient | {0, 0.01, 0.05} |
| A7 | REINFORCE time feature | enabled vs. feature 17 zeroed |
| A8 | Reward-design analysis (DP only) | `gem_bonus` in {0.10, 0.5, 1.0, 2.0, 4.0}; step cost in {-0.04, -0.20}; record `V_50(start)` and whether the optimal path collects C1, C2 or neither |

A8 describes how reward design changes optimal planning; it is not used to select the final agent configuration. Save `results/ablation_summary.csv` and `figures/fig8_ablations.png`.


## 13. Evaluation and Statistics (`evaluate.py`, `stats_utils.py`)

### 13.1 Held-out protocol and logging

Total evaluation volume:

`3 methods x 5 final seeds x 4 conditions x 100 episodes = 6,000 episodes`.

This is 1,500 Original episodes and 4,500 bonus-variant episodes. Every method uses the same success definition and 50-step limit. For each `(method, training_seed, condition, episode_idx)`, write one summary row to `eval_episodes.csv` with method, seed, condition, episode index, initial state `(r,c,m,t)`, undiscounted return, discounted return, length, success, outcome (goal/hazard/timeout), and path coverage diagnostics.

Write every evaluation transition to `eval_steps.csv`, including method, seed, condition, episode index, step index, state before, training-visited flag, selected action, actual direction, next state, reward, remaining steps and event. This file supports exact failure-trace reconstruction. Keep it separate from the summary CSV.

In Original and `var_reward`, the start and dynamics are deterministic and policies are greedy/frozen. Therefore, the 100 episodes for a given `(method, seed)` are identical. Report within-seed episode SD=0; treat repeats as reproducibility checks, not as 100 independent scenario draws.

Coverage flag semantics:

- DP: every valid planned decision state is covered by the model/table; record planned-state coverage, not an episodic visit count.
- Q-Learning: `s_visits[state_id] > 0` for augmented mode; use the projected base-state visit table for spatial-mode ablations.
- REINFORCE: compare the evaluation state IDs against IDs logged during training.

### 13.2 Uncertainty sources and correct pairing

Report three uncertainty summaries, with their interpretations kept distinct.

**A. Across-seed confidence intervals (training variability, n=5).** For each method and condition, aggregate the 100 episodes within each training seed into one seed-level score. Then compute the mean, sample SD (`ddof=1`) and 95% t-CI:

`mean +/- 2.7764 * s / sqrt(5)`.

If `s=0`, report SD=0 and CI `[mean, mean]`; do not add artificial jitter. For a variant-vs-Original delta within one method, pair by the same training seed: `Delta_i = score_variant,i - score_original,i`.

Training seed labels across different methods are **not paired observations**. For example, DP seed 42 and Q-Learning seed 42 are independent method runs; do not use a paired-seed test or shared seed resample to compare them.

**B. Across-episode paired bootstrap (evaluation-scenario variability, m=100).** This interval describes uncertainty from evaluation scenarios conditional on the trained policies. Resample the 100 `episode_idx` values with replacement for each of 10,000 replicates. Use the same episode-index draw across all methods and conditions so scenario pairing is preserved. For each selected method/condition, calculate the per-seed episode mean and then average over its five training seeds. For method-vs-method differences, compute the difference within the same bootstrap replicate using the shared episode-index draw; do not pair the methods' training seeds. For Original-vs-variant deltas within one method, reuse the same selected episode indices in both conditions. Report percentile 95% intervals `[q2.5, q97.5]`. For deterministic Original and `var_reward` episodes, the scenario-only interval has zero width.

**C. Combined hierarchical bootstrap (training plus scenario variability).** For each bootstrap replicate:

1. Independently resample five training-seed indices with replacement **within each method**. Do not force the same seed indices across methods.
2. Draw one shared vector of 100 evaluation episode indices with replacement and reuse it across methods and conditions.
3. Within each method, calculate the mean over selected episodes for each selected training seed, then average across the resampled seeds.
4. For a variant-vs-Original delta within the same method, reuse that method's seed resample and the same episode resample for both conditions.
5. For a method-vs-method difference, subtract the two method-level statistics from the same bootstrap replicate. The episode scenarios are paired; the training seeds are independently resampled.

Use 10,000 replicates and report percentile 95% intervals. Never treat the data as `n=500` independent training runs. For deterministic conditions, the scenario component is zero and the combined interval reflects training-seed variability only.

**Pairwise interpretation:** to compare methods, calculate a direct confidence interval for the difference in the chosen metric. Do not infer “not distinguishable” solely because separate method confidence intervals overlap. If the direct difference interval includes zero, report that the evidence does not resolve the difference at the stated confidence level.

### 13.3 Required metrics and plots

- Performance: mean undiscounted episode return, success percentage and mean episode length. Report across-seed SD/t-CI and episode-only or hierarchical bootstrap intervals with labels that identify the uncertainty source.
- **DP:** `fig2_dp_planning_progress.png` plots `V_t((0,0,0))` vs. horizon, policy performance vs. planning horizon, Bellman residual and Horizon Value Increment with distinct labels. Never plot DP against episodic training reward.
- **Q-Learning and REINFORCE:** `fig3_learning_curves.png` plots rolling 100-episode exploratory training return and success (mean +/- SD across five final seeds), plus a greedy-monitor curve sampled every 100 training episodes. Greedy monitoring is diagnostic only and is never used to select the final checkpoint.
- **Compute metrics:** DP planning time, 50 sweeps and 20,800 backups; Q-Learning training time, actual steps, episodes and coverage; REINFORCE training time, actual steps, episodes and gradient updates.
- `system_info.json` records CPU, OS, Python, NumPy, SciPy, PyTorch versions and the committed config hash.
- Rank methods by mean return per condition, but base inferential claims on direct pairwise-difference intervals, not overlap of separate confidence intervals.


## 14. Optional Robustness Bonus (up to 5 marks)

### 14.1 Three single-factor held-out variants

| Variant | Single factor changed | Specification | Held constant |
|---|---|---|---|
| `var_start` | Start-state distribution | Uniform over the 24 valid floor/start cells (`{S}` plus 23 floors), `m=0`, `t=50` | Same map, deterministic moves, +2.00 gem bonus, H=50, 18-D observation |
| `var_dynamics` | Transition dynamics | Intended 0.70, perpendicular outcomes 0.15/0.15; invalid outcomes stay put, reward -0.10, one step consumed | Same map, start `(0,0)`, +2.00 gem bonus, H=50 |
| `var_reward` | Reward schedule | Gem bonus 2.00 -> 0.10 (first pickup net reward +1.96 -> +0.06) | Same map, start `(0,0)`, deterministic moves, other rewards, H=50 |

Collectible cells are excluded from `var_start` because starting on C1 or C2 would create ambiguity about whether the corresponding mask bit is already set or a zero-action pickup is granted.

### 14.2 Frozen-policy verification

Before evaluation, compute SHA-256 hashes using a canonical serialization: sort parameter/table names; for each entry append its name, dtype, shape and contiguous bytes in a fixed byte order. Hash the following:

- DP: `V_flat`, `Q_flat` and `policy_flat`.
- Q-Learning: `Q`, `sa_visits` and `s_visits`.
- REINFORCE: all policy and value `state_dict` tensors, sorted by key.

After the 400 evaluation episodes per `(method, training_seed)` across four conditions, recompute hashes and assert `pre_hash == post_hash` and `is_frozen == True`. Frozen evaluation must not update tables, visit counters, network parameters, optimizer state or agent RNG-dependent state. Archive before/after hashes and flags in `results/freeze_verification.json`.

### 14.3 Baseline deltas and hypotheses

`DeltaReturn = Return_variant - Return_original`.

`DeltaSuccess = Success_variant - Success_original` in percentage points.

Report within-method paired across-seed t-CIs and paired episode/hierarchical bootstrap CIs as applicable. Investigate empirically, without writing conclusions before running experiments:

- overall robustness and whether method rankings change across variants;
- `var_start`: exact fraction of 24 valid `(r,c,0,50)` start states never visited by Q-Learning; consequences of deterministic Up fallback; feature-based REINFORCE generalization; DP model coverage;
- `var_dynamics`: sensitivity of frozen paths near hazards `(2,4)`, `(3,1)` and `(4,4)`;
- `var_reward`: return degradation from frozen policies that retain a longer C1 detour when its net first-pickup reward is only +0.06.


## 15. Failure and Robustness-Degradation Analysis (`failure_analysis.py`)

### 15.1 Trace reconstruction

Use `eval_steps.csv` as the authoritative step log. Every saved trace must be reconstructable from its method, training seed, condition, episode index, checkpoint and evaluation RNG identifiers. If a trace is regenerated, replay it and assert that its sequence of states, actions, directions, rewards and events matches the archived log exactly.

### 15.2 Deterministic selection rule

Scan `eval_episodes.csv` in order `(condition, method, seed, episode_idx)`. Select the first hazard termination or timeout per `(condition, method)` when one exists. Also inspect paired Original/variant episodes for successful-but-degraded outcomes, especially under `var_reward`. A successful episode with a lower return is not labeled an episode failure; it may be labeled a **robustness degradation case** if its paired return change and observed trajectory support that interpretation.

Save at least two evidence-based failure or robustness-degradation traces when observed, preferably from distinct categories. Each entry in `results/failures.json` contains:

- method, training seed, condition and episode index;
- initial state `(r,c,m,t)`;
- full per-step trace: step index, state before, training-visited indicator, selected action, actual direction, next state, reward, remaining steps and event;
- final task outcome (`hazard_termination`, `timeout_truncation` or `goal_success`);
- analysis label (`unseen_state_generalization`, `stochastic_transition`, `reward_shift_sensitivity`, `time_limit` or `hazard_collision`);
- root-cause explanation based only on the actual trajectory, visit arrays and paired baseline evidence.

If the main 6,000-episode evaluation does not produce two informative cases, run supplementary **frozen-policy diagnostics** on additional valid `var_start` cells and additional predeclared `var_dynamics` RNG seeds. These diagnostics must not retrain, fine-tune or re-plan policies; must be stored separately under `results/failure_diagnostics/`; and must not be mixed into the 6,000-episode primary performance statistics. Never fabricate a failure or relabel a successful episode as unsuccessful. If two genuine or clearly defined robustness-degradation cases still cannot be demonstrated, report that limitation transparently.


## 16. Visualization (`visualizer.py`, `plot_results.py`)

Matplotlib is required for core visualizations. Pillow is used for animated GIFs. Pygame is optional and not required for execution or grading.

| Output | Content |
|---|---|
| `fig1_gridworld_map_and_mdp.png` | 6x6 map with S, walls, hazards, C1, C2 and G; transition-outcome diagram |
| `fig2_dp_planning_progress.png` | Initial-state `V_t` vs. horizon; extracted-policy performance vs. horizon; Bellman residual and Horizon Value Increment, clearly distinguished |
| `fig3_learning_curves.png` | Q-Learning and REINFORCE rolling exploratory return/success vs. episodes (mean +/- SD across five final seeds), plus greedy-monitor curve |
| `fig4_learned_policies_and_values.png` | Policy arrows and value heatmaps for masks m=0 and m=3 for DP, Q-Learning and REINFORCE, all evaluated at t=50 |
| `fig5_baseline_comparison.png` | Original-environment return and success comparison with across-seed 95% t-CIs |
| `fig6_bonus_robustness_comparison.png` | Four-condition performance charts with separately labeled across-seed and bootstrap intervals, plus baseline-delta panels |
| `fig7_failure_trajectories.png` | Annotated overlays of actual saved failure/robustness-degradation traces |
| `fig8_ablations.png` | Results of ablations A1-A8 |
| `demo_trajectories.gif` | Animated trajectory comparison across agents and variants |


## 17. Unit Tests

Run `python -m pytest tests/ -v` before training.

| Test file | Verification scope |
|---|---|
| `tests/reference_impl.py` | Independent, deliberately simple implementation of the step rules and DP, used only as a test oracle. It must not call the production transition kernel. |
| `tests/test_gridworld.py` | Coordinate disjointness; BFS connectivity from `(0,0)` and all 24 valid starts; route lengths 10/10/18; wall/OOB collision (-0.10, stay, step consumed); hazard (-5, terminated); goal (+10, terminated); gem bitmask and no duplicate reward (+1.96/+0.06); truncation at horizon exhaustion and no truncation on terminal events; probability sum within `1e-12`; exact deterministic and stochastic kernel outcomes; no probability redistribution on invalid slips; `step()`/model parity; production kernel vs. independent reference on all Original `(x,t,a)` combinations; empirical `N=10,000` stochastic samples with chi-square or 4-sigma tolerance, never exact-frequency equality. |
| `tests/test_interface.py` | Encode/decode bijection over all 7,344 IDs; feature shape `(18,)`, dtype `float32` and range checks; `m==3` remaining-gem flag; identical observation/action interfaces across variants; no variant leakage; invalid horizon overrides rejected; same RNG seeds reproduce the same trajectories; separate PG init/action streams. |
| `tests/test_agents_freeze.py` | DP `V_0=0`, terminal values zero, residual `<1e-12`, reference-DP agreement `<1e-9`, deterministic rollout discounted return equals `V_50(start)` within `1e-9`; exact DP policy evaluation under `var_dynamics` agrees with Monte Carlo within a justified tolerance; Q-Learning zero bootstrap after termination and truncation; same PG init seed yields identical policy/value state dictionaries; SHA-256 immutability for DP V/Q/policy, TD Q/counters and PG policy/value tensors; no frozen-agent counter mutation. |
| `tests/test_stats_pipeline.py` | t-CI against a hand-computed example; zero-variance interval `[mean,mean]`; paired episode resampling; independent method-level seed resampling; within-method Original/variant seed pairing; direct pairwise-difference CI; bootstrap reproducibility under fixed seed; tiny `--quick` train/evaluate/plot smoke test. |

For stochastic transition tests, compare observed frequencies with statistical tolerances. Never assert that 10,000 random samples equal exact expected counts.


## 18. Written Report (`REPORT.md`)

Generate the report only after experiments finish. Every numerical claim must trace to a verified file in `results/`; every figure must come from the saved plotting pipeline.

Use the seven mandatory components from the course specification:

1. **Project objective and game description** (include `fig1`).
2. **State, action, transition, reward and termination design** (finite-horizon equations, reward table and pseudocode).
3. **Algorithm descriptions and key update equations** (Finite-Horizon Value Iteration, Q-Learning and REINFORCE with baseline), plus method-difference table.
4. **Implementation structure and training setup** (central config, tuning log, RNG management, `system_info.json` and compute tables).
5. **Evaluation protocol, results tables/plots and comparative analysis** (across-seed, episode-only and hierarchical statistics; `fig2`-`fig6`; ablations; bonus deltas; ranking shifts; failure cases in `fig7`). Include an explicit subsection titled **Discussion** that interprets planning vs. off-policy TD vs. on-policy PG, the effects of horizon and state coverage, representation generalization, reward design and robustness. Use direct pairwise-difference intervals when making comparative claims.
6. **Challenges, limitations, conclusion and references** (horizon dimensionality, empirical coverage limits, stochastic hazard exposure, reward sensitivity, unequal computational budgets, DP seed interpretation; references include Sutton & Barto 2018, Watkins & Dayan 1992 and Williams 1992).
7. **Team contribution table** linked to the completed `TEAM_CONTRIBUTIONS.md`.

The Team Contribution Table remains the final numbered report section.


## 19. Execution Workflow and Milestone Gates

### 19.1 Setup

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS activation: `source .venv/bin/activate`.

### 19.2 Pipeline

```powershell
python -m pytest tests/ -v
python -m src.experiments.tune --config configs/experiment_config.json
# Inspect tuning_log.json; write the selected values into the config and commit it.
python -m src.experiments.train --config configs/experiment_config.json
python -m src.experiments.evaluate --config configs/experiment_config.json
python -m src.experiments.failure_analysis --results results/eval_episodes.csv --steps results/eval_steps.csv
python -m src.experiments.ablations --config configs/experiment_config.json
python -m src.experiments.plot_results --config configs/experiment_config.json
```

Every script supports `--quick`; smoke-test outputs go to `results_quick/` and are excluded from final tables and figures.

### 19.3 Milestones

| Milestone | Work | Acceptance gate |
|---|---|---|
| M0 | Repository, config, RNG utilities and reference implementation | Config loads; resolved-variant config validation passes; streams reproducible |
| M1 | Environment and interface tests | All map, transition, reward, horizon, encode/decode and feature tests pass |
| M2 | DP agent | V matches independent reference; rollout equals `V_50`; DP diagnostic data produced |
| M3 | Q-Learning agent | Zero-bootstrap tests pass; empirical coverage logging works |
| M4 | REINFORCE agent | Gradient update runs; initialization and action streams are reproducible |
| M5 | Tuning and config freeze | Tuning log saved; selection/fallback rule applied; config committed and hashed |
| M6 | Final training | 15 checkpoints saved (3 methods x 5 seeds); training and coverage logs complete |
| M7 | Held-out evaluation | 6,000 summary rows and complete step logs; every pre-hash equals post-hash |
| M8 | Failure analysis, ablations and plots | Evidence-based trace cases or disclosed limitation; figures 1-8 and GIF generated |
| M9 | Report, README and contribution log | Every report number traces to results; all evidence fields are real; oral rehearsal completed |

Do not proceed past a milestone until its acceptance gate passes. If a gate fails, fix the implementation and rerun the relevant tests before moving forward.


## 20. Team Contributions (`TEAM_CONTRIBUTIONS.md`)

The following six assigned roles and student entries are retained. The table is a planning template until the actual work is completed. The Evidence column must contain real commit hashes, files, test records, experiment logs or report artifacts; do not claim work that was not done.

| # / Student (ID) | Primary role and owned modules | Tests; experiments and figures | Report sections; evidence |
|---|---|---|---|
| **1. Habiba, Nourhan Ahmed Ahmed Ahmed** (23101496) | Environment and MDP design. `src/env/gridworld.py`; `configs/experiment_config.json`. | `tests/test_gridworld.py`; `tests/reference_impl.py`; BFS proof and fig1. | Sections 1-2. Evidence: Pending. |
| **2. Badran, Roaya Aly Elsayed Aly** (23101391) | Dynamic Programming. `src/agents/base_agent.py`; `src/agents/dp_agent.py`. | DP checks in `tests/test_agents_freeze.py` and `tests/test_interface.py`; DP seed-indexed runs, fig2 and ablation A8. | Section 3.1. Evidence: Pending. |
| **3. Mohamed, Malak Ibrahim Anwar Ibrahim** (23101487) | Q-Learning. `src/agents/td_agent.py`; coverage logging. | TD zero-bootstrap and coverage tests; Q-Learning final-seed runs and ablations A1-A4. | Sections 3.2 and 4. Evidence: Pending. |
| **4. Hossin, Mostafa Hossin Mohamed** (23101483) | REINFORCE and RNG. `src/agents/pg_agent.py`; `src/experiments/rng_utils.py`; `tune.py`. | PG reproducibility test and RNG checks; REINFORCE final-seed runs, ablations A5-A7 and tuning log. | Sections 3.3 and 6. Evidence: Pending. |
| **5. Elsaadny, Ahmed Elsaadny Tawfek** (23101349) | Evaluation, statistics and bonus. `train.py`; `evaluate.py`; `stats_utils.py`. | SHA-256 freeze tests and `tests/test_stats_pipeline.py`; 6,000-episode evaluation, fig5, fig6 and freeze report. | Section 5 and bonus analysis. Evidence: Pending. |
| **6. Hezema, Ali Hassan Mahmoud** (23101422) | Visualization, failure analysis and documentation. `visualizer.py`; `failure_analysis.py`; `plot_results.py`; `README.md`. | Plot/pipeline smoke checks; fig3, fig4, fig7, fig8, GIF, `failures.json` and final report assembly. | Sections 4 and 7; report editing. Evidence: Pending. |

### 20.1 Cross-cutting contribution evidence

Each member must contribute across the following five domains. Record the evidence in the contribution log:

- **Design:** participate in at least one documented design review and contribute a decision, diagram, specification check or design issue resolution.
- **Implementation:** deliver or materially review code in the member's owned module or an integration point.
- **Testing:** author or extend at least one test and record its passing run; participate in an integration test.
- **Analysis:** interpret at least one result, ablation, figure or failure trace and contribute the interpretation to the report.
- **Final presentation:** prepare an explanation of the whole project and the member's own contribution; participate in rehearsal and answer questions.

Peer code review is cyclic in table order (member 1 reviews member 2, ..., member 6 reviews member 1). Each member prepares a 2-minute explanation of the whole system and a 3-minute explanation of their own module for the oral discussion. These are planned duties; mark them complete only when evidence exists.


## 21. Final Compliance Checklist

- [ ] Environment design: 2D Gridworld with walls, hazards, collectibles and goal; finite-horizon MDP; map, transition model and pseudocode.
- [ ] Implementation: unified reset/step API; from-scratch DP, Q-Learning and REINFORCE with baseline; method differences explained; modular code; Matplotlib visualization and GIF.
- [ ] Evaluation: held-out episodes; mean return, success rate, training convergence and compute metrics; five seeds; clearly separated across-seed, scenario and hierarchical uncertainty; direct pairwise-difference analysis.
- [ ] Analysis: hyperparameter, representation and reward-design ablations; limitations and evidence-based Discussion.
- [ ] Report: all seven required components, labeled tables/figures/equations/references, no fabricated results; Team Contribution Table is last.
- [ ] Team log: real evidence for each student's design, implementation, testing, analysis and presentation contributions.
- [ ] Bonus: policies trained only on Original; three single-factor held-out variants; unchanged observation/action interfaces; frozen policy hash checks; 6,000 primary test episodes; baseline deltas, ranking analysis and failure/robustness-degradation traces.
- [ ] Reproducibility: tests pass; tuning log exists; final config is committed and hashed; environment/evaluation seeds and raw episode/step data are archived.


## 22. Change Summary (V2.2 to V2.3)

1. Made environment configuration resolution explicit: the base environment is deep-copied, variant overrides are applied to canonical paths, and both sampled transitions and model outcomes use the same immutable resolved configuration.
2. Corrected hierarchical bootstrap pairing: training seeds are independently resampled across different methods; episode indices are shared to preserve common-scenario pairing; Original/variant comparisons within one method reuse the same seed and episode resamples.
3. Added direct bootstrap confidence intervals for pairwise method differences. Do not infer statistical indistinguishability solely from overlap of separate confidence intervals.
4. Completed REINFORCE initialization reproducibility: every Linear weight is explicitly reinitialized with the dedicated generator, every bias is explicitly zeroed, and a same-seed parameter equality test is required. PG initialization and action sampling use separate child RNG streams.
5. Added explicit illustrative undiscounted route-return calculations for direct, C2-only and both-gems paths, clarifying that the long both-gems route includes the C1 detour and can be less rewarding under `var_reward`.
6. Added per-step evaluation logging to `eval_steps.csv`, exact trace replay checks and a separate supplementary frozen-policy diagnostic procedure for failure analysis. Successful-but-degraded episodes are not mislabeled as task failures.
7. Added a pre-registered tuning fallback if no escalation candidate meets the success target: choose by mean success, then mean return, then mean length, and disclose that the target was not met. Final seeds remain excluded from tuning.
8. Added reset-horizon range validation and tests (`1 <= horizon <= 50`).
9. Expanded the DP SHA-256 freeze hash to include `V_flat`, `Q_flat` and `policy_flat`; canonical serialization records name, dtype, shape and contiguous bytes.
10. Added an explicit Discussion subsection to `REPORT.md`, while preserving the Team Contribution Table as the final numbered section.
11. Preserved the six assigned team entries and their primary roles, as requested; clarified cross-cutting evidence requirements across design, implementation, testing, analysis and final presentation. Reformatted the contribution table for legibility.
12. Fixed the REINFORCE batch-advantage standard-deviation convention to population SD (`ddof=0`).


**Final document status:** V2.3 is the consolidated implementation plan. It is ready to serve as the project execution specification. This does not certify that implementation, testing, training, evaluation or report results have already been completed.
