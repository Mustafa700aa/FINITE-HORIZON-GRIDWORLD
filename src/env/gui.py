"""Interactive Tkinter GUI and deterministic simulation controller for AIE322 Gridworld RL.

Strictly additive module: reads configs/experiment_config.json, checkpoints/, and
results/failures.json without modifying any existing trained models, logs, or algorithms.

Launch from repository root:
    python -m src.env.gui
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.agents.dp_agent import DPAgent
from src.agents.pg_agent import ReinforceAgent
from src.agents.td_agent import QLearningAgent
from src.env.gridworld import (
    ACTION_NAMES,
    GridworldEnv,
    compute_feature_vector,
    decode_state,
    encode_state,
)
from src.experiments.rng_utils import load_config, make_eval_streams

METHODS = ("dp", "q_learning", "reinforce", "manual")
CONDITIONS = ("original", "var_start", "var_dynamics", "var_reward")
METHOD_LABELS = {
    "dp": "Dynamic Programming (Exact)",
    "q_learning": "Tabular Q-Learning",
    "reinforce": "REINFORCE + Baseline",
    "manual": "Manual Play (Keyboard / Buttons)",
}
ARROW_CHARS = {0: "\u2191", 1: "\u2192", 2: "\u2193", 3: "\u2190"}  # Up, Right, Down, Left


@dataclass
class StepRecord:
    """Single transition record shown in the GUI step log."""

    step_idx: int
    state_before: tuple[int, int, int, int]
    action: int
    actual_dir: int
    next_state: tuple[int, int, int, int]
    reward: float
    event: str
    training_visited: bool
    terminated: bool
    truncated: bool


class GridworldGUIController:
    """Pure-Python/NumPy controller backing the interactive Gridworld GUI."""

    def __init__(
        self,
        config_path: str | Path = "configs/experiment_config.json",
        checkpoints_dir: str | Path = "checkpoints",
        failures_path: str | Path = "results/failures.json",
    ) -> None:
        self.config_path = Path(config_path)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.failures_path = Path(failures_path)

        self.cfg: dict[str, Any] = load_config(self.config_path)
        self.seeds: list[int] = [int(s) for s in self.cfg["seeds"]["final"]]
        self.gamma: float = float(self.cfg["dynamic_programming"]["gamma"])
        self.start_seed_base: int = int(self.cfg["evaluation"]["eval_scenario_seeds"]["start_seed_base"])
        self.dynamics_seed_base: int = int(self.cfg["evaluation"]["eval_scenario_seeds"]["dynamics_seed_base"])

        self._agent_cache: dict[tuple[str, int], Any] = {}
        self._agent_hashes: dict[tuple[str, int], str] = {}
        self.failure_presets: list[dict[str, Any]] = self._load_failure_presets()

        # Active session state
        self.method: str = "dp"
        self.seed: int = self.seeds[0]
        self.condition: str = "original"
        self.episode_idx: int = 0
        self.custom_start: tuple[int, int] | None = None

        self.env: GridworldEnv = GridworldEnv(self.cfg["environment"], self.cfg["variants"][self.condition])
        self.current_obs: dict[str, Any] = {}
        self.current_info: dict[str, Any] = {}
        self.history: list[StepRecord] = []
        self.path_coords: list[tuple[int, int]] = []
        self.undiscounted_return: float = 0.0
        self.discounted_return: float = 0.0
        self.discount_factor: float = 1.0
        self.collisions: int = 0
        self.done: bool = False
        self.outcome: str = "running"

        self.reset()

    def _load_failure_presets(self) -> list[dict[str, Any]]:
        if not self.failures_path.exists():
            return []
        try:
            with open(self.failures_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return list(data.get("cases", []))
        except (OSError, json.JSONDecodeError):
            return []

    def get_agent(self, method: str, seed: int) -> Any | None:
        if method == "manual":
            return None
        key = (method, int(seed))
        if key not in self._agent_cache:
            if method == "dp":
                path = self.checkpoints_dir / f"dp_seed_{seed}.npz"
                if not path.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {path}")
                agent = DPAgent.load(path)
            elif method == "q_learning":
                path = self.checkpoints_dir / f"td_seed_{seed}.npz"
                if not path.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {path}")
                agent = QLearningAgent.load(path)
            elif method == "reinforce":
                path = self.checkpoints_dir / f"pg_seed_{seed}.pt"
                if not path.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {path}")
                agent = ReinforceAgent.load(path)
            else:
                raise ValueError(f"Unknown method: {method!r}")
            agent.freeze()
            self._agent_cache[key] = agent
            self._agent_hashes[key] = agent.compute_freeze_hash()
        return self._agent_cache[key]

    def verify_current_agent_freeze(self) -> tuple[bool, str]:
        if self.method == "manual":
            return True, "manual_mode"
        key = (self.method, int(self.seed))
        agent = self.get_agent(self.method, self.seed)
        current_hash = agent.compute_freeze_hash()
        expected_hash = self._agent_hashes[key]
        return (bool(agent.is_frozen) and current_hash == expected_hash), current_hash

    def configure(
        self,
        method: str | None = None,
        seed: int | None = None,
        condition: str | None = None,
        episode_idx: int | None = None,
        custom_start: tuple[int, int] | None = None,
        clear_custom_start: bool = False,
    ) -> None:
        if method is not None:
            if method not in METHODS:
                raise ValueError(f"Unsupported method: {method!r}")
            self.method = method
        if seed is not None:
            self.seed = int(seed)
        if condition is not None:
            if condition not in CONDITIONS:
                raise ValueError(f"Unsupported condition: {condition!r}")
            self.condition = condition
        if episode_idx is not None:
            if int(episode_idx) < 0:
                raise ValueError("episode_idx must be non-negative.")
            self.episode_idx = int(episode_idx)
        if clear_custom_start:
            self.custom_start = None
        elif custom_start is not None:
            self.custom_start = (int(custom_start[0]), int(custom_start[1]))
        self.reset()

    def reset(self) -> dict[str, Any]:
        """Reset environment deterministically for the active condition and episode_idx."""
        # Ensure agent checkpoint is loaded and frozen before episode starts
        if self.method != "manual":
            self.get_agent(self.method, self.seed)

        streams = make_eval_streams(
            self.episode_idx,
            start_seed_base=self.start_seed_base,
            dynamics_seed_base=self.dynamics_seed_base,
        )
        self.env = GridworldEnv(
            self.cfg["environment"],
            self.cfg["variants"][self.condition],
            dynamics_rng=streams.dynamics_rng,
        )
        obs, info = self.env.reset(start_pos=self.custom_start, start_rng=streams.start_rng)
        self.current_obs = obs
        self.current_info = info
        self.history = []
        r, c, _, _ = decode_state(int(obs["state_id"]))
        self.path_coords = [(r, c)]
        self.undiscounted_return = 0.0
        self.discounted_return = 0.0
        self.discount_factor = 1.0
        self.collisions = 0
        self.done = False
        self.outcome = "running"
        return obs

    def step(self, action: int | None = None) -> StepRecord | None:
        """Advance one step using an explicit manual action or the frozen agent policy."""
        if self.done:
            return None

        sid_before = int(self.current_obs["state_id"])
        state_before = decode_state(sid_before)
        agent = self.get_agent(self.method, self.seed)

        if action is None:
            if agent is None:
                raise ValueError("Manual mode requires an explicit action (0..3).")
            chosen_action = int(agent.select_action(self.current_obs, deterministic=True))
            visited = bool(agent.is_state_visited(sid_before))
        else:
            chosen_action = int(action)
            visited = bool(agent.is_state_visited(sid_before)) if agent is not None else True

        next_obs, reward, term, trunc, info = self.env.step(chosen_action)
        next_sid = int(next_obs["state_id"])
        next_state = decode_state(next_sid)

        if info["event"] == "collision":
            self.collisions += 1

        self.undiscounted_return += float(reward)
        self.discounted_return += self.discount_factor * float(reward)
        self.discount_factor *= self.gamma

        rec = StepRecord(
            step_idx=len(self.history),
            state_before=state_before,
            action=chosen_action,
            actual_dir=int(info["actual_dir"]),
            next_state=next_state,
            reward=float(reward),
            event=str(info["event"]),
            training_visited=visited,
            terminated=bool(term),
            truncated=bool(trunc),
        )
        self.history.append(rec)
        self.path_coords.append((next_state[0], next_state[1]))
        self.current_obs = next_obs
        self.current_info = info

        if term:
            self.done = True
            self.outcome = "goal" if info["success"] else "hazard"
        elif trunc:
            self.done = True
            self.outcome = "timeout"

        return rec

    def load_failure_preset(self, preset_idx: int) -> dict[str, Any]:
        """Configure the GUI directly to replay a verified failure/degradation case."""
        case = self.failure_presets[int(preset_idx)]
        self.configure(
            method=str(case["method"]),
            seed=int(case["seed"]),
            condition=str(case["condition"]),
            episode_idx=int(case["episode_idx"]),
            clear_custom_start=True,
        )
        return case

    def get_current_state_tuple(self) -> tuple[int, int, int, int]:
        return decode_state(int(self.current_obs["state_id"]))

    def get_action_diagnostics(self) -> dict[str, Any]:
        """Return exact Q-values or softmax policy probabilities + baseline V for current state."""
        r, c, m, t = self.get_current_state_tuple()
        agent = self.get_agent(self.method, self.seed)
        if agent is None:
            return {"mode": "manual", "visited": True, "chosen_action": None, "scores": None, "value": None}

        sid = int(self.current_obs["state_id"])
        visited = bool(agent.is_state_visited(sid))

        if t == 0 or self.done:
            return {"mode": self.method, "visited": visited, "chosen_action": None, "scores": None, "value": 0.0}

        chosen = int(agent.select_action(self.current_obs, deterministic=True))
        if self.method == "dp":
            q_row = agent.Q_flat[sid].astype(np.float64)
            return {
                "mode": "dp",
                "visited": visited,
                "chosen_action": chosen,
                "score_label": "Q_t(x, a)",
                "scores": [float(v) for v in q_row],
                "value": float(agent.V_flat[sid]),
            }
        if self.method == "q_learning":
            idx = agent._index(sid)
            q_row = agent.Q[idx].astype(np.float64)
            return {
                "mode": "q_learning",
                "visited": visited,
                "chosen_action": chosen,
                "score_label": "Q(s, a)" + (" [unseen row -> Up fallback]" if not visited else ""),
                "scores": [float(v) for v in q_row],
                "value": float(np.max(q_row)),
            }
        # REINFORCE
        feat = agent._extract_feature(self.current_obs)
        agent.policy_net.eval()
        agent.value_net.eval()
        with torch.no_grad():
            ft = torch.from_numpy(feat).unsqueeze(0)
            logits = agent.policy_net(ft).squeeze(0)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            val = float(agent.value_net(ft).item())
        return {
            "mode": "reinforce",
            "visited": visited,
            "chosen_action": chosen,
            "score_label": "pi(a|phi(s)) prob",
            "scores": [float(p) for p in probs],
            "value": val,
        }

    def get_overlay_data(self) -> dict[str, Any]:
        """Compute value grid, greedy action grid, and visited grid at current (m, t)."""
        cfg = self.env.config
        _, _, m, t = self.get_current_state_tuple()
        query_t = max(1, t)  # Show slice t=1 when episode finished at t=0
        val_grid = np.full((cfg.rows, cfg.cols), np.nan, dtype=np.float64)
        act_grid = np.full((cfg.rows, cfg.cols), -1, dtype=np.int64)
        vis_grid = np.ones((cfg.rows, cfg.cols), dtype=bool)

        agent = self.get_agent(self.method, self.seed)
        if agent is None:
            return {"t": query_t, "m": m, "values": val_grid, "actions": act_grid, "visited": vis_grid}

        if self.method == "reinforce":
            # Batch-evaluate all 26 non-terminal cells for instant responsiveness
            coords: list[tuple[int, int]] = []
            feats: list[np.ndarray] = []
            for r in range(cfg.rows):
                for c in range(cfg.cols):
                    if (r, c) in cfg.walls or (r, c) in cfg.hazards or (r, c) == cfg.goal:
                        continue
                    sid = encode_state(r, c, m, query_t, cfg.rows, cfg.cols, cfg.max_steps)
                    fv = compute_feature_vector(r, c, m, query_t, cfg)
                    if not agent.use_time_feature:
                        fv = fv.copy()
                        fv[17] = 0.0
                    coords.append((r, c))
                    feats.append(fv)
                    vis_grid[r, c] = agent.is_state_visited(sid)

            agent.policy_net.eval()
            agent.value_net.eval()
            with torch.no_grad():
                batch_t = torch.from_numpy(np.stack(feats, axis=0))
                logits = agent.policy_net(batch_t)
                actions = torch.argmax(logits, dim=-1).cpu().numpy()
                values = agent.value_net(batch_t).cpu().numpy()
            for (r, c), a, v in zip(coords, actions, values):
                act_grid[r, c] = int(a)
                val_grid[r, c] = float(v)
        else:
            for r in range(cfg.rows):
                for c in range(cfg.cols):
                    if (r, c) in cfg.walls or (r, c) in cfg.hazards or (r, c) == cfg.goal:
                        continue
                    sid = encode_state(r, c, m, query_t, cfg.rows, cfg.cols, cfg.max_steps)
                    obs = {"state_id": sid}
                    act_grid[r, c] = agent.select_action(obs, deterministic=True)
                    vis_grid[r, c] = agent.is_state_visited(sid)
                    if self.method == "dp":
                        val_grid[r, c] = agent.state_value(r, c, m, query_t)
                    else:
                        val_grid[r, c] = agent.state_value_at(sid)

        return {"t": query_t, "m": m, "values": val_grid, "actions": act_grid, "visited": vis_grid}


def _lerp_color(norm: float) -> str:
    """Interpolate light cream (#FEF9C3) -> teal (#2DD4BF) -> deep blue (#1E3A8A)."""
    n = max(0.0, min(1.0, float(norm)))
    if n < 0.5:
        t = n * 2.0
        r = int(254 + (45 - 254) * t)
        g = int(249 + (212 - 249) * t)
        b = int(195 + (191 - 195) * t)
    else:
        t = (n - 0.5) * 2.0
        r = int(45 + (30 - 45) * t)
        g = int(212 + (58 - 212) * t)
        b = int(191 + (138 - 191) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


class GridworldGUIApp:
    """Tkinter desktop interface for interactive Gridworld RL inspection and play."""

    CELL_SIZE = 86
    MARGIN = 22

    def __init__(self, controller: GridworldGUIController) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.ctrl = controller

        self.root = tk.Tk()
        self.root.title("AIE322 Gridworld RL — Interactive Policy & Environment Inspector")
        self.root.configure(bg="#F3F4F6")
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._playing = False
        self._after_id: str | None = None

        self.var_method = tk.StringVar(value=self.ctrl.method)
        self.var_seed = tk.StringVar(value=str(self.ctrl.seed))
        self.var_condition = tk.StringVar(value=self.ctrl.condition)
        self.var_episode = tk.IntVar(value=self.ctrl.episode_idx)
        self.var_overlay = tk.StringVar(value="Values + Arrows")
        self.var_speed_ms = tk.IntVar(value=260)
        self.var_preset = tk.StringVar(value="-- Select Verified Case --")

        self._build_ui()
        self._bind_keys()
        self.refresh_all()

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        # Left column: Grid canvas + overlay bar + manual direction pad
        left = ttk.Frame(outer)
        left.pack(side="left", fill="both", expand=False, padx=(0, 12))

        canvas_px = self.MARGIN * 2 + self.CELL_SIZE * 6
        self.canvas = tk.Canvas(
            left,
            width=canvas_px,
            height=canvas_px,
            bg="#FFFFFF",
            highlightthickness=1,
            highlightbackground="#9CA3AF",
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        hint = ttk.Label(
            left,
            text="Tip: Click any floor/S cell to set a custom start cell (Reset clears back to scenario start).",
            foreground="#4B5563",
        )
        hint.pack(anchor="w", pady=(4, 6))

        overlay_row = ttk.Frame(left)
        overlay_row.pack(fill="x", pady=(0, 8))
        ttk.Label(overlay_row, text="Overlay:").pack(side="left")
        overlay_cb = ttk.Combobox(
            overlay_row,
            textvariable=self.var_overlay,
            state="readonly",
            width=20,
            values=["None", "Policy Arrows", "Value Heatmap", "Values + Arrows"],
        )
        overlay_cb.pack(side="left", padx=(6, 12))
        overlay_cb.bind("<<ComboboxSelected>>", lambda _e: self.redraw_grid())

        ttk.Button(overlay_row, text="Clear Custom Start", command=self._clear_custom_start).pack(side="right")

        # Manual control pad
        dpad = ttk.LabelFrame(left, text="Manual Controls (Arrow Keys / WASD)", padding=6)
        dpad.pack(fill="x")
        grid_pad = ttk.Frame(dpad)
        grid_pad.pack()
        ttk.Button(grid_pad, text="\u2191 Up (0)", width=11, command=lambda: self._manual_step(0)).grid(row=0, column=1, padx=3, pady=2)
        ttk.Button(grid_pad, text="\u2190 Left (3)", width=11, command=lambda: self._manual_step(3)).grid(row=1, column=0, padx=3, pady=2)
        ttk.Button(grid_pad, text="\u2193 Down (2)", width=11, command=lambda: self._manual_step(2)).grid(row=1, column=1, padx=3, pady=2)
        ttk.Button(grid_pad, text="\u2192 Right (1)", width=11, command=lambda: self._manual_step(1)).grid(row=1, column=2, padx=3, pady=2)

        # Right column: Configuration, playback, telemetry, action scores, step log
        right = ttk.Frame(outer)
        right.pack(side="left", fill="both", expand=True)

        cfg_box = ttk.LabelFrame(right, text="Agent & Environment Setup", padding=8)
        cfg_box.pack(fill="x", pady=(0, 8))

        ttk.Label(cfg_box, text="Agent / Mode:").grid(row=0, column=0, sticky="w", pady=2)
        cb_meth = ttk.Combobox(cfg_box, textvariable=self.var_method, state="readonly", values=list(METHODS), width=16)
        cb_meth.grid(row=0, column=1, sticky="w", padx=6, pady=2)
        cb_meth.bind("<<ComboboxSelected>>", lambda _e: self._apply_config())

        ttk.Label(cfg_box, text="Seed:").grid(row=0, column=2, sticky="w", pady=2)
        cb_seed = ttk.Combobox(
            cfg_box,
            textvariable=self.var_seed,
            state="readonly",
            values=[str(s) for s in self.ctrl.seeds],
            width=8,
        )
        cb_seed.grid(row=0, column=3, sticky="w", padx=6, pady=2)
        cb_seed.bind("<<ComboboxSelected>>", lambda _e: self._apply_config())

        ttk.Label(cfg_box, text="Condition:").grid(row=1, column=0, sticky="w", pady=2)
        cb_cond = ttk.Combobox(cfg_box, textvariable=self.var_condition, state="readonly", values=list(CONDITIONS), width=16)
        cb_cond.grid(row=1, column=1, sticky="w", padx=6, pady=2)
        cb_cond.bind("<<ComboboxSelected>>", lambda _e: self._apply_config())

        ttk.Label(cfg_box, text="Eval Episode ID:").grid(row=1, column=2, sticky="w", pady=2)
        sp_ep = ttk.Spinbox(cfg_box, from_=0, to=999, textvariable=self.var_episode, width=8, command=self._apply_config)
        sp_ep.grid(row=1, column=3, sticky="w", padx=6, pady=2)
        sp_ep.bind("<Return>", lambda _e: self._apply_config())

        # Preset failure/degradation cases
        preset_labels = ["-- Select Verified Case --"] + [
            f"Case {c['case_index']}: {c['method']} (s={c['seed']}) {c['condition']} ep={c['episode_idx']} [{c['analysis_label']}]"
            for c in self.ctrl.failure_presets
        ]
        ttk.Label(cfg_box, text="Archived Preset:").grid(row=2, column=0, sticky="w", pady=4)
        self.cb_preset = ttk.Combobox(
            cfg_box,
            textvariable=self.var_preset,
            state="readonly",
            values=preset_labels,
            width=48,
        )
        self.cb_preset.grid(row=2, column=1, columnspan=3, sticky="we", padx=6, pady=4)
        self.cb_preset.bind("<<ComboboxSelected>>", self._on_preset_selected)

        # Playback bar
        play_box = ttk.LabelFrame(right, text="Playback Controls", padding=8)
        play_box.pack(fill="x", pady=(0, 8))

        self.btn_play = ttk.Button(play_box, text="Play (P)", command=self.toggle_play, width=11)
        self.btn_play.pack(side="left", padx=(0, 6))
        ttk.Button(play_box, text="Step (Space)", command=self.step_once, width=12).pack(side="left", padx=(0, 6))
        ttk.Button(play_box, text="Run to End", command=self.run_to_end, width=11).pack(side="left", padx=(0, 6))
        ttk.Button(play_box, text="Reset (R)", command=self.reset_episode, width=10).pack(side="left", padx=(0, 10))

        ttk.Label(play_box, text="Delay (ms):").pack(side="left")
        ttk.Scale(play_box, from_=60, to=900, variable=self.var_speed_ms, orient="horizontal", length=110).pack(side="left", padx=4)

        # Live Telemetry
        stat_box = ttk.LabelFrame(right, text="Live MDP & Frozen Policy Telemetry", padding=8)
        stat_box.pack(fill="x", pady=(0, 8))

        self.lbl_status = ttk.Label(stat_box, text="", font=("Consolas", 10, "bold"))
        self.lbl_status.pack(anchor="w")
        self.lbl_metrics = ttk.Label(stat_box, text="", font=("Consolas", 9))
        self.lbl_metrics.pack(anchor="w", pady=(2, 0))
        self.lbl_freeze = ttk.Label(stat_box, text="", font=("Consolas", 8), foreground="#065F46")
        self.lbl_freeze.pack(anchor="w", pady=(2, 0))
        self.lbl_scores = ttk.Label(stat_box, text="", font=("Consolas", 9), foreground="#1E3A8A")
        self.lbl_scores.pack(anchor="w", pady=(4, 0))

        # Step history log
        log_box = ttk.LabelFrame(right, text="Episode Transition Log (Matches eval_steps.csv)", padding=6)
        log_box.pack(fill="both", expand=True)

        cols = ("step", "state", "intent_act", "event", "reward", "next", "vis")
        self.tree = ttk.Treeview(log_box, columns=cols, show="headings", height=12)
        headings = {
            "step": ("#", 34),
            "state": ("(r,c,m,t)", 88),
            "intent_act": ("Intent->Dir", 110),
            "event": ("Event", 74),
            "reward": ("Reward", 64),
            "next": ("Next (r,c,m,t)", 96),
            "vis": ("Visited", 56),
        }
        for col, (title, w) in headings.items():
            self.tree.heading(col, text=title)
            self.tree.column(col, width=w, anchor="center")

        sb = ttk.Scrollbar(log_box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _bind_keys(self) -> None:
        self.root.bind("<Up>", lambda e: self._key_manual_step(e, 0))
        self.root.bind("<Right>", lambda e: self._key_manual_step(e, 1))
        self.root.bind("<Down>", lambda e: self._key_manual_step(e, 2))
        self.root.bind("<Left>", lambda e: self._key_manual_step(e, 3))
        self.root.bind("w", lambda e: self._key_manual_step(e, 0))
        self.root.bind("d", lambda e: self._key_manual_step(e, 1))
        self.root.bind("s", lambda e: self._key_manual_step(e, 2))
        self.root.bind("a", lambda e: self._key_manual_step(e, 3))
        self.root.bind("<space>", lambda e: None if isinstance(e.widget, self.ttk.Spinbox) else self.step_once())
        self.root.bind("n", lambda _e: self.step_once())
        self.root.bind("p", lambda _e: self.toggle_play())
        self.root.bind("r", lambda _e: self.reset_episode())

    def _key_manual_step(self, event: Any, action: int) -> None:
        if isinstance(event.widget, (self.ttk.Spinbox, self.ttk.Combobox)):
            return
        self._manual_step(action)

    def _stop_play(self) -> None:
        self._playing = False
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self.btn_play.configure(text="Play (P)")

    def _on_close(self) -> None:
        """Cancel any scheduled playback before destroying the Tk root."""
        self._stop_play()
        self.root.destroy()

    def _apply_config(self) -> None:
        self._stop_play()
        self.var_preset.set("-- Select Verified Case --")
        try:
            ep_idx = int(self.var_episode.get())
        except (ValueError, self.tk.TclError):
            ep_idx = 0
            self.var_episode.set(0)
        try:
            self.ctrl.configure(
                method=self.var_method.get(),
                seed=int(self.var_seed.get()),
                condition=self.var_condition.get(),
                episode_idx=ep_idx,
            )
        except Exception as exc:
            self.messagebox.showerror("Configuration Error", str(exc))
            return
        self.refresh_all()

    def _clear_custom_start(self) -> None:
        self._stop_play()
        self.var_preset.set("-- Select Verified Case --")
        self.ctrl.configure(clear_custom_start=True)
        self.refresh_all()

    def _on_preset_selected(self, _event: Any) -> None:
        idx = self.cb_preset.current()
        if idx <= 0:
            return
        self._stop_play()
        case = self.ctrl.load_failure_preset(idx - 1)
        self.var_method.set(str(case["method"]))
        self.var_seed.set(str(case["seed"]))
        self.var_condition.set(str(case["condition"]))
        self.var_episode.set(int(case["episode_idx"]))
        self.refresh_all()

    def _on_canvas_click(self, event: Any) -> None:
        c = int((event.x - self.MARGIN) // self.CELL_SIZE)
        r = int((event.y - self.MARGIN) // self.CELL_SIZE)
        cfg = self.ctrl.env.config
        if not (0 <= r < cfg.rows and 0 <= c < cfg.cols):
            return
        if (r, c) not in cfg.valid_start_cells:
            return
        self._stop_play()
        self.ctrl.configure(custom_start=(r, c))
        self.refresh_all()

    def _manual_step(self, action: int) -> None:
        self._stop_play()
        if self.ctrl.done:
            return
        rec = self.ctrl.step(action=action)
        if rec is not None:
            self._append_log_row(rec)
            self.refresh_telemetry_and_grid()

    def step_once(self) -> None:
        if self.ctrl.done:
            self._stop_play()
            return
        if self.ctrl.method == "manual":
            return
        rec = self.ctrl.step()
        if rec is not None:
            self._append_log_row(rec)
            self.refresh_telemetry_and_grid()
        if self.ctrl.done:
            self._stop_play()

    def run_to_end(self) -> None:
        self._stop_play()
        if self.ctrl.method == "manual":
            return
        while not self.ctrl.done:
            rec = self.ctrl.step()
            if rec is None:
                break
            self._append_log_row(rec)
        self.refresh_telemetry_and_grid()

    def reset_episode(self) -> None:
        """Reset to the active scenario start and clear any custom clicked start."""
        self._stop_play()
        # Match the on-screen hint: Reset always returns to the configured
        # scenario start rather than preserving a manually clicked custom cell.
        self.ctrl.configure(clear_custom_start=True)
        self.refresh_all()

    def toggle_play(self) -> None:
        if self.ctrl.method == "manual":
            return
        if self._playing:
            self._stop_play()
        else:
            if self.ctrl.done:
                self.reset_episode()
            self._playing = True
            self.btn_play.configure(text="Pause (P)")
            self._schedule_tick()

    def _schedule_tick(self) -> None:
        if not self._playing:
            return
        self.step_once()
        if self._playing and not self.ctrl.done:
            delay = max(50, int(self.var_speed_ms.get()))
            self._after_id = self.root.after(delay, self._schedule_tick)
        else:
            self._stop_play()

    def _append_log_row(self, rec: StepRecord) -> None:
        intent = ACTION_NAMES[rec.action]
        actual = ACTION_NAMES[rec.actual_dir]
        act_str = intent if intent == actual else f"{intent}->{actual}*"
        item_id = self.tree.insert(
            "",
            "end",
            values=(
                rec.step_idx,
                str(rec.state_before),
                act_str,
                rec.event,
                f"{rec.reward:+.2f}",
                str(rec.next_state),
                "Yes" if rec.training_visited else "NO",
            ),
        )
        self.tree.see(item_id)

    def refresh_all(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for rec in self.ctrl.history:
            self._append_log_row(rec)
        self.refresh_telemetry_and_grid()

    def refresh_telemetry_and_grid(self) -> None:
        self.redraw_grid()
        r, c, m, t = self.ctrl.get_current_state_tuple()
        sid = int(self.ctrl.current_obs["state_id"])
        diag = self.ctrl.get_action_diagnostics()
        freeze_ok, fhash = self.ctrl.verify_current_agent_freeze()

        outcome_map = {
            "running": "RUNNING",
            "goal": "GOAL REACHED (+10.00)",
            "hazard": "HAZARD TERMINATED (-5.00)",
            "timeout": "TIMEOUT TRUNCATED (t=0)",
        }
        c1_str = "Collected" if (m & 1) else "Available"
        c2_str = "Collected" if (m & 2) else "Available"
        self.lbl_status.configure(
            text=f"State: (r={r}, c={c}, m={m}, t={t}) | id={sid} | Status: {outcome_map[self.ctrl.outcome]}"
        )
        self.lbl_metrics.configure(
            text=(
                f"Steps: {len(self.ctrl.history)} | Undisc Return: {self.ctrl.undiscounted_return:+.2f} | "
                f"Disc Return: {self.ctrl.discounted_return:+.2f} | Collisions: {self.ctrl.collisions} | "
                f"C1: {c1_str} | C2: {c2_str}"
            )
        )
        vis_tag = "Training Visited: YES" if diag["visited"] else "Training Visited: NO (Unseen!)"
        if self.ctrl.method == "manual":
            self.lbl_freeze.configure(text="Mode: Manual Control | Arrows / WASD or Direction Pad")
        else:
            self.lbl_freeze.configure(
                text=f"Frozen={freeze_ok} | SHA-256={fhash[:16]}... | {vis_tag}"
            )

        if diag["scores"] is not None:
            scores = diag["scores"]
            if self.ctrl.method == "reinforce":
                score_txt = "  ".join(f"{ACTION_NAMES[a]}:{scores[a]*100:.1f}%" for a in range(4))
            else:
                score_txt = "  ".join(f"{ACTION_NAMES[a]}:{scores[a]:+.2f}" for a in range(4))
            chosen = ACTION_NAMES[diag["chosen_action"]]
            self.lbl_scores.configure(
                text=f"{diag['score_label']} -> {chosen} | V={diag['value']:+.2f}\n  {score_txt}"
            )
        else:
            self.lbl_scores.configure(text="Action diagnostics inactive (terminal/manual state).")

    def redraw_grid(self) -> None:
        self.canvas.delete("all")
        cfg = self.ctrl.env.config
        r_cur, c_cur, m_cur, _ = self.ctrl.get_current_state_tuple()
        c1, c2 = cfg.gems

        overlay_mode = self.var_overlay.get()
        show_values = overlay_mode in {"Value Heatmap", "Values + Arrows"} and self.ctrl.method != "manual"
        show_arrows = overlay_mode in {"Policy Arrows", "Values + Arrows"} and self.ctrl.method != "manual"

        overlay = self.ctrl.get_overlay_data()
        vals = overlay["values"]
        acts = overlay["actions"]
        vis = overlay["visited"]

        valid_vals = vals[~np.isnan(vals)]
        vmin = float(np.min(valid_vals)) if valid_vals.size > 0 else 0.0
        vmax = float(np.max(valid_vals)) if valid_vals.size > 0 else 1.0
        span = vmax - vmin if abs(vmax - vmin) > 1e-12 else 1.0

        # Draw cells
        for r in range(cfg.rows):
            for c in range(cfg.cols):
                x0 = self.MARGIN + c * self.CELL_SIZE
                y0 = self.MARGIN + r * self.CELL_SIZE
                x1 = x0 + self.CELL_SIZE
                y1 = y0 + self.CELL_SIZE
                pos = (r, c)

                fill = "#F9FAFB"
                tag_text = ""
                tag_color = "#111827"
                dark_bg = False

                if pos in cfg.walls:
                    fill = "#374151"
                    tag_text = "#"
                    tag_color = "#F9FAFB"
                    dark_bg = True
                elif pos in cfg.hazards:
                    fill = "#EF4444"
                    tag_text = "X"
                    tag_color = "#FFFFFF"
                    dark_bg = True
                elif pos == cfg.goal:
                    fill = "#10B981"
                    tag_text = "G (+10)"
                    tag_color = "#FFFFFF"
                    dark_bg = True
                else:
                    if show_values and not np.isnan(vals[r, c]):
                        norm = (vals[r, c] - vmin) / span
                        fill = _lerp_color(norm)
                        dark_bg = norm >= 0.58
                    if pos == c1:
                        if not show_values:
                            fill = "#FEF3C7" if not (m_cur & 1) else "#E5E7EB"
                        tag_text = "C1" if not (m_cur & 1) else "C1 (ok)"
                        tag_color = "#FFFFFF" if dark_bg else ("#92400E" if not (m_cur & 1) else "#6B7280")
                    elif pos == c2:
                        if not show_values:
                            fill = "#FEF3C7" if not (m_cur & 2) else "#E5E7EB"
                        tag_text = "C2" if not (m_cur & 2) else "C2 (ok)"
                        tag_color = "#FFFFFF" if dark_bg else ("#92400E" if not (m_cur & 2) else "#6B7280")
                    elif pos == cfg.start:
                        if not show_values:
                            fill = "#DBEAFE"
                        tag_text = "S"
                        tag_color = "#FFFFFF" if dark_bg else "#1E3A8A"

                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#9CA3AF", width=1.5)

                # Coordinate corner label
                self.canvas.create_text(
                    x0 + 6,
                    y0 + 6,
                    text=f"{r},{c}",
                    anchor="nw",
                    font=("Consolas", 7),
                    fill="#D1D5DB" if dark_bg else "#9CA3AF",
                )

                # Entity label
                if tag_text:
                    self.canvas.create_text(
                        (x0 + x1) / 2,
                        y0 + 18 if (show_arrows or show_values) and pos not in cfg.walls and pos not in cfg.hazards and pos != cfg.goal else (y0 + y1) / 2,
                        text=tag_text,
                        font=("Segoe UI", 10 if pos != cfg.goal else 11, "bold"),
                        fill=tag_color,
                    )

                # Policy arrow
                if show_arrows and acts[r, c] >= 0:
                    a = int(acts[r, c])
                    arrow_col = (
                        ("#FFFFFF" if dark_bg else "#111827")
                        if vis[r, c]
                        else ("#D1D5DB" if dark_bg else "#6B7280")
                    )
                    self.canvas.create_text(
                        (x0 + x1) / 2,
                        (y0 + y1) / 2 + 2,
                        text=ARROW_CHARS[a],
                        font=("Segoe UI", 18, "bold"),
                        fill=arrow_col,
                    )

                # Numeric state value
                if show_values and not np.isnan(vals[r, c]):
                    self.canvas.create_text(
                        (x0 + x1) / 2,
                        y1 - 11,
                        text=f"{vals[r, c]:.2f}",
                        font=("Consolas", 8, "bold" if dark_bg else "normal"),
                        fill="#FFFFFF" if dark_bg else "#111827",
                    )

        # Draw traversed path polyline
        if len(self.ctrl.path_coords) >= 2:
            pts: list[float] = []
            for pr, pc in self.ctrl.path_coords:
                pts.append(self.MARGIN + pc * self.CELL_SIZE + self.CELL_SIZE / 2)
                pts.append(self.MARGIN + pr * self.CELL_SIZE + self.CELL_SIZE / 2)
            self.canvas.create_line(*pts, fill="#2563EB", width=3.0, smooth=False)

        # Draw current agent marker
        ax = self.MARGIN + c_cur * self.CELL_SIZE + self.CELL_SIZE / 2
        ay = self.MARGIN + r_cur * self.CELL_SIZE + self.CELL_SIZE / 2
        rad = 17
        agent_fill = "#2563EB" if self.ctrl.outcome == "running" else (
            "#059669" if self.ctrl.outcome == "goal" else "#DC2626"
        )
        self.canvas.create_oval(
            ax - rad, ay - rad, ax + rad, ay + rad,
            fill=agent_fill, outline="#FFFFFF", width=2.5,
        )
        self.canvas.create_text(ax, ay, text="A", font=("Segoe UI", 11, "bold"), fill="#FFFFFF")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch interactive AIE322 Gridworld RL GUI.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.json")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints")
    parser.add_argument("--failures-path", type=str, default="results/failures.json")
    args = parser.parse_args()

    ctrl = GridworldGUIController(
        config_path=args.config,
        checkpoints_dir=args.checkpoints_dir,
        failures_path=args.failures_path,
    )
    app = GridworldGUIApp(ctrl)
    app.run()


if __name__ == "__main__":
    main()
