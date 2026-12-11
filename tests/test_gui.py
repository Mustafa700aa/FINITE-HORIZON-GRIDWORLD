"""Unit and integration tests for the interactive Gridworld GUI and controller."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest

from src.env.gui import GridworldGUIApp, GridworldGUIController

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment_config.json"
CKPT_DIR = ROOT / "checkpoints"
FAILURES_PATH = ROOT / "results" / "failures.json"


def test_gui_controller_all_agents_and_freeze_integrity() -> None:
    ctrl = GridworldGUIController(CONFIG_PATH, CKPT_DIR, FAILURES_PATH)

    expected = {"dp": (13.32, 18), "reinforce": (11.64, 10)}
    for method in ("dp", "q_learning", "reinforce"):
        ctrl.configure(method=method, seed=42, condition="original", episode_idx=0, clear_custom_start=True)
        ok_pre, pre_hash = ctrl.verify_current_agent_freeze()
        assert ok_pre is True

        overlay = ctrl.get_overlay_data()
        assert overlay["values"].shape == (6, 6)
        assert overlay["actions"].shape == (6, 6)
        assert overlay["visited"].shape == (6, 6)

        diag_start = ctrl.get_action_diagnostics()
        assert diag_start["scores"] is not None and len(diag_start["scores"]) == 4

        while not ctrl.done:
            ctrl.step()

        assert ctrl.outcome == "goal"
        if method in expected:
            exp_ret, exp_len = expected[method]
            assert ctrl.undiscounted_return == pytest.approx(exp_ret)
            assert len(ctrl.history) == exp_len

        ok_post, post_hash = ctrl.verify_current_agent_freeze()
        assert ok_post is True and post_hash == pre_hash

        # Calling step or diagnostics after termination must remain safe
        assert ctrl.step() is None
        diag_end = ctrl.get_action_diagnostics()
        assert diag_end["chosen_action"] is None


def test_gui_controller_failure_presets_match_archived_traces() -> None:
    ctrl = GridworldGUIController(CONFIG_PATH, CKPT_DIR, FAILURES_PATH)
    with open(FAILURES_PATH, "r", encoding="utf-8") as f:
        failures = json.load(f)["cases"]
    assert len(ctrl.failure_presets) == len(failures) >= 2

    for idx in range(min(4, len(failures))):
        case = ctrl.load_failure_preset(idx)
        while not ctrl.done:
            ctrl.step()
        assert ctrl.undiscounted_return == pytest.approx(case["undiscounted_return"])
        assert len(ctrl.history) == case["length"]
        assert len(ctrl.history) == len(case["trace"])
        for rec, arch in zip(ctrl.history, case["trace"]):
            assert list(rec.state_before) == arch["state_before"]
            assert rec.action == arch["action"]
            assert rec.actual_dir == arch["actual_dir"]
            assert list(rec.next_state) == arch["next_state"]
            assert rec.reward == pytest.approx(arch["reward"])
            assert rec.event == arch["event"]


def test_gui_controller_manual_mode_and_custom_start() -> None:
    ctrl = GridworldGUIController(CONFIG_PATH, CKPT_DIR, FAILURES_PATH)
    ctrl.configure(method="manual", condition="original", custom_start=(0, 0))
    assert ctrl.get_current_state_tuple() == (0, 0, 0, 50)

    # Stepping without action in manual mode must raise
    with pytest.raises(ValueError, match="Manual mode"):
        ctrl.step()

    # Step Up into OOB -> collision -0.10
    rec0 = ctrl.step(action=0)
    assert rec0 is not None
    assert rec0.event == "collision"
    assert rec0.reward == pytest.approx(-0.10)
    assert ctrl.collisions == 1

    # Switch to var_reward and custom start adjacent to C2=(4,1)
    ctrl.configure(method="manual", condition="var_reward", custom_start=(4, 0))
    rec1 = ctrl.step(action=1)
    assert rec1 is not None
    assert rec1.event == "gem_c2"
    assert rec1.reward == pytest.approx(0.06)
    assert ctrl.get_current_state_tuple()[2] == 2


def test_gui_tk_app_smoke_lifecycle() -> None:
    ctrl = GridworldGUIController(CONFIG_PATH, CKPT_DIR, FAILURES_PATH)
    try:
        app = GridworldGUIApp(ctrl)
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable in headless environment: {exc}")
        return

    try:
        app.root.update_idletasks()
        app.step_once()
        assert len(ctrl.history) == 1
        app.var_overlay.set("Policy Arrows")
        app.redraw_grid()
        app.run_to_end()
        assert ctrl.done and ctrl.outcome == "goal"
        if ctrl.failure_presets:
            app.cb_preset.current(1)
            app._on_preset_selected(None)
            app.run_to_end()
            assert ctrl.done
        app.reset_episode()
        assert len(ctrl.history) == 0

        # Reset must clear a clicked custom start and return to the scenario start.
        ctrl.configure(method="manual", condition="original", custom_start=(1, 1))
        app.reset_episode()
        assert ctrl.get_current_state_tuple()[:2] == (0, 0)
    finally:
        app.root.destroy()
