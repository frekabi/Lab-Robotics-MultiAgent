#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_node_lab4.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/sim_node_lab4.py
Description:        ROS 2 Simulation Coordinator, Physics Engine, Live Dashboard,
                    and Offline Data Collector for Lab 4: Swarm Aggregation &
                    Obstacle Avoidance (COMP4241, Durham University).

                    Extends the coursework `sim_aggr_node.py` with:
                      1. Auto-discovery of `<swarm_ws>/sim_lab4_params.yml`
                         (with seamless fallback to legacy `sim_aggr_params.yml`).
                      2. Full compatibility with `agent_node_lab4.py` (and legacy
                         `agent_aggr_node.py`):
                           Publishes:
                             - /agent_<i>/state        (geometry_msgs/msg/Point)
                             - /agent_<i>/local_cue    (std_msgs/msg/Float32)
                               [Lecture 7 scalar cue intensity I(p_i) in [0, 1]]
                             - /agent_<i>/local_peers  (std_msgs/msg/Int32)
                               [Kilobot short-range IR peer count within stop_threshold]
                           Subscribes:
                             - /agent_<i>/cmd_vel      (geometry_msgs/msg/Twist)
                             - /agent_<i>/fsm_state    (std_msgs/msg/Int32)
                             - /agent_<i>/wait_timer   (std_msgs/msg/Float32)
                      3. Structured `.npz` mission data collector saved under
                         `<swarm_ws>/results/` (`allow_pickle=False`) with every
                         array and scalar KPI needed by `visualizer.py` and
                         `sim_lab4_replay.py` (offline replay, 2x3 reports,
                         APF vs. BEECLUST comparisons, and sensitivity studies).
                      4. Headless high-DPI 2x3 performance figure export (and
                         optional animated GIF) to `<swarm_ws>/results/` on
                         completion, with a prominent green terminal guide.
                      5. Startup warmup handshake (`startup_wait_s`), automatic
                         exit (`SystemExit`) for clean `ShutdownEvent` launch
                         teardown, and graceful partial archive saving on Ctrl+C.

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       September 2026 (Updated December 2026 for Lab 4)

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

from __future__ import annotations

import datetime
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Twist
from std_msgs.msg import Float32, Int32

try:
    from .multi_agent_gym import MultiAgentArena
    from .swarm_sim import SwarmSimulation
    from .coordination_lib import CoordinationAlgorithm
    from .visualizer import EnvironmentVisualizer
    from .agent_node_lab4 import (
        FSM_MOVE_FORWARD,
        FSM_AVOID_WALL,
        FSM_WAIT,
        FSM_TURN_RANDOM,
        _resolve_config_file,
        get_lab4_student_settings,
    )
except ImportError:
    from swarm_ros_bridge.multi_agent_gym import MultiAgentArena
    from swarm_ros_bridge.swarm_sim import SwarmSimulation
    from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm
    from swarm_ros_bridge.visualizer import EnvironmentVisualizer
    from swarm_ros_bridge.agent_node_lab4 import (
        FSM_MOVE_FORWARD,
        FSM_AVOID_WALL,
        FSM_WAIT,
        FSM_TURN_RANDOM,
        _resolve_config_file,
        get_lab4_student_settings,
    )


# ANSI color codes for clear student-facing terminal notices
_ANSI_GREEN_BOLD = "\033[1;32m"
_ANSI_GREEN      = "\033[0;32m"
_ANSI_AMBER_BOLD = "\033[1;33m"
_ANSI_RESET      = "\033[0m"


def _color(text: str, code: str) -> str:
    if "NO_COLOR" in os.environ:
        return text
    return f"{code}{text}{_ANSI_RESET}"


def _default_workspace_root() -> Path:
    """Resolve `<swarm_ws>/` whether launched from workspace root or elsewhere."""
    cwd = Path.cwd().resolve()
    if (cwd / "src" / "swarm_ros_bridge").is_dir():
        return cwd
    here = Path(__file__).resolve().parent
    # Expected layout: <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/sim_node_lab4.py
    if here.parent.parent.name == "src":
        return here.parent.parent.parent
    return cwd


def _sanitize_tag(raw: str) -> str:
    """Keep run tags filesystem-safe (alphanumeric, '-', '_', '.')."""
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(raw).strip())
    return cleaned.strip("_")


def _print_saved_files(saved_items: Sequence[Tuple[str, str]]) -> None:
    """Print a prominent green terminal guide showing students where outputs were saved."""
    if not saved_items:
        return
    bar = "-" * 74
    print("\n" + _color(bar, _ANSI_GREEN_BOLD))
    print(_color("  SAVED LAB 4 OUTPUT FILE(S) — Open from your swarm_ws/ folder:", _ANSI_GREEN_BOLD))
    for label, path in saved_items:
        rel_path = os.path.relpath(path, os.getcwd())
        abs_path = os.path.abspath(path)
        print(_color(f"    ✓ {label:22s}: {rel_path}", _ANSI_GREEN_BOLD))
        if abs_path != rel_path:
            print(_color(f"      {'':22s}  (Full path: {abs_path})", _ANSI_GREEN))
    print(_color("  Tip: Replay, compare APF vs. BEECLUST, or plot sensitivity sweeps with:", _ANSI_GREEN))
    print(_color("       ros2 run swarm_ros_bridge sim_lab4_replay", _ANSI_GREEN))
    print(_color(bar, _ANSI_GREEN_BOLD) + "\n")


class Lab4DataCollector:
    """
    Structured time-series collector for Lab 4 (Swarm Aggregation & Obstacle Avoidance).
    Stores states, commands, BEECLUST 4-state FSM telemetry, cue readings, and
    Lecture 7 / coursework metrics in a self-contained `.npz` (`allow_pickle=False`).
    """

    def __init__(
        self,
        num_agents: int,
        scenario_type: str,
        algorithm_mode: str,
        cue_enabled: bool,
        has_obstacle: bool,
    ) -> None:
        self.num_agents = int(num_agents)
        self.scenario_type = str(scenario_type)
        self.algorithm_mode = str(algorithm_mode)
        self.cue_enabled = bool(cue_enabled)
        self.has_obstacle = bool(has_obstacle)

        self.t_list: List[float] = []
        self.state_3dof_list: List[np.ndarray] = []    # [x, y, heading]
        self.full_state_list: List[np.ndarray] = []    # [x, y, vx, vy]
        self.commands_list: List[np.ndarray] = []      # [vx_cmd, vy_cmd]
        self.speed_list: List[np.ndarray] = []         # ||v_i||
        self.fsm_state_list: List[np.ndarray] = []     # int in {0, 1, 2, 3}
        self.wait_timer_list: List[np.ndarray] = []    # remaining wait (s)
        self.cue_val_list: List[np.ndarray] = []       # I(p_i) in [0, 1]

        self.dispersion_list: List[float] = []         # Lecture 7 D(t) = mean ||p_i - p_bar|| (m)
        self.dispersion_sq_list: List[float] = []      # Legacy coursework mean ||p_i - p_bar||^2 (m^2)
        self.mean_dist_list: List[float] = []          # mean pairwise distance (m)
        self.min_dist_list: List[float] = []           # min_{i!=j} ||p_i - p_j|| (m)
        self.cluster_count_list: List[int] = []        # connected clusters with size >= 2
        self.largest_cluster_list: List[float] = []    # largest cluster fraction in [0, 1]
        self.stopped_frac_list: List[float] = []       # WAIT / stagnated fraction in [0, 1]
        self.centroid_list: List[np.ndarray] = []      # [xc, yc]

        self.obs_clearance_list: List[float] = []      # min obstacle surface clearance (m)
        self.global_frac_list: List[float] = []        # Lecture 7 A_global(t) in [0, 1]
        self.local_frac_list: List[float] = []         # Lecture 7 A_local(t) in [0, 1]
        self.selectivity_list: List[float] = []        # Lecture 7 S(t) = A_global - A_local

    def record_step(
        self,
        t_sec: float,
        positions: np.ndarray,
        headings: np.ndarray,
        commands_xy: np.ndarray,
        fsm_states: np.ndarray,
        wait_timers: np.ndarray,
        cue_vals: np.ndarray,
        metrics: Dict[str, Any],
    ) -> None:
        """Append one simulation timestep snapshot to all collector buffers."""
        pos = np.asarray(positions, dtype=float).copy()
        hdg = np.asarray(headings, dtype=float).copy()
        cmd = np.asarray(commands_xy, dtype=float).copy()
        spd = np.linalg.norm(cmd, axis=1)

        centroid = np.mean(pos, axis=0)
        radii = np.linalg.norm(pos - centroid, axis=1)
        disp_sq = float(np.mean(radii ** 2)) if self.num_agents > 0 else 0.0

        self.t_list.append(float(t_sec))
        self.state_3dof_list.append(np.column_stack((pos, hdg)).astype(float))
        self.full_state_list.append(np.column_stack((pos, cmd)).astype(float))
        self.commands_list.append(cmd)
        self.speed_list.append(spd.astype(float))
        self.fsm_state_list.append(np.asarray(fsm_states, dtype=np.int64).copy())
        self.wait_timer_list.append(np.asarray(wait_timers, dtype=float).copy())
        self.cue_val_list.append(np.asarray(cue_vals, dtype=float).copy())

        self.dispersion_list.append(float(metrics["dispersion"]))
        self.dispersion_sq_list.append(disp_sq)
        self.mean_dist_list.append(float(metrics["mean_pairwise_dist"]))
        self.min_dist_list.append(float(metrics["min_inter_agent_dist"]))
        self.cluster_count_list.append(int(metrics["cluster_count"]))
        self.largest_cluster_list.append(float(metrics["largest_cluster_frac"]))
        self.stopped_frac_list.append(float(metrics["stopped_frac"]))
        self.centroid_list.append(centroid.copy())

        if self.has_obstacle:
            oc = metrics.get("min_obs_clearance")
            self.obs_clearance_list.append(float(oc) if oc is not None else 0.0)

        if self.cue_enabled:
            gf = metrics.get("global_peak_frac")
            lf = metrics.get("local_peak_frac")
            sel = metrics.get("selectivity")
            self.global_frac_list.append(float(gf) if gf is not None else 0.0)
            self.local_frac_list.append(float(lf) if lf is not None else 0.0)
            self.selectivity_list.append(float(sel) if sel is not None else 0.0)

    def __len__(self) -> int:
        return len(self.t_list)

    def build_arrays(self) -> Dict[str, np.ndarray]:
        """Convert buffered lists to typed NumPy arrays ready for plotting/saving."""
        n = self.num_agents
        has_obs = self.has_obstacle and len(self.obs_clearance_list) > 0
        has_cue = self.cue_enabled and len(self.global_frac_list) > 0
        return {
            "t_data":               np.asarray(self.t_list, dtype=np.float64),
            "state_history":        np.asarray(self.state_3dof_list, dtype=np.float64) if self.state_3dof_list else np.zeros((0, n, 3)),
            "full_state_history":   np.asarray(self.full_state_list, dtype=np.float64) if self.full_state_list else np.zeros((0, n, 4)),
            "commands_history":     np.asarray(self.commands_list, dtype=np.float64) if self.commands_list else np.zeros((0, n, 2)),
            "speed_hist":           np.asarray(self.speed_list, dtype=np.float64) if self.speed_list else np.zeros((0, n)),
            "fsm_state_hist":       np.asarray(self.fsm_state_list, dtype=np.int64) if self.fsm_state_list else np.zeros((0, n), dtype=np.int64),
            "wait_timer_hist":      np.asarray(self.wait_timer_list, dtype=np.float64) if self.wait_timer_list else np.zeros((0, n)),
            "cue_val_hist":         np.asarray(self.cue_val_list, dtype=np.float64) if self.cue_val_list else np.zeros((0, n)),
            "dispersion_hist":      np.asarray(self.dispersion_list, dtype=np.float64),
            "dispersion_sq_hist":   np.asarray(self.dispersion_sq_list, dtype=np.float64),
            "mean_dist_hist":       np.asarray(self.mean_dist_list, dtype=np.float64),
            "min_dist_hist":        np.asarray(self.min_dist_list, dtype=np.float64),
            "cluster_count_hist":   np.asarray(self.cluster_count_list, dtype=np.int64),
            "largest_cluster_hist": np.asarray(self.largest_cluster_list, dtype=np.float64),
            "stopped_frac_hist":    np.asarray(self.stopped_frac_list, dtype=np.float64),
            "centroid_hist":        np.asarray(self.centroid_list, dtype=np.float64) if self.centroid_list else np.zeros((0, 2)),
            "obs_clearance_hist":   np.asarray(self.obs_clearance_list, dtype=np.float64) if has_obs else np.zeros((0,), dtype=np.float64),
            "global_frac_hist":     np.asarray(self.global_frac_list, dtype=np.float64) if has_cue else np.zeros((0,), dtype=np.float64),
            "local_frac_hist":      np.asarray(self.local_frac_list, dtype=np.float64) if has_cue else np.zeros((0,), dtype=np.float64),
            "selectivity_hist":     np.asarray(self.selectivity_list, dtype=np.float64) if has_cue else np.zeros((0,), dtype=np.float64),
        }

    def compute_summary_kpis(self, collision_threshold: float = 0.35) -> Dict[str, Any]:
        """Compute scalar summary KPIs stored in `meta_json` for instant replay tables."""
        arr = self.build_arrays()
        t = arr["t_data"]
        if len(t) == 0:
            return {"actual_steps": 0, "duration_s": 0.0}

        disp = arr["dispersion_hist"]
        mdist = arr["mean_dist_hist"]
        dmin = arr["min_dist_hist"]
        cc = arr["cluster_count_hist"]
        lc = arr["largest_cluster_hist"]
        sf = arr["stopped_frac_hist"]
        sp = arr["speed_hist"]
        fsm = arr["fsm_state_hist"]

        tail_n = max(1, int(round(0.20 * len(t))))
        disp_red_pct = 100.0 * (1.0 - float(disp[-1]) / max(float(disp[0]), 1e-6))

        # Lecture 7 Cue-Field KPIs (A_global, A_local, S(t), half-swarm time T_50)
        t50_sec = None
        init_g = final_g = mean_g_tail = None
        init_l = final_l = mean_l_tail = None
        final_sel = mean_sel_tail = None
        if len(arr["global_frac_hist"]) > 0:
            gf = arr["global_frac_hist"]
            lf = arr["local_frac_hist"]
            sel = arr["selectivity_hist"]
            init_g = round(float(gf[0]), 4)
            final_g = round(float(gf[-1]), 4)
            mean_g_tail = round(float(np.mean(gf[-tail_n:])), 4)
            init_l = round(float(lf[0]), 4)
            final_l = round(float(lf[-1]), 4)
            mean_l_tail = round(float(np.mean(lf[-tail_n:])), 4)
            final_sel = round(float(sel[-1]), 4)
            mean_sel_tail = round(float(np.mean(sel[-tail_n:])), 4)
            idx50 = np.where(gf >= 0.50)[0]
            if len(idx50) > 0:
                t50_sec = round(float(t[idx50[0]]), 2)

        min_obs_clr = (
            round(float(np.min(arr["obs_clearance_hist"])), 4)
            if len(arr["obs_clearance_hist"]) > 0
            else None
        )
        obs_penetration_steps = (
            int(np.sum(arr["obs_clearance_hist"] < 0.0))
            if len(arr["obs_clearance_hist"]) > 0
            else 0
        )

        fsm_final = fsm[-1] if len(fsm) > 0 else np.zeros(self.num_agents, dtype=np.int64)
        fsm_shares = {
            "move_forward": round(float(np.mean(fsm_final == FSM_MOVE_FORWARD)), 4),
            "avoid_wall":   round(float(np.mean(fsm_final == FSM_AVOID_WALL)), 4),
            "wait":         round(float(np.mean(fsm_final == FSM_WAIT)), 4),
            "turn_random":  round(float(np.mean(fsm_final == FSM_TURN_RANDOM)), 4),
        }

        return {
            "actual_steps":             int(len(t)),
            "duration_s":               round(float(t[-1] - t[0]), 2),
            "initial_dispersion_m":     round(float(disp[0]), 4),
            "final_dispersion_m":       round(float(disp[-1]), 4),
            "min_dispersion_m":         round(float(np.min(disp)), 4),
            "dispersion_reduction_pct": round(float(disp_red_pct), 2),
            "initial_mean_dist_m":      round(float(mdist[0]), 4),
            "final_mean_dist_m":        round(float(mdist[-1]), 4),
            "min_inter_agent_dist_m":   round(float(np.min(dmin)), 4),
            "collision_steps":          int(np.sum(dmin < collision_threshold)),
            "collision_threshold_m":    float(collision_threshold),
            "min_obs_clearance_m":      min_obs_clr,
            "obs_penetration_steps":    obs_penetration_steps,
            "final_cluster_count":      int(cc[-1]),
            "final_largest_cluster":    round(float(lc[-1]), 4),
            "max_largest_cluster":      round(float(np.max(lc)), 4),
            "final_stopped_frac":       round(float(sf[-1]), 4),
            "mean_stopped_frac_last20": round(float(np.mean(sf[-tail_n:])), 4),
            "mean_speed_mps":           round(float(np.mean(sp)), 4),
            "final_mean_speed_mps":     round(float(np.mean(sp[-1])), 4),
            "initial_global_frac":      init_g,
            "final_global_frac":        final_g,
            "mean_global_frac_last20":  mean_g_tail,
            "initial_local_frac":       init_l,
            "final_local_frac":         final_l,
            "mean_local_frac_last20":   mean_l_tail,
            "final_selectivity":        final_sel,
            "mean_selectivity_last20":  mean_sel_tail,
            "t50_sec":                  t50_sec,
            "fsm_final_shares":         fsm_shares,
        }

    def save_npz(self, filepath: str, metadata: Dict[str, Any]) -> str:
        """Write compressed `.npz` archive containing all numeric arrays and JSON metadata."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        arrays = self.build_arrays()
        arrays["meta_json"] = np.array(json.dumps(metadata), dtype=str)
        np.savez_compressed(filepath, **arrays)
        return filepath


class Lab4SimNode(Node):
    """
    ROS 2 Simulation Coordinator for Lab 4 (Swarm Aggregation & Obstacle Avoidance).
    Integrates 1st-order arena kinematics with wall/obstacle occupancy enforcement,
    publishes local scalar cue & IR peer sensors for Kilobot-style BEECLUST, logs
    full `.npz` datasets to `results/`, drives optional live dashboard visualisation,
    and exports headless 2x3 performance reports (plus optional replay GIF).
    """

    def __init__(self) -> None:
        super().__init__("lab4_sim_node")

        # Declare configurable launch / CLI parameters
        self.declare_parameter("config_file", "")
        self.declare_parameter("algorithm_mode", "")
        self.declare_parameter("subscribe_mode", "")
        self.declare_parameter("gains_json", "")
        self.declare_parameter("run_tag", "")
        self.declare_parameter("dt", 0.1)
        self.declare_parameter("time_steps", 600)
        self.declare_parameter("cluster_radius", 2.5)
        self.declare_parameter("log_dir", "results")
        self.declare_parameter("reports_dir", "results")
        self.declare_parameter("enable_live_viz", True)
        self.declare_parameter("viz_stride", 4)
        self.declare_parameter("sim_rate_scale", 1.0)
        self.declare_parameter("startup_wait_s", 1.5)
        self.declare_parameter("save_report_on_exit", True)
        self.declare_parameter("save_gif_on_exit", False)
        self.declare_parameter("gif_stride", 8)
        self.declare_parameter("gif_fps", 10.0)
        self.declare_parameter("show_legacy_plots", False)

        # Load YAML scenario configuration
        cfg_arg = str(self.get_parameter("config_file").value).strip()
        self.config_file = _resolve_config_file(cfg_arg)
        with open(self.config_file, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

        self.scenario_type = str(config.get("scenario_type", "obstacle_aggregation"))
        arena_raw = dict(config["arena_params"])
        self.wall_type = str(arena_raw.pop("wall_type", "none"))
        self.num_agents = int(arena_raw["num_agents"])
        self.env_size_x = float(arena_raw["env_size_x"])
        self.env_size_y = float(arena_raw["env_size_y"])
        self.has_obstacle = (
            int(arena_raw.get("num_obstacles", 0)) > 0
            and float(arena_raw.get("obstacle_radius", 0.0)) > 0.0
        )
        self.obs_pos = np.asarray(
            arena_raw.get("obstacle_pos", [self.env_size_x / 2.0, self.env_size_y / 2.0]),
            dtype=float,
        )
        self.obs_radius = float(arena_raw.get("obstacle_radius", 0.0))
        self.obs_shape = str(arena_raw.get("obstacle_shape", "none"))

        init_positions = np.asarray(config["initial_conditions"]["positions"], dtype=float)
        raw_headings = config["initial_conditions"].get("headings", [])
        if len(raw_headings) == self.num_agents:
            init_headings = np.asarray(raw_headings, dtype=float)
        else:
            init_headings = np.zeros(self.num_agents, dtype=float)

        self.cue_cfg = dict(config.get("cue_field", {"enabled": False}))
        self.cue_enabled = bool(self.cue_cfg.get("enabled", False))
        meta = config.get("lab4_metadata", {})
        self.seed = meta.get("seed", 42)

        # Mirror student workbench + CLI override resolution from agent_node_lab4.py
        student = get_lab4_student_settings()
        raw_algo = (
            str(self.get_parameter("algorithm_mode").value).strip()
            or str(student["algorithm_mode"])
        )
        if raw_algo == "auto":
            self.algorithm_mode = "beeclust_cue" if self.scenario_type == "cue_aggregation" else "potential_field"
        elif raw_algo in ("potential_field", "beeclust_density", "beeclust_cue"):
            self.algorithm_mode = raw_algo
        else:
            self.algorithm_mode = "beeclust_cue" if self.scenario_type == "cue_aggregation" else "potential_field"

        raw_sub = (
            str(self.get_parameter("subscribe_mode").value).strip().lower()
            or str(student["subscribe_mode"]).strip().lower()
        )
        if raw_sub not in ("all", "local_sensor"):
            raw_sub = "all"
        if self.algorithm_mode == "potential_field" and raw_sub == "local_sensor":
            raw_sub = "all"
        self.subscribe_mode = raw_sub

        apf_params = dict(student["potential_field"])
        bc_dens_params = dict(student["beeclust_density"])
        bc_cue_params = dict(student["beeclust_cue"])
        kin_params = dict(student["kinematics"])

        gains_raw = str(self.get_parameter("gains_json").value).strip()
        if gains_raw:
            try:
                overrides = json.loads(gains_raw)
            except json.JSONDecodeError as exc:
                self.get_logger().error(f"Malformed gains_json='{gains_raw}': {exc}")
                raise
            for key, val in overrides.items():
                for grp in (apf_params, bc_dens_params, bc_cue_params, kin_params):
                    if key in grp:
                        grp[key] = float(val)

        if self.algorithm_mode == "potential_field":
            self.active_control_params = apf_params
            self.peer_sensor_radius = float(apf_params["rep_dist"])
        elif self.algorithm_mode == "beeclust_density":
            self.active_control_params = bc_dens_params
            self.peer_sensor_radius = float(bc_dens_params["stop_threshold"])
        else:
            self.active_control_params = bc_cue_params
            self.peer_sensor_radius = float(bc_cue_params["stop_threshold"])
        self.kin_params = kin_params

        # Simulation timing & output settings
        self.dt = max(0.02, float(self.get_parameter("dt").value))
        self.time_steps = max(1, int(self.get_parameter("time_steps").value))
        self.cluster_radius = max(0.5, float(self.get_parameter("cluster_radius").value))
        self.sim_rate_scale = max(0.1, float(self.get_parameter("sim_rate_scale").value))
        self.startup_wait_s = max(0.0, float(self.get_parameter("startup_wait_s").value))
        self.enable_live_viz = bool(self.get_parameter("enable_live_viz").value)
        self.viz_stride = max(1, int(self.get_parameter("viz_stride").value))
        self.save_report_on_exit = bool(self.get_parameter("save_report_on_exit").value)
        self.save_gif_on_exit = bool(self.get_parameter("save_gif_on_exit").value)
        self.gif_stride = max(1, int(self.get_parameter("gif_stride").value))
        self.gif_fps = max(1.0, float(self.get_parameter("gif_fps").value))
        self.show_legacy_plots = bool(self.get_parameter("show_legacy_plots").value)
        self.run_tag = _sanitize_tag(str(self.get_parameter("run_tag").value))

        # Resolve output directories relative to workspace root (default: results/)
        ws_root = _default_workspace_root()
        raw_log_dir = str(self.get_parameter("log_dir").value).strip() or "results"
        raw_rep_dir = str(self.get_parameter("reports_dir").value).strip() or "results"
        self.log_dir = raw_log_dir if os.path.isabs(raw_log_dir) else str(ws_root / raw_log_dir)
        self.reports_dir = raw_rep_dir if os.path.isabs(raw_rep_dir) else str(ws_root / raw_rep_dir)

        # Build unique run_id
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        scen_short = "cue" if self.scenario_type == "cue_aggregation" else "obs"
        algo_short = {
            "potential_field":  "apf",
            "beeclust_density": "bc_dens",
            "beeclust_cue":     "bc_cue",
        }.get(self.algorithm_mode, self.algorithm_mode)
        base_id = f"run_{ts_str}_{scen_short}_{algo_short}_N{self.num_agents}"
        self.run_id = f"{base_id}_{self.run_tag}" if self.run_tag else base_id

        # Initialize MultiAgentArena & SwarmSimulation (exact coursework compatibility)
        self.env = MultiAgentArena(**arena_raw)
        if self.wall_type == "vertical":
            self.env.create_vertical_wall(x_pct=0.5, from_bottom=True)
        elif self.wall_type == "s_curve":
            self.env.create_two_L_shape_walls()

        self.sim = SwarmSimulation(
            env=self.env,
            num_agents=self.num_agents,
            kinematics_order=1,
            dt=self.dt,
        )
        self.sim.initialize(start_positions=init_positions)

        # Structured offline data collector
        self.collector = Lab4DataCollector(
            num_agents=self.num_agents,
            scenario_type=self.scenario_type,
            algorithm_mode=self.algorithm_mode,
            cue_enabled=self.cue_enabled,
            has_obstacle=self.has_obstacle,
        )

        # Initialize visualizer in Lab 4 2-panel dashboard mode
        self.vis = EnvironmentVisualizer(
            env_size_x=self.env.env_size_x,
            env_size_y=self.env.env_size_y,
            occupancy_map=self.env.occupancy_map,
            num_agents=self.num_agents,
            obstacles=getattr(self.env, "base_obstacles", []),
            leader_indices=[],
            lab4_mode=True,
            enable_live=self.enable_live_viz,
        )
        vis_params = dict(self.active_control_params)
        if self.algorithm_mode == "potential_field":
            vis_params.setdefault("safe_margin", float(apf_params["obs_margin"]))
        self.vis.configure_lab4_aggregation(
            scenario=self.scenario_type,
            algorithm_name=self.algorithm_mode,
            wall_type=self.wall_type,
            has_obstacle=self.has_obstacle,
            obstacle_pos=self.obs_pos.tolist(),
            obstacle_radius=self.obs_radius,
            obstacle_shape=self.obs_shape,
            cue_field=self.cue_cfg,
            max_time=self.time_steps * self.dt,
            control_params=vis_params,
            enable_live=self.enable_live_viz,
        )

        # ROS 2 Publishers & Subscribers
        self.state_pubs = []
        self.cue_pubs = []
        self.peers_pubs = []
        self.latest_commands = np.zeros((self.num_agents, 2), dtype=float)
        self.latest_headings = init_headings.copy()
        self.latest_fsm_states = np.zeros(self.num_agents, dtype=np.int64)
        self.latest_wait_timers = np.zeros(self.num_agents, dtype=float)
        self.cmd_received = np.zeros(self.num_agents, dtype=bool)
        self.fsm_received = np.zeros(self.num_agents, dtype=bool)

        for i in range(self.num_agents):
            self.state_pubs.append(self.create_publisher(Point, f"/agent_{i}/state", 10))
            self.cue_pubs.append(self.create_publisher(Float32, f"/agent_{i}/local_cue", 10))
            self.peers_pubs.append(self.create_publisher(Int32, f"/agent_{i}/local_peers", 10))

            self.create_subscription(
                Twist,
                f"/agent_{i}/cmd_vel",
                lambda msg, aid=i: self.cmd_callback(msg, aid),
                10,
            )
            self.create_subscription(
                Int32,
                f"/agent_{i}/fsm_state",
                lambda msg, aid=i: self.fsm_callback(msg, aid),
                10,
            )
            self.create_subscription(
                Float32,
                f"/agent_{i}/wait_timer",
                lambda msg, aid=i: self.timer_val_callback(msg, aid),
                10,
            )

        # State counters & startup handshake
        self.current_step = 0
        self._finalized = False
        self._sim_started = (self.startup_wait_s <= 0.0)
        self._start_wall_time = time.monotonic()

        # Publish initial state & local sensors immediately so agents wake up fast
        self._publish_states_and_sensors()

        timer_period = self.dt / self.sim_rate_scale
        self.timer = self.create_timer(timer_period, self.timer_callback)

        self.get_logger().info(
            f"[Lab 4 Sim] Started run_id='{self.run_id}' | scenario={self.scenario_type} | "
            f"algo={self.algorithm_mode} | subs={self.subscribe_mode} | N={self.num_agents} | "
            f"wall={self.wall_type} | obs={self.obs_shape if self.has_obstacle else 'none'} | "
            f"cue={'ON' if self.cue_enabled else 'OFF'} | "
            f"steps={self.time_steps} (dt={self.dt:.2f}s, rate={self.sim_rate_scale:.1f}x) | "
            f"live_viz={self.vis.enable_live}"
        )

    def cmd_callback(self, msg: Twist, agent_id: int) -> None:
        """Store latest Cartesian velocity command [vx, vy] and heading from agent node."""
        vx, vy = float(msg.linear.x), float(msg.linear.y)
        self.latest_commands[agent_id] = [vx, vy]
        if math.isfinite(float(msg.angular.z)) and (abs(float(msg.angular.z)) > 1e-9 or math.hypot(vx, vy) < 1e-6):
            self.latest_headings[agent_id] = float(msg.angular.z)
        elif math.hypot(vx, vy) > 1e-4:
            self.latest_headings[agent_id] = math.atan2(vy, vx)
        self.cmd_received[agent_id] = True

    def fsm_callback(self, msg: Int32, agent_id: int) -> None:
        self.latest_fsm_states[agent_id] = int(msg.data)
        self.fsm_received[agent_id] = True

    def timer_val_callback(self, msg: Float32, agent_id: int) -> None:
        self.latest_wait_timers[agent_id] = float(msg.data)

    def _current_positions(self) -> np.ndarray:
        return np.asarray(self.sim.states[:, :2], dtype=float)

    def _publish_states_and_sensors(self) -> np.ndarray:
        """
        Publish agent positions `/agent_i/state` plus Kilobot-style local sensors
        `/agent_i/local_cue` (Float32) and `/agent_i/local_peers` (Int32).
        Returns the current vector of cue intensities I(p_i).
        """
        pos = self._current_positions()
        cue_vals = (
            CoordinationAlgorithm.evaluate_cue_field(pos, self.cue_cfg)
            if self.cue_enabled
            else np.zeros(self.num_agents, dtype=float)
        )

        # Pairwise distances for local IR peer count (within peer_sensor_radius)
        if self.num_agents > 1:
            diff = pos[:, None, :] - pos[None, :, :]
            dmat = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dmat, np.inf)
            peer_counts = np.sum(dmat < self.peer_sensor_radius, axis=1)
        else:
            peer_counts = np.zeros(self.num_agents, dtype=int)

        for i in range(self.num_agents):
            p_msg = Point()
            p_msg.x = float(pos[i, 0])
            p_msg.y = float(pos[i, 1])
            p_msg.z = float(self.latest_headings[i])
            self.state_pubs[i].publish(p_msg)

            c_msg = Float32()
            c_msg.data = float(cue_vals[i])
            self.cue_pubs[i].publish(c_msg)

            n_msg = Int32()
            n_msg.data = int(peer_counts[i])
            self.peers_pubs[i].publish(n_msg)

        return cue_vals

    def _build_metadata(self, stop_reason: str) -> Dict[str, Any]:
        """Assemble full run metadata dictionary stored as `meta_json` inside `.npz`."""
        kpis = self.collector.compute_summary_kpis()
        kpis["stop_reason"] = str(stop_reason)
        return {
            "run_id":             self.run_id,
            "timestamp":          datetime.datetime.now().isoformat(timespec="seconds"),
            "config_file":        self.config_file,
            "run_tag":            self.run_tag,
            "scenario_type":      self.scenario_type,
            "algorithm_mode":     self.algorithm_mode,
            "subscribe_mode":     self.subscribe_mode,
            "num_agents":         self.num_agents,
            "env_size_x":         self.env_size_x,
            "env_size_y":         self.env_size_y,
            "wall_type":          self.wall_type,
            "has_obstacle":       self.has_obstacle,
            "obstacle_pos":       self.obs_pos.tolist(),
            "obstacle_radius":    self.obs_radius,
            "obstacle_shape":     self.obs_shape,
            "cue_enabled":        self.cue_enabled,
            "cue_field":          self.cue_cfg,
            "dt":                 self.dt,
            "time_steps":         self.time_steps,
            "cluster_radius":     self.cluster_radius,
            "peer_sensor_radius": self.peer_sensor_radius,
            "seed":               self.seed,
            "control_params":     self.active_control_params,
            "kinematics_params":  self.kin_params,
            "cmd_agents_heard":   int(np.sum(self.cmd_received)),
            "fsm_agents_heard":   int(np.sum(self.fsm_received)),
            "fsm_topic_active":   bool(np.any(self.fsm_received)),
            "summary_kpis":       kpis,
        }

    def finalize_and_save(self, stop_reason: str = "completed") -> List[Tuple[str, str]]:
        """
        Save the `.npz` mission archive, export the headless 2x3 performance PNG
        report (and optional GIF) directly into `results/`, and print a clear
        green terminal guide. Idempotent across normal completion and Ctrl+C.
        """
        if self._finalized:
            return []
        self._finalized = True

        try:
            self.timer.cancel()
        except Exception:
            pass

        saved_outputs: List[Tuple[str, str]] = []
        if len(self.collector) == 0:
            self.get_logger().warning("No simulation steps were recorded; skipping archive export.")
            self.vis._close_live_animation()
            return saved_outputs

        meta = self._build_metadata(stop_reason=stop_reason)
        kpis = meta["summary_kpis"]
        arr = self.collector.build_arrays()

        # 1. Always save structured `.npz` archive to `results/` for `sim_lab4_replay`
        os.makedirs(self.log_dir, exist_ok=True)
        npz_path = os.path.join(self.log_dir, f"{self.run_id}.npz")
        self.collector.save_npz(npz_path, meta)
        saved_outputs.append(("Run Archive (.npz)", npz_path))

        # Optional arrays for plotting
        oc_arg = arr["obs_clearance_hist"] if len(arr["obs_clearance_hist"]) > 0 else None
        gf_arg = arr["global_frac_hist"] if len(arr["global_frac_hist"]) > 0 else None
        lf_arg = arr["local_frac_hist"] if len(arr["local_frac_hist"]) > 0 else None
        sel_arg = arr["selectivity_hist"] if len(arr["selectivity_hist"]) > 0 else None

        # 2. Export headless 2x3 performance report PNG flat into `results/`
        if self.save_report_on_exit:
            os.makedirs(self.reports_dir, exist_ok=True)
            report_png = os.path.join(self.reports_dir, f"{self.run_id}_report.png")
            self.vis.plot_lab4_aggregation_metrics(
                t_data=arr["t_data"],
                state_history=arr["state_history"],
                dispersion_hist=arr["dispersion_hist"],
                mean_dist_hist=arr["mean_dist_hist"],
                min_dist_hist=arr["min_dist_hist"],
                cluster_count_hist=arr["cluster_count_hist"],
                largest_cluster_hist=arr["largest_cluster_hist"],
                stopped_frac_hist=arr["stopped_frac_hist"],
                fsm_state_hist=arr["fsm_state_hist"],
                speed_hist=arr["speed_hist"],
                obs_clearance_hist=oc_arg,
                global_frac_hist=gf_arg,
                local_frac_hist=lf_arg,
                selectivity_hist=sel_arg,
                t50_sec=kpis.get("t50_sec"),
                save_path=report_png,
                show_plot=False,
            )
            saved_outputs.append(("2x3 Performance Plot", report_png))

        # 3. Optionally export offline animated replay GIF flat into `results/`
        if self.save_gif_on_exit:
            os.makedirs(self.reports_dir, exist_ok=True)
            gif_path = os.path.join(self.reports_dir, f"{self.run_id}_replay.gif")
            try:
                self.vis.export_lab4_gif(
                    t_data=arr["t_data"],
                    state_history=arr["state_history"],
                    dispersion_hist=arr["dispersion_hist"],
                    mean_dist_hist=arr["mean_dist_hist"],
                    fsm_state_hist=arr["fsm_state_hist"],
                    global_frac_hist=gf_arg,
                    local_frac_hist=lf_arg,
                    selectivity_hist=sel_arg,
                    cluster_count_hist=arr["cluster_count_hist"],
                    stopped_frac_hist=arr["stopped_frac_hist"],
                    gif_path=gif_path,
                    stride=self.gif_stride,
                    fps=self.gif_fps,
                )
                saved_outputs.append(("Replay Animation GIF", gif_path))
            except Exception as exc:
                self.get_logger().warning(f"Could not export GIF: {exc}")

        # 4. Optional legacy coursework 2x3 aggregation popup (disabled by default)
        if self.show_legacy_plots:
            self.vis.plot_aggregation_metrics(
                t_data=arr["t_data"],
                state_history=arr["full_state_history"],
                dt=self.dt,
                save_prompt=False,
            )

        self.vis._close_live_animation()

        # Console KPI summary
        print("\n" + "=" * 74)
        print(f"  LAB 4 RUN SUMMARY — {self.run_id}  ({stop_reason})")
        print("=" * 74)
        print(
            f"  Scenario / Algo   : {self.scenario_type}  |  {self.algorithm_mode}  |  "
            f"subs={self.subscribe_mode}"
        )
        print(
            f"  Arena / Duration  : N={self.num_agents}, wall={self.wall_type}, "
            f"obs={self.obs_shape if self.has_obstacle else 'none'}  |  "
            f"{kpis['actual_steps']} steps ({kpis['duration_s']:.1f} s)"
        )
        print(
            f"  Spatial Cohesion  : D(t) {kpis['initial_dispersion_m']:.2f} -> "
            f"{kpis['final_dispersion_m']:.2f} m ({kpis['dispersion_reduction_pct']:+.1f}%)  |  "
            f"mean_dist={kpis['final_mean_dist_m']:.2f} m"
        )
        print(
            f"  Clustering        : largest_cluster={kpis['final_largest_cluster']*100:.0f}%  |  "
            f"clusters={kpis['final_cluster_count']}  |  "
            f"stopped/wait={kpis['final_stopped_frac']*100:.0f}%"
        )
        if self.cue_enabled and kpis["final_global_frac"] is not None:
            t50_str = f"{kpis['t50_sec']:.1f} s" if kpis["t50_sec"] is not None else "n/a"
            print(
                f"  Cue Selectivity   : Global={kpis['final_global_frac']*100:.0f}% "
                f"(tail20={kpis['mean_global_frac_last20']*100:.0f}%)  |  "
                f"Local={kpis['final_local_frac']*100:.0f}%  |  "
                f"S={kpis['final_selectivity']*100:+.0f}%  |  T_50={t50_str}"
            )
        obs_str = (
            f"  |  min_obs_clr={kpis['min_obs_clearance_m']:.2f} m"
            if kpis["min_obs_clearance_m"] is not None
            else ""
        )
        print(
            f"  Safety & Mobility : min_sep={kpis['min_inter_agent_dist_m']:.2f} m  |  "
            f"collision_steps={kpis['collision_steps']}  |  "
            f"mean_speed={kpis['mean_speed_mps']:.2f} m/s{obs_str}"
        )
        if not meta["fsm_topic_active"] and self.algorithm_mode != "potential_field":
            print(_color(
                "  [Note] No /agent_*/fsm_state messages received (legacy agent node?); stopped fraction inferred from speed.",
                _ANSI_AMBER_BOLD,
            ))
        print("=" * 74)

        _print_saved_files(saved_outputs)
        return saved_outputs

    def timer_callback(self) -> None:
        if self._finalized:
            return

        # 1. Brief startup handshake so all agent nodes subscribe & respond before t=0
        if not self._sim_started:
            self._publish_states_and_sensors()
            elapsed = time.monotonic() - self._start_wall_time
            if np.all(self.cmd_received) or elapsed >= self.startup_wait_s:
                self._sim_started = True
                self.get_logger().info(
                    f"[Lab 4 Sim] Starting clock (heard cmd_vel from "
                    f"{int(np.sum(self.cmd_received))}/{self.num_agents} agents in {elapsed:.2f}s)."
                )
            return

        # 2. Active simulation stepping (logs t = 0 .. (time_steps-1)*dt)
        if self.current_step < self.time_steps:
            t_now = float(self.current_step) * self.dt
            pos = self._current_positions()
            cue_vals = (
                CoordinationAlgorithm.evaluate_cue_field(pos, self.cue_cfg)
                if self.cue_enabled
                else np.zeros(self.num_agents, dtype=float)
            )
            speeds = np.linalg.norm(self.latest_commands, axis=1)

            # Use explicit FSM states when active; otherwise infer stagnation from speed
            fsm_arg = self.latest_fsm_states if np.any(self.fsm_received) else None
            metrics = CoordinationAlgorithm.compute_aggregation_metrics(
                positions=pos,
                cluster_radius=self.cluster_radius,
                cue_cfg=self.cue_cfg if self.cue_enabled else None,
                has_obstacle=self.has_obstacle,
                obs_pos=self.obs_pos if self.has_obstacle else None,
                obs_radius=self.obs_radius,
                fsm_states=fsm_arg,
                speeds=speeds,
                stagnation_speed=0.08,
            )

            self.collector.record_step(
                t_sec=t_now,
                positions=pos,
                headings=self.latest_headings,
                commands_xy=self.latest_commands,
                fsm_states=self.latest_fsm_states,
                wait_timers=self.latest_wait_timers,
                cue_vals=cue_vals,
                metrics=metrics,
            )

            # Optional live 2-panel dashboard update (throttled by viz_stride)
            if self.vis.enable_live and (
                self.current_step % self.viz_stride == 0
                or self.current_step == self.time_steps - 1
            ):
                gf_arg = self.collector.global_frac_list if self.cue_enabled else None
                lf_arg = self.collector.local_frac_list if self.cue_enabled else None
                sel_arg = self.collector.selectivity_list if self.cue_enabled else None
                self.vis.update_lab4_animation_step(
                    t_hist=self.collector.t_list,
                    state_history=self.collector.state_3dof_list,
                    dispersion_hist=self.collector.dispersion_list,
                    mean_dist_hist=self.collector.mean_dist_list,
                    fsm_state_hist=self.collector.fsm_state_list,
                    global_frac_hist=gf_arg,
                    local_frac_hist=lf_arg,
                    selectivity_hist=sel_arg,
                    cluster_count_hist=self.collector.cluster_count_list,
                    stopped_frac_hist=self.collector.stopped_frac_list,
                    status_text="RUNNING",
                )

            # Advance 1st-order kinematics inside MultiAgentArena (enforces wall/obstacle occupancy)
            self.sim.update_states(self.latest_commands)
            self.sim.states[:, 0] = np.clip(self.sim.states[:, 0], 0.25, self.env_size_x - 0.25)
            self.sim.states[:, 1] = np.clip(self.sim.states[:, 1], 0.25, self.env_size_y - 0.25)

            # Broadcast updated states & local Kilobot sensors for next control cycle
            self._publish_states_and_sensors()
            self.current_step += 1

        # 3. Clean completion: save archive, export 2x3 figure, and exit for launch auto-shutdown
        elif self.current_step >= self.time_steps:
            self.get_logger().info("Simulation complete. Saving archive and exporting Lab 4 report...")
            self.finalize_and_save(stop_reason="completed")
            raise SystemExit


# Backward-compatible alias if external scripts import SwarmAggrSimNode
SwarmAggrSimNode = Lab4SimNode


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Lab4SimNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        if not node._finalized:
            node.finalize_and_save(stop_reason="interrupted")
    finally:
        if not node._finalized:
            node.finalize_and_save(stop_reason="shutdown")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
