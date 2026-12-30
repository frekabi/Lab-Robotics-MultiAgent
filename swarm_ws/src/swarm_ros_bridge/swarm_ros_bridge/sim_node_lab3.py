#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab3_node.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/sim_lab3_node.py
Description:        ROS 2 Simulation Coordinator, Physics Engine, Live Dashboard,
                    and Offline Data Collector for Lab 3: Swarm Flocking &
                    Formation Control (COMP4241, Durham University).

                    Replaces/extends the coursework `sim_form_node.py` with:
                      1. Auto-discovery of `<swarm_ws>/sim_lab3_params.yml`
                         (with seamless fallback to legacy `sim_form_params.yml`).
                      2. Full compatibility with `agent_node_lab3.py` (and legacy
                         `agent_form_node.py`):
                           Publishes:
                             - /agent_<i>/pose          (geometry_msgs/msg/Pose)
                             - /agent_<i>/vel           (geometry_msgs/msg/Twist)
                           Subscribes:
                             - /agent_<i>/cmd_vel       (geometry_msgs/msg/Twist)
                             - /agent_<i>/control_force (geometry_msgs/msg/Vector3)
                               [x = Fx, y = Fy, z = ||F_i|| for Lecture 4 F_T]
                      3. Structured `.npz` mission data collector saving every
                         array and metadata field required by `visualizer.py`
                         and `sim_lab3_replay.py` (offline replay, 2x3 reports,
                         topology comparisons, and sensitivity studies).
                      4. Headless high-DPI 2x3 performance figure export (and
                         optional animated GIF) on completion, with a clear
                         green terminal guide pointing to all saved files.
                      5. Safe startup warmup (`startup_wait_s`) so all agents
                         receive initial poses before step 0 is logged, plus
                         graceful partial archive saving on Ctrl+C.

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       September 2026 (Updated December 2026 for Lab 3)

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
from geometry_msgs.msg import Pose, Twist, Vector3

try:
    from .multi_agent_gym import MultiAgentArena
    from .swarm_sim import SwarmSimulation
    from .coordination_lib import CoordinationAlgorithm
    from .visualizer import EnvironmentVisualizer
    from .agent_node_lab3 import _resolve_config_file, get_lab3_student_settings
except ImportError:
    from swarm_ros_bridge.multi_agent_gym import MultiAgentArena
    from swarm_ros_bridge.swarm_sim import SwarmSimulation
    from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm
    from swarm_ros_bridge.visualizer import EnvironmentVisualizer
    from swarm_ros_bridge.agent_node_lab3 import _resolve_config_file, get_lab3_student_settings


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
    # Expected layout: <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/sim_lab3_node.py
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
    print(_color("  SAVED LAB 3 OUTPUT FILE(S) — Open from your swarm_ws/ folder:", _ANSI_GREEN_BOLD))
    for label, path in saved_items:
        rel_path = os.path.relpath(path, os.getcwd())
        abs_path = os.path.abspath(path)
        print(_color(f"    ✓ {label:22s}: {rel_path}", _ANSI_GREEN_BOLD))
        if abs_path != rel_path:
            print(_color(f"      {'':22s}  (Full path: {abs_path})", _ANSI_GREEN))
    print(_color("  Tip: Replay, compare topologies, or plot sensitivity sweeps with:", _ANSI_GREEN))
    print(_color("       ros2 run swarm_ros_bridge sim_lab3_replay", _ANSI_GREEN))
    print(_color(bar, _ANSI_GREEN_BOLD) + "\n")


class Lab3DataCollector:
    """
    Structured time-series collector for Lab 3 (Flocking & Formation Control).
    Stores every state, command, uncapped control force, and Lecture 4 metric
    needed for offline replay, 2x3 reports, topology comparisons, and gain
    sensitivity sweeps inside a self-contained `.npz` archive (`allow_pickle=False`).
    """

    def __init__(
        self,
        num_agents: int,
        scenario_type: str,
        target_positions: Optional[np.ndarray],
        adjacency_active: np.ndarray,
        adjacency_full: np.ndarray,
        adjacency_prox: np.ndarray,
        leader_ids: Sequence[int],
    ) -> None:
        self.num_agents = int(num_agents)
        self.scenario_type = str(scenario_type)
        self.target_positions = (
            np.asarray(target_positions, dtype=float)
            if (target_positions is not None and len(target_positions) > 0)
            else None
        )
        self.adjacency_active = np.asarray(adjacency_active, dtype=np.int64)
        self.adjacency_full = np.asarray(adjacency_full, dtype=np.int64)
        self.adjacency_prox = np.asarray(adjacency_prox, dtype=np.int64)
        self.leader_ids = np.asarray(list(leader_ids), dtype=np.int64)

        self.t_list: List[float] = []
        self.state_3dof_list: List[np.ndarray] = []    # [x, y, theta]
        self.full_state_list: List[np.ndarray] = []    # [x, y, vx, vy]
        self.commands_list: List[np.ndarray] = []      # [v, omega]
        self.forces_list: List[np.ndarray] = []        # [Fx, Fy, ||F_i||]

        self.alignment_list: List[float] = []          # Lecture 4 psi in [0, 1]
        self.cohesiveness_list: List[float] = []       # Lecture 4 D = sigma_c / mu_c
        self.mean_radius_list: List[float] = []        # mu_c (m)
        self.dispersion_list: List[float] = []         # mean ||p_i - p_c||^2 (m^2)
        self.total_force_list: List[float] = []        # Lecture 4 F_T = sum ||F_i||
        self.min_dist_list: List[float] = []           # min_{i!=j} ||p_i - p_j|| (m)
        self.mean_dist_list: List[float] = []          # mean pairwise distance (m)
        self.centroid_list: List[np.ndarray] = []      # [xc, yc]
        self.pos_err_list: List[float] = []            # mean ||p_i - p_i*|| (m)
        self.shape_err_list: List[float] = []          # mean edge offset error (m)

    def record_step(
        self,
        t_sec: float,
        states_3dof: np.ndarray,
        commands_vw: np.ndarray,
        forces_xyz: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        metrics: Dict[str, Any],
    ) -> None:
        """Append one simulation timestep snapshot to all collector buffers."""
        s3 = np.asarray(states_3dof, dtype=float).copy()
        pos = s3[:, :2]
        centroid = np.mean(pos, axis=0)
        radii = np.linalg.norm(pos - centroid, axis=1)
        dispersion = float(np.mean(radii ** 2)) if self.num_agents > 0 else 0.0

        if self.num_agents > 1:
            diff = pos[:, None, :] - pos[None, :, :]
            dmat = np.linalg.norm(diff, axis=2)
            mean_dist = float(np.sum(dmat) / (self.num_agents * (self.num_agents - 1)))
        else:
            mean_dist = 0.0

        self.t_list.append(float(t_sec))
        self.state_3dof_list.append(s3)
        self.full_state_list.append(np.column_stack((pos, vx, vy)).astype(float))
        self.commands_list.append(np.asarray(commands_vw, dtype=float).copy())
        self.forces_list.append(np.asarray(forces_xyz, dtype=float).copy())

        self.alignment_list.append(float(metrics["alignment"]))
        self.cohesiveness_list.append(float(metrics["cohesiveness"]))
        self.mean_radius_list.append(float(metrics["mean_radius"]))
        self.dispersion_list.append(dispersion)
        ft_val = metrics["total_force"]
        self.total_force_list.append(float(ft_val) if ft_val is not None else 0.0)
        self.min_dist_list.append(float(metrics["min_inter_agent_dist"]))
        self.mean_dist_list.append(mean_dist)
        self.centroid_list.append(centroid.copy())

        if self.target_positions is not None:
            pe = metrics["formation_pos_error"]
            se = metrics["formation_shape_error"]
            self.pos_err_list.append(float(pe) if pe is not None else 0.0)
            self.shape_err_list.append(float(se) if se is not None else 0.0)

    def __len__(self) -> int:
        return len(self.t_list)

    def build_arrays(self) -> Dict[str, np.ndarray]:
        """Convert buffered lists to typed NumPy arrays ready for plotting/saving."""
        n = self.num_agents
        has_tgt = self.target_positions is not None and len(self.pos_err_list) > 0
        return {
            "t_data":                np.asarray(self.t_list, dtype=np.float64),
            "state_history":         np.asarray(self.state_3dof_list, dtype=np.float64) if self.state_3dof_list else np.zeros((0, n, 3)),
            "full_state_history":    np.asarray(self.full_state_list, dtype=np.float64) if self.full_state_list else np.zeros((0, n, 4)),
            "commands_history":      np.asarray(self.commands_list, dtype=np.float64) if self.commands_list else np.zeros((0, n, 2)),
            "forces_history":        np.asarray(self.forces_list, dtype=np.float64) if self.forces_list else np.zeros((0, n, 3)),
            "alignment_hist":        np.asarray(self.alignment_list, dtype=np.float64),
            "cohesiveness_hist":     np.asarray(self.cohesiveness_list, dtype=np.float64),
            "mean_radius_hist":      np.asarray(self.mean_radius_list, dtype=np.float64),
            "dispersion_hist":       np.asarray(self.dispersion_list, dtype=np.float64),
            "force_hist":            np.asarray(self.total_force_list, dtype=np.float64),
            "min_dist_hist":         np.asarray(self.min_dist_list, dtype=np.float64),
            "mean_dist_hist":        np.asarray(self.mean_dist_list, dtype=np.float64),
            "centroid_hist":         np.asarray(self.centroid_list, dtype=np.float64) if self.centroid_list else np.zeros((0, 2)),
            "pos_err_hist":          np.asarray(self.pos_err_list, dtype=np.float64) if has_tgt else np.zeros((0,), dtype=np.float64),
            "shape_err_hist":        np.asarray(self.shape_err_list, dtype=np.float64) if has_tgt else np.zeros((0,), dtype=np.float64),
            "target_positions":      self.target_positions.astype(np.float64) if self.target_positions is not None else np.zeros((0, 2)),
            "adjacency_matrix":      self.adjacency_active,
            "adjacency_matrix_full": self.adjacency_full,
            "adjacency_matrix_prox": self.adjacency_prox,
            "leader_ids":            self.leader_ids,
        }

    def compute_summary_kpis(self, collision_threshold: float = 0.35, settle_tol: float = 0.50) -> Dict[str, Any]:
        """Compute scalar summary KPIs saved into `meta_json` for instant replay tables."""
        arr = self.build_arrays()
        t = arr["t_data"]
        if len(t) == 0:
            return {"actual_steps": 0, "duration_s": 0.0}

        psi = arr["alignment_hist"]
        coh = arr["cohesiveness_hist"]
        ft = arr["force_hist"]
        dmin = arr["min_dist_hist"]
        dmean = arr["mean_dist_hist"]
        states = arr["state_history"]

        def _first_time_above(vals: np.ndarray, thresh: float) -> Optional[float]:
            idx = np.where(vals >= thresh)[0]
            return round(float(t[idx[0]]), 2) if len(idx) > 0 else None

        # Circular heading spread (deg) at final frame
        th_end = states[-1, :, 2]
        mean_angle = math.atan2(float(np.mean(np.sin(th_end))), float(np.mean(np.cos(th_end))))
        ang_diffs = np.degrees(np.arctan2(np.sin(th_end - mean_angle), np.cos(th_end - mean_angle)))
        heading_std_deg = float(np.std(ang_diffs))

        # Target shape reference cohesiveness D*
        target_d = None
        if self.target_positions is not None and len(self.target_positions) == self.num_agents:
            tc = np.mean(self.target_positions, axis=0)
            tr = np.linalg.norm(self.target_positions - tc, axis=1)
            if len(tr) > 1 and float(np.mean(tr)) > 1e-9:
                target_d = round(float(np.std(tr, ddof=1) / np.mean(tr)), 4)

        # Formation tracking & settling metrics (leader_follower)
        init_pos_err = None
        final_pos_err = None
        final_shape_err = None
        min_pos_err = None
        settling_time_s = None
        if len(arr["pos_err_hist"]) > 0:
            perr = arr["pos_err_hist"]
            serr = arr["shape_err_hist"]
            init_pos_err = round(float(perr[0]), 4)
            final_pos_err = round(float(perr[-1]), 4)
            final_shape_err = round(float(serr[-1]), 4)
            min_pos_err = round(float(np.min(perr)), 4)
            # First timestep after which pos_err remains <= settle_tol
            above = np.where(perr > settle_tol)[0]
            if len(above) == 0:
                settling_time_s = round(float(t[0]), 2)
            elif above[-1] + 1 < len(t):
                settling_time_s = round(float(t[above[-1] + 1]), 2)

        # Timesteps where any pair violated collision threshold
        collision_steps = int(np.sum(dmin < collision_threshold))

        return {
            "actual_steps":           int(len(t)),
            "duration_s":             round(float(t[-1] - t[0]), 2),
            "initial_alignment_psi":  round(float(psi[0]), 4),
            "final_alignment_psi":    round(float(psi[-1]), 4),
            "mean_alignment_psi":     round(float(np.mean(psi)), 4),
            "time_to_psi_0_90_s":     _first_time_above(psi, 0.90),
            "time_to_psi_0_95_s":     _first_time_above(psi, 0.95),
            "heading_std_final_deg":  round(heading_std_deg, 2),
            "initial_cohesiveness_d": round(float(coh[0]), 4),
            "final_cohesiveness_d":   round(float(coh[-1]), 4),
            "target_cohesiveness_d":  target_d,
            "mean_total_force":       round(float(np.mean(ft)), 4),
            "peak_total_force":       round(float(np.max(ft)), 4),
            "final_total_force":      round(float(ft[-1]), 4),
            "min_inter_agent_dist_m": round(float(np.min(dmin)), 4),
            "final_mean_dist_m":      round(float(dmean[-1]), 4),
            "collision_steps":        collision_steps,
            "collision_threshold_m":  float(collision_threshold),
            "initial_pos_err_m":      init_pos_err,
            "final_pos_err_m":        final_pos_err,
            "min_pos_err_m":          min_pos_err,
            "final_shape_err_m":      final_shape_err,
            "settling_time_s":        settling_time_s,
            "settle_tol_m":           float(settle_tol),
        }

    def save_npz(self, filepath: str, metadata: Dict[str, Any]) -> str:
        """Write compressed `.npz` archive containing all numeric arrays and JSON metadata."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        arrays = self.build_arrays()
        arrays["meta_json"] = np.array(json.dumps(metadata), dtype=str)
        np.savez_compressed(filepath, **arrays)
        return filepath


class Lab3SimNode(Node):
    """
    ROS 2 Simulation Node for Lab 3 (Flocking & Viscoelastic Formation Control).
    Integrates 3-DoF unicycle kinematics, logs full Lecture 4 datasets to `.npz`,
    drives optional live dashboard visualization, and exports headless 2x3 reports.
    """

    def __init__(self) -> None:
        super().__init__("lab3_sim_node")

        # Declare configurable launch / CLI parameters
        self.declare_parameter("config_file", "")
        self.declare_parameter("network_type", "")
        self.declare_parameter("controller_mode", "")
        self.declare_parameter("subscribe_mode", "")
        self.declare_parameter("gains_json", "")
        self.declare_parameter("run_tag", "")
        self.declare_parameter("dt", 0.1)
        self.declare_parameter("time_steps", 400)
        self.declare_parameter("log_dir", "lab3_logs")
        self.declare_parameter("reports_dir", "lab3_reports")
        self.declare_parameter("enable_live_viz", True)
        self.declare_parameter("viz_stride", 2)
        self.declare_parameter("sim_rate_scale", 1.0)
        self.declare_parameter("startup_wait_s", 1.5)
        self.declare_parameter("save_report_on_exit", True)
        self.declare_parameter("save_gif_on_exit", False)
        self.declare_parameter("gif_stride", 6)
        self.declare_parameter("gif_fps", 10.0)
        self.declare_parameter("show_legacy_plots", False)

        # Load YAML scenario configuration
        cfg_arg = str(self.get_parameter("config_file").value).strip()
        self.config_file = _resolve_config_file(cfg_arg)
        with open(self.config_file, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.scenario_type = str(config.get("scenario_type", "flocking"))
        arena_params = config["arena_params"]
        init_states = np.asarray(config["initial_conditions"]["states_3dof"], dtype=float)
        raw_targets = config["initial_conditions"].get("target_positions", [])
        self.target_positions: Optional[np.ndarray] = (
            np.asarray(raw_targets, dtype=float) if len(raw_targets) > 0 else None
        )
        self.leader_ids: List[int] = [int(x) for x in config["agents"].get("leader_ids", [])]
        self.adj_full = np.asarray(config["initial_conditions"]["adjacency_matrix_full"], dtype=int)
        self.adj_prox = np.asarray(config["initial_conditions"]["adjacency_matrix_prox"], dtype=int)

        meta = config.get("lab3_metadata", {})
        self.seed = meta.get("seed", None)
        self.safe_dist = float(meta.get("safe_dist", 2.0))
        self.target_angle_deg = float(meta["target_angle_deg"]) if meta.get("target_angle_deg") is not None else 30.0
        self.neighbor_radius = meta.get("neighbor_radius", None)
        self.max_neighbors = meta.get("max_neighbors", None)

        # Resolve active network, controller & gains (mirrors agent_node_lab3.py)
        student = get_lab3_student_settings()
        self.network_type = (
            str(self.get_parameter("network_type").value).strip()
            or str(student["network_type"])
        )
        if self.network_type not in ("fully_connected", "proximity_conditioned"):
            self.network_type = "proximity_conditioned"
        self.active_adj = self.adj_full if self.network_type == "fully_connected" else self.adj_prox

        raw_mode = (
            str(self.get_parameter("controller_mode").value).strip()
            or str(student["controller_mode"])
        )
        if raw_mode == "auto":
            self.controller_mode = "flocking" if self.scenario_type == "flocking" else "viscoelastic"
        elif raw_mode in ("flocking", "first_order", "undamped", "viscoelastic"):
            self.controller_mode = raw_mode
        else:
            self.controller_mode = "flocking" if self.scenario_type == "flocking" else "viscoelastic"

        sub_arg = str(self.get_parameter("subscribe_mode").value).strip().lower()
        if sub_arg in ("all", "neighbors_only"):
            self.subscribe_mode = sub_arg
        else:
            self.subscribe_mode = "all" if bool(student["subscribe_all_agents"]) else "neighbors_only"

        flock_params = dict(student["flocking"])
        form_params = dict(student["formation"])
        kin_params = dict(student["kinematics"])
        gains_raw = str(self.get_parameter("gains_json").value).strip()
        if gains_raw:
            overrides = json.loads(gains_raw)
            for key, val in overrides.items():
                if key in flock_params:
                    flock_params[key] = float(val)
                elif key in form_params:
                    form_params[key] = float(val)
                elif key in kin_params:
                    kin_params[key] = float(val)

        if self.controller_mode == "flocking":
            self.active_control_params = flock_params
        elif self.controller_mode == "first_order":
            self.active_control_params = {
                "epsilon": form_params["epsilon"],
                "gamma":   form_params["gamma"],
            }
        elif self.controller_mode == "undamped":
            self.active_control_params = {
                "k":       form_params["k"],
                "c":       0.0,
                "gamma":   form_params["gamma"],
                "gamma_c": 0.0,
            }
        else:
            self.active_control_params = {
                "k":       form_params["k"],
                "c":       form_params["c"],
                "gamma":   form_params["gamma"],
                "gamma_c": form_params["gamma_c"],
            }
        self.kin_params = kin_params

        # Simulation timing & output settings
        self.num_agents = int(arena_params["num_agents"])
        self.dt = max(0.02, float(self.get_parameter("dt").value))
        self.time_steps = max(1, int(self.get_parameter("time_steps").value))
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

        # Resolve output directories relative to workspace root if relative paths passed
        ws_root = _default_workspace_root()
        raw_log_dir = str(self.get_parameter("log_dir").value).strip() or "lab3_logs"
        raw_rep_dir = str(self.get_parameter("reports_dir").value).strip() or "lab3_reports"
        self.log_dir = raw_log_dir if os.path.isabs(raw_log_dir) else str(ws_root / raw_log_dir)
        self.reports_dir = raw_rep_dir if os.path.isabs(raw_rep_dir) else str(ws_root / raw_rep_dir)

        # Build unique run_id
        ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        scen_short = "flock" if self.scenario_type == "flocking" else "LF"
        net_short = "full" if self.network_type == "fully_connected" else "prox"
        base_id = f"run_{ts_str}_{scen_short}_{self.controller_mode}_{net_short}"
        self.run_id = f"{base_id}_{self.run_tag}" if self.run_tag else base_id

        # Graph-theoretic Lecture 4 stability metadata
        gamma_ref = float(self.active_control_params.get("gamma", 0.16))
        self.graph_metrics = {
            "active":                CoordinationAlgorithm.compute_viscoelastic_stability_bound(self.active_adj, gamma_ref),
            "fully_connected":       CoordinationAlgorithm.compute_viscoelastic_stability_bound(self.adj_full, gamma_ref),
            "proximity_conditioned": CoordinationAlgorithm.compute_viscoelastic_stability_bound(self.adj_prox, gamma_ref),
        }
        self.stability_warning = bool(
            self.controller_mode in ("viscoelastic", "undamped")
            and self.graph_metrics["active"]["k_max"] is not None
            and float(self.active_control_params.get("k", 0.0)) >= self.graph_metrics["active"]["k_max"]
        )

        # Initialize arena & kinematics simulator
        self.env = MultiAgentArena(**arena_params)
        self.sim = SwarmSimulation(
            env=self.env,
            num_agents=self.num_agents,
            kinematics_order=1,
            dt=self.dt,
        )
        self.sim.states = init_states.copy()
        self.sim.state_history = []
        self.full_state_history: List[np.ndarray] = []

        # Structured offline data collector
        self.collector = Lab3DataCollector(
            num_agents=self.num_agents,
            scenario_type=self.scenario_type,
            target_positions=self.target_positions,
            adjacency_active=self.active_adj,
            adjacency_full=self.adj_full,
            adjacency_prox=self.adj_prox,
            leader_ids=self.leader_ids,
        )

        # Initialize visualizer in Lab 3 2-panel dashboard mode
        self.vis = EnvironmentVisualizer(
            env_size_x=self.env.env_size_x,
            env_size_y=self.env.env_size_y,
            occupancy_map=self.env.occupancy_map,
            num_agents=self.num_agents,
            obstacles=[],
            leader_indices=self.leader_ids,
            lab3_mode=True,
            enable_live=self.enable_live_viz,
        )
        self.vis.configure_lab3_formation(
            adjacency=self.active_adj,
            scenario=self.scenario_type,
            network_type=self.network_type,
            controller_name=self.controller_mode,
            target_positions=self.target_positions,
            leader_indices=self.leader_ids,
            safe_dist=self.safe_dist,
            target_angle_deg=self.target_angle_deg,
            max_time=self.time_steps * self.dt,
            control_params=self.active_control_params,
            enable_live=self.enable_live_viz,
        )

        # ROS 2 Publishers & Subscribers
        self.pose_pubs = []
        self.vel_pubs = []
        self.latest_commands = np.zeros((self.num_agents, 2), dtype=float)
        self.latest_forces = np.zeros((self.num_agents, 3), dtype=float)
        self.cmd_received = np.zeros(self.num_agents, dtype=bool)
        self.force_received = np.zeros(self.num_agents, dtype=bool)

        for i in range(self.num_agents):
            self.pose_pubs.append(self.create_publisher(Pose, f"/agent_{i}/pose", 10))
            self.vel_pubs.append(self.create_publisher(Twist, f"/agent_{i}/vel", 10))
            self.create_subscription(
                Twist,
                f"/agent_{i}/cmd_vel",
                lambda msg, aid=i: self.cmd_callback(msg, aid),
                10,
            )
            self.create_subscription(
                Vector3,
                f"/agent_{i}/control_force",
                lambda msg, aid=i: self.force_callback(msg, aid),
                10,
            )

        # State counters & startup handshake
        self.current_step = 0
        self._finalized = False
        self._sim_started = (self.startup_wait_s <= 0.0)
        self._start_wall_time = time.monotonic()

        # Publish initial state immediately so agents wake up fast
        self._publish_states(np.zeros(self.num_agents), np.zeros(self.num_agents))

        timer_period = self.dt / self.sim_rate_scale
        self.timer = self.create_timer(timer_period, self.timer_callback)

        self.get_logger().info(
            f"[Lab 3 Sim] Started run_id='{self.run_id}' | scenario={self.scenario_type} | "
            f"ctrl={self.controller_mode} | net={self.network_type} | N={self.num_agents} | "
            f"steps={self.time_steps} (dt={self.dt:.2f}s, rate={self.sim_rate_scale:.1f}x) | "
            f"live_viz={self.vis.enable_live}"
        )
        if self.stability_warning:
            k_max = self.graph_metrics["active"]["k_max"]
            self.get_logger().warning(
                f"[Lecture 4 Stability Warning] k={self.active_control_params.get('k')} >= "
                f"k_max={k_max} for {self.network_type} (d_max={self.graph_metrics['active']['d_max']})."
            )

    def cmd_callback(self, msg: Twist, agent_id: int) -> None:
        """Store latest unicycle command [v, omega] from agent node."""
        self.latest_commands[agent_id] = [float(msg.linear.x), float(msg.angular.z)]
        self.cmd_received[agent_id] = True

    def force_callback(self, msg: Vector3, agent_id: int) -> None:
        """Store latest uncapped Cartesian control force [Fx, Fy, ||F_i||]."""
        self.latest_forces[agent_id] = [float(msg.x), float(msg.y), float(msg.z)]
        self.force_received[agent_id] = True

    def _publish_states(self, vx: np.ndarray, vy: np.ndarray) -> None:
        """Broadcast current 3-DoF poses and 2-D Cartesian velocities to all agents."""
        for i in range(self.num_agents):
            pose_msg = Pose()
            pose_msg.position.x = float(self.sim.states[i, 0])
            pose_msg.position.y = float(self.sim.states[i, 1])
            pose_msg.orientation.z = float(self.sim.states[i, 2])
            self.pose_pubs[i].publish(pose_msg)

            vel_msg = Twist()
            vel_msg.linear.x = float(vx[i])
            vel_msg.linear.y = float(vy[i])
            self.vel_pubs[i].publish(vel_msg)

    def _build_metadata(self, stop_reason: str) -> Dict[str, Any]:
        """Assemble full run metadata dictionary stored as `meta_json` inside `.npz`."""
        kpis = self.collector.compute_summary_kpis()
        kpis["stop_reason"] = str(stop_reason)
        return {
            "run_id":                self.run_id,
            "timestamp":             datetime.datetime.now().isoformat(timespec="seconds"),
            "config_file":           self.config_file,
            "run_tag":               self.run_tag,
            "scenario_type":         self.scenario_type,
            "controller_mode":       self.controller_mode,
            "network_type":          self.network_type,
            "subscribe_mode":        self.subscribe_mode,
            "num_agents":            self.num_agents,
            "env_size_x":            float(self.env.env_size_x),
            "env_size_y":            float(self.env.env_size_y),
            "leader_ids":            self.leader_ids,
            "dt":                    self.dt,
            "time_steps":            self.time_steps,
            "seed":                  self.seed,
            "safe_dist":             self.safe_dist,
            "target_angle_deg":      self.target_angle_deg if self.scenario_type == "leader_follower" else None,
            "neighbor_radius":       self.neighbor_radius,
            "max_neighbors":         self.max_neighbors,
            "control_params":        self.active_control_params,
            "kinematics_params":     self.kin_params,
            "graph_metrics":         self.graph_metrics,
            "stability_warning":     self.stability_warning,
            "cmd_agents_heard":      int(np.sum(self.cmd_received)),
            "force_agents_heard":    int(np.sum(self.force_received)),
            "force_topic_active":    bool(np.any(self.force_received)),
            "summary_kpis":          kpis,
        }

    def finalize_and_save(self, stop_reason: str = "completed") -> List[Tuple[str, str]]:
        """
        Save the `.npz` mission archive, export the headless 2x3 performance PNG
        report (and optional GIF), and print a prominent green terminal guide.
        Idempotent: safe to call from both normal completion and `finally`.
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

        # 1. Always save structured `.npz` archive for `sim_lab3_replay.py`
        npz_path = os.path.join(self.log_dir, f"{self.run_id}.npz")
        self.collector.save_npz(npz_path, meta)
        saved_outputs.append(("Run Archive (.npz)", npz_path))

        run_report_dir = os.path.join(self.reports_dir, self.run_id)
        perr_arg = arr["pos_err_hist"] if len(arr["pos_err_hist"]) > 0 else None
        serr_arg = arr["shape_err_hist"] if len(arr["shape_err_hist"]) > 0 else None

        # 2. Export headless 2x3 performance figure (safe across macOS/Windows/Linux)
        if self.save_report_on_exit:
            os.makedirs(run_report_dir, exist_ok=True)
            report_png = os.path.join(run_report_dir, "lab3_performance_report.png")
            self.vis.plot_lab3_formation_metrics(
                t_data=arr["t_data"],
                state_history=arr["state_history"],
                alignment_hist=arr["alignment_hist"],
                cohesiveness_hist=arr["cohesiveness_hist"],
                force_hist=arr["force_hist"],
                min_dist_hist=arr["min_dist_hist"],
                pos_err_hist=perr_arg,
                shape_err_hist=serr_arg,
                save_path=report_png,
                show_plot=False,
            )
            saved_outputs.append(("2x3 Performance Plot", report_png))

        # 3. Optionally export offline animated GIF
        if self.save_gif_on_exit:
            os.makedirs(run_report_dir, exist_ok=True)
            gif_path = os.path.join(run_report_dir, "lab3_replay.gif")
            try:
                self.vis.export_lab3_gif(
                    t_data=arr["t_data"],
                    state_history=arr["state_history"],
                    alignment_hist=arr["alignment_hist"],
                    cohesiveness_hist=arr["cohesiveness_hist"],
                    force_hist=arr["force_hist"],
                    pos_err_hist=perr_arg,
                    gif_path=gif_path,
                    stride=self.gif_stride,
                    fps=self.gif_fps,
                )
                saved_outputs.append(("Replay Animation GIF", gif_path))
            except Exception as exc:
                self.get_logger().warning(f"Could not export GIF: {exc}")

        # 4. Optional legacy coursework 2x3 plots (disabled by default)
        if self.show_legacy_plots:
            targets = (
                self.target_positions
                if self.target_positions is not None
                else np.zeros((self.num_agents, 2))
            )
            self.vis.plot_states_6_subplots(arr["t_data"], arr["full_state_history"], targets)
            self.vis.plot_formation_metrics(arr["state_history"])

        self.vis._close_live_animation()

        # Console KPI summary
        print("\n" + "=" * 74)
        print(f"  LAB 3 RUN SUMMARY — {self.run_id}  ({stop_reason})")
        print("=" * 74)
        print(f"  Scenario / Ctrl   : {self.scenario_type}  |  {self.controller_mode}  |  {self.network_type}")
        print(f"  Steps / Duration  : {kpis['actual_steps']} steps  ({kpis['duration_s']:.1f} s)")
        print(
            f"  Alignment (psi)   : init={kpis['initial_alignment_psi']:.3f} -> "
            f"final={kpis['final_alignment_psi']:.3f}  (t_0.95={kpis['time_to_psi_0_95_s']} s)"
        )
        print(
            f"  Cohesiveness (D)  : init={kpis['initial_cohesiveness_d']:.3f} -> "
            f"final={kpis['final_cohesiveness_d']:.3f}  (target D*={kpis['target_cohesiveness_d']})"
        )
        print(
            f"  Control Effort FT : mean={kpis['mean_total_force']:.2f}  |  "
            f"peak={kpis['peak_total_force']:.2f}  |  final={kpis['final_total_force']:.2f}"
        )
        if kpis["final_pos_err_m"] is not None:
            print(
                f"  Formation Error   : init={kpis['initial_pos_err_m']:.3f} m -> "
                f"final={kpis['final_pos_err_m']:.3f} m  (shape={kpis['final_shape_err_m']:.3f} m)"
            )
        print(
            f"  Safety Separation : min={kpis['min_inter_agent_dist_m']:.3f} m  |  "
            f"final_mean={kpis['final_mean_dist_m']:.3f} m  |  "
            f"collision_steps={kpis['collision_steps']}"
        )
        if not meta["force_topic_active"]:
            print(_color(
                "  [Note] No /agent_*/control_force messages received (legacy agent node?); F_T logged as 0.",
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
            self._publish_states(np.zeros(self.num_agents), np.zeros(self.num_agents))
            elapsed = time.monotonic() - self._start_wall_time
            if np.all(self.cmd_received) or elapsed >= self.startup_wait_s:
                self._sim_started = True
                self.get_logger().info(
                    f"[Lab 3 Sim] Starting clock (heard cmd_vel from "
                    f"{int(np.sum(self.cmd_received))}/{self.num_agents} agents in {elapsed:.2f}s)."
                )
            return

        # 2. Active simulation stepping (logs t = 0 .. (time_steps-1)*dt)
        if self.current_step < self.time_steps:
            t_now = float(self.current_step) * self.dt
            v = self.latest_commands[:, 0]
            theta = self.sim.states[:, 2]
            vx = v * np.sin(theta)
            vy = v * np.cos(theta)

            # Compute Lecture 4 collective metrics for current timestep
            forces_xy = self.latest_forces[:, :2]
            metrics = CoordinationAlgorithm.compute_swarm_metrics(
                positions=self.sim.states[:, :2],
                headings=theta,
                forces=forces_xy,
                target_positions=self.target_positions,
                adjacency_matrix=self.active_adj,
            )

            # Record full snapshot for offline replay, plots & sensitivity studies
            self.sim.state_history.append(self.sim.states.copy())
            self.full_state_history.append(np.column_stack((self.sim.states[:, :2], vx, vy)))
            self.collector.record_step(
                t_sec=t_now,
                states_3dof=self.sim.states,
                commands_vw=self.latest_commands,
                forces_xyz=self.latest_forces,
                vx=vx,
                vy=vy,
                metrics=metrics,
            )

            # Optional live 2-panel dashboard update (throttled by viz_stride)
            if self.vis.enable_live and (
                self.current_step % self.viz_stride == 0
                or self.current_step == self.time_steps - 1
            ):
                perr_arg = self.collector.pos_err_list if self.target_positions is not None else None
                self.vis.update_lab3_animation_step(
                    t_hist=self.collector.t_list,
                    state_history=self.collector.state_3dof_list,
                    alignment_hist=self.collector.alignment_list,
                    cohesiveness_hist=self.collector.cohesiveness_list,
                    force_hist=self.collector.total_force_list,
                    pos_err_hist=perr_arg,
                    status_text="RUNNING",
                )

            # Advance 3-DoF unicycle kinematics & keep agents safely inside arena bounds
            self.sim.update_states_3dof(self.latest_commands, self.dt)
            self.sim.states[:, 0] = np.clip(self.sim.states[:, 0], 0.2, self.env.env_size_x - 0.2)
            self.sim.states[:, 1] = np.clip(self.sim.states[:, 1], 0.2, self.env.env_size_y - 0.2)

            # Publish updated states for the next control cycle
            v_next = self.latest_commands[:, 0]
            th_next = self.sim.states[:, 2]
            self._publish_states(v_next * np.sin(th_next), v_next * np.cos(th_next))

            self.current_step += 1

        # 3. Clean completion: save archive, export 2x3 figure, and exit for launch auto-shutdown
        elif self.current_step >= self.time_steps:
            self.get_logger().info("Simulation complete. Saving archive and exporting Lab 3 report...")
            self.finalize_and_save(stop_reason="completed")
            raise SystemExit


# Backward-compatible alias if external scripts import FormSimNode
FormSimNode = Lab3SimNode


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Lab3SimNode()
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
