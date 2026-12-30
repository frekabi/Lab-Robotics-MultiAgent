#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               agent_node_lab4.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/agent_node_lab4.py
Description:        ROS 2 Agent Node for Lab 4: Swarm Aggregation & Obstacle
                    Avoidance (COMP4241, Durham University).

                    Extends the coursework `agent_aggr_node.py` with:
                      1. Auto-discovery of `<swarm_ws>/sim_lab4_params.yml`
                         (with seamless fallback to legacy `sim_aggr_params.yml`).
                      2. Unified student workbench (`get_lab4_student_settings()`)
                         supporting all three Lab 4 & Coursework algorithms:
                           - 'potential_field'  : Coursework Task 2 (Continuous
                             Artificial Potential Field + Khatib obstacle/wall
                             avoidance; exposes local minima traps).
                           - 'beeclust_density' : Coursework Task 3 (Reactive
                             4-state BEECLUST FSM with density-dependent wait
                             tau = base_stop_time + density * density_multiplier).
                           - 'beeclust_cue'     : Lecture 7 Cue-Modulated
                             BEECLUST 4-state FSM with Hill waiting-time law
                             tau(I) = tau_max * I^n / (I^n + K^n) over the
                             bimodal Gaussian scalar cue field.
                      3. ROS 2 Minimal-Sensing Architecture Check (`subscribe_mode`):
                           - 'all'          : Subscribes to all N `/agent_j/state`
                             topics (global coordinates; required for APF).
                           - 'local_sensor' : Kilobot-style minimal wiring for
                             BEECLUST — subscribes ONLY to `/agent_<i>/state`,
                             `/agent_<i>/local_cue`, and `/agent_<i>/local_peers`
                             (compare `ros2 node info /agent_0` in Terminal 2!).
                      4. Rich ROS 2 topics for Terminal 2 practice & telemetry:
                           Publications:
                             - /agent_<i>/cmd_vel             (geometry_msgs/Twist)
                             - /agent_<i>/absolute_coordinate (geometry_msgs/Point)
                             - /agent_<i>/fsm_state           (std_msgs/Int32)
                               [0=MOVE_FORWARD, 1=AVOID_WALL, 2=WAIT, 3=TURN_RANDOM]
                             - /agent_<i>/wait_timer          (std_msgs/Float32)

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

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, Twist
from std_msgs.msg import Float32, Int32

try:
    from .coordination_lib import CoordinationAlgorithm
except ImportError:
    from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm


# Integer FSM state codes shared with sim_node_lab4.py and visualizer.py
FSM_MOVE_FORWARD = 0
FSM_AVOID_WALL   = 1
FSM_WAIT         = 2
FSM_TURN_RANDOM  = 3

_FSM_NAMES = {
    FSM_MOVE_FORWARD: "MOVE_FORWARD",
    FSM_AVOID_WALL:   "AVOID_WALL",
    FSM_WAIT:         "WAIT",
    FSM_TURN_RANDOM:  "TURN_RANDOM",
}


def _resolve_config_file(raw_path: str) -> str:
    """
    Resolve YAML config path from explicit argument, cwd, or `<swarm_ws>/`.
    Supports `sim_lab4_params.yml` (default) and legacy `sim_aggr_params.yml`.
    """
    raw = str(raw_path).strip()
    if raw and os.path.isfile(raw):
        return os.path.abspath(raw)

    candidates = [raw] if raw else []
    for default_name in ("sim_lab4_params.yml", "sim_aggr_params.yml"):
        if default_name not in candidates:
            candidates.append(default_name)

    search_roots = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    for root in search_roots:
        for folder in (root, *root.parents[:6]):
            for name in candidates:
                cand = folder / name
                if cand.is_file():
                    return str(cand)

    raise FileNotFoundError(
        f"Cannot find Lab 4 config '{raw or 'sim_lab4_params.yml'}'. "
        "Run `python3 src/swarm_ros_bridge/sim_lab4_init.py` from `/workspace/swarm_ws` first."
    )


def _evaluate_cue_point(pos: np.ndarray, cue_cfg: Dict[str, Any]) -> float:
    """Evaluate Lecture 7 bimodal Gaussian scalar cue intensity I(p) in [0, 1]."""
    if not cue_cfg or not cue_cfg.get("enabled", False):
        return 0.0
    g = cue_cfg["global_peak"]
    l = cue_cfg["local_peak"]
    cg = np.asarray(g["center"], dtype=float)
    cl = np.asarray(l["center"], dtype=float)
    p = np.asarray(pos, dtype=float)
    dg2 = float(np.sum((p - cg) ** 2))
    dl2 = float(np.sum((p - cl) ** 2))
    val = (
        float(g["intensity"]) * math.exp(-dg2 / (2.0 * float(g["sigma"]) ** 2))
        + float(l["intensity"]) * math.exp(-dl2 / (2.0 * float(l["sigma"]) ** 2))
    )
    return float(max(0.0, min(1.0, val)))


def _hill_wait_time(intensity: float, tau_max: float, k_half: float, hill_n: float) -> float:
    """Lecture 7 BEECLUST Hill waiting-time law: tau(I) = tau_max * I^n / (I^n + K^n)."""
    val = max(0.0, float(intensity))
    if val <= 0.0:
        return 0.0
    num = val ** float(hill_n)
    den = num + (float(k_half) ** float(hill_n))
    return float(tau_max) * (num / den) if den > 1e-12 else 0.0


def _segment_repulsion(pos: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray,
                       k_rep: float, safe_margin: float) -> np.ndarray:
    """Khatib repulsive vector away from a finite internal wall segment AB."""
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    t = float(np.clip(np.dot(pos - seg_a, ab) / max(denom, 1e-9), 0.0, 1.0))
    closest = seg_a + t * ab
    diff = pos - closest
    dist = float(np.linalg.norm(diff))
    if 1e-6 < dist < safe_margin:
        d_c = max(0.05, dist)
        mag = k_rep * ((1.0 / d_c) - (1.0 / safe_margin)) * (1.0 / (d_c ** 2))
        return (diff / dist) * mag
    return np.zeros(2, dtype=float)


def _wall_segments(env_size: float, wall_type: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return internal wall line segments matching `sim_lab4_init.py` geometry."""
    if wall_type == "vertical":
        return [
            (np.array([env_size * 0.5, 0.0]), np.array([env_size * 0.5, env_size * 0.5]))
        ]
    if wall_type == "s_curve":
        return [
            (np.array([env_size * 0.4, 0.0]),            np.array([env_size * 0.4, env_size * 0.4])),
            (np.array([env_size * 0.4, env_size * 0.4]), np.array([env_size * 0.6, env_size * 0.4])),
            (np.array([env_size * 0.6, env_size * 0.6]), np.array([env_size * 0.6, env_size])),
            (np.array([env_size * 0.4, env_size * 0.6]), np.array([env_size * 0.6, env_size * 0.6])),
        ]
    return []


def _nearest_boundary_normal(
    pos: np.ndarray,
    env_size: float,
    wall_type: str,
    has_obstacle: bool,
    obs_pos: np.ndarray,
    obs_radius: float,
    margin: float = 0.65,
) -> Optional[np.ndarray]:
    """
    Detect proximity to outer arena walls, internal walls, or geometric obstacle
    for the reactive BEECLUST `AVOID_WALL` state. Returns unit outward normal or None.
    """
    x, y = float(pos[0]), float(pos[1])
    normals: List[np.ndarray] = []

    if x < margin:
        normals.append(np.array([1.0, 0.0]))
    if x > env_size - margin:
        normals.append(np.array([-1.0, 0.0]))
    if y < margin:
        normals.append(np.array([0.0, 1.0]))
    if y > env_size - margin:
        normals.append(np.array([0.0, -1.0]))

    wall_half_w = 0.015 * env_size * (1.5 if wall_type == "s_curve" else 1.0)
    for seg_a, seg_b in _wall_segments(env_size, wall_type):
        ab = seg_b - seg_a
        t = float(np.clip(np.dot(pos - seg_a, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
        closest = seg_a + t * ab
        diff = pos - closest
        dist = float(np.linalg.norm(diff))
        if dist < wall_half_w + margin:
            normals.append(diff / max(dist, 1e-6))

    if has_obstacle and obs_radius > 0.0:
        diff = pos - obs_pos
        dist = float(np.linalg.norm(diff))
        if dist < obs_radius + margin:
            normals.append(diff / max(dist, 1e-6))

    if not normals:
        return None
    n_vec = np.sum(normals, axis=0)
    norm_n = float(np.linalg.norm(n_vec))
    return (n_vec / norm_n) if norm_n > 1e-6 else np.array([1.0, 0.0])


def get_lab4_student_settings() -> Dict[str, Any]:
    """
    ===========================================================================
    STUDENT WORKBENCH — LAB 4 & AGGREGATION COURSEWORK CONFIGURATION
    ===========================================================================
    Because `swarm_ros_bridge` is built with `--symlink-install`, edits made
    inside this function take effect on the next `ros2 launch` without needing
    to rebuild. CLI launch arguments (e.g., `algorithm_mode:=beeclust_cue` or
    `gains_json:='{"tau_max": 40.0}'`) override these defaults for sweep runs.
    ===========================================================================
    """
    settings: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK A (Algorithm & ROS 2 Sensing Architecture Selection)
    # -------------------------------------------------------------------------
    # 1. Choose active aggregation algorithm:
    #      'auto'             -> picks 'potential_field' for obstacle_aggregation,
    #                            or 'beeclust_cue' for cue_aggregation.
    #      'potential_field'  -> Coursework Task 2: Continuous APF + Obstacle Avoidance
    #      'beeclust_density' -> Coursework Task 3: Density-Based BEECLUST FSM
    #      'beeclust_cue'     -> Lecture 7: Cue-Modulated BEECLUST (Hill law tau(I))
    settings["algorithm_mode"] = "auto"

    # 2. ROS 2 Architecture Check (run `ros2 node info /agent_0` in Terminal 2):
    #      'all'          -> Subscribes to ALL N `/agent_j/state` topics
    #                        (global coordinates; required by APF).
    #      'local_sensor' -> Kilobot-style minimal wiring (Lecture 7): subscribes
    #                        ONLY to own `/agent_i/state`, `/agent_i/local_cue`,
    #                        and `/agent_i/local_peers` (zero peer coordinates!).
    #    Note: APF automatically uses 'all' since it needs relative peer vectors.
    settings["subscribe_mode"] = "all"

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK B (Coursework Task 2: Artificial Potential Fields)
    # Tune these gains when running `algorithm_mode == 'potential_field'`:
    #   - k_att        : inter-agent attraction gain (pulls swarm together)
    #   - k_rep        : inter-agent repulsion gain (prevents overlap)
    #   - rep_dist     : distance threshold switching attraction -> repulsion (m)
    #   - k_obs        : Khatib obstacle repulsion gain
    #   - obs_margin   : obstacle repulsive influence margin (m)
    #   - k_wall       : boundary & internal wall repulsion gain
    #   - wall_margin  : wall repulsive influence margin (m)
    # -------------------------------------------------------------------------
    settings["potential_field"] = {
        "k_att":       0.15,   # Sweep idea: try 0.05, 0.15, 0.30, 0.60
        "k_rep":       1.50,   # Inter-agent collision avoidance
        "rep_dist":    1.50,   # Equilibrium peer spacing threshold (m)
        "k_obs":       2.00,   # Obstacle repulsion gain
        "obs_margin":  1.50,   # Obstacle influence margin (m)
        "k_wall":      8.00,   # Wall repulsion gain (handles vertical & s_curve)
        "wall_margin": 1.80,   # Wall influence margin (m)
    }

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK C (Coursework Task 3: Density-Based BEECLUST FSM)
    # Tune these parameters when running `algorithm_mode == 'beeclust_density'`:
    #   - stop_threshold     : IR peer detection radius triggering WAIT (m)
    #   - base_stop_time     : minimum wait time on 1-peer collision (s)
    #   - density_multiplier : extra wait time added per local peer (s)
    #   - t_clear            : clearance cooldown after TURN_RANDOM (s)
    # -------------------------------------------------------------------------
    settings["beeclust_density"] = {
        "stop_threshold":     1.60,   # Peer detection radius (m)
        "base_stop_time":     0.40,   # Short pair pause so small pairs dissolve
        "density_multiplier": 3.00,   # Stronger hold in larger clusters
        "t_clear":            1.20,   # Clearance cooldown before re-arming IR (s)
    }

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK D (Lecture 7: Cue-Modulated BEECLUST — Hill Law)
    # Tune these parameters when running `algorithm_mode == 'beeclust_cue'`:
    #   tau(I) = tau_max * I^n / (I^n + K^n)
    #   - tau_max        : maximum waiting duration at I -> infinity (s)
    #                      Lecture 7 sweep: try 5.0, 15.0, 40.0, 120.0
    #   - K              : half-saturation cue threshold (tau(K) = tau_max / 2)
    #   - n              : Hill contrast exponent (1=linear, 2=quad, 3=sharp)
    #   - stop_threshold : IR peer detection radius (m)
    #   - t_clear        : clearance cooldown after TURN_RANDOM (s)
    # -------------------------------------------------------------------------
    settings["beeclust_cue"] = {
        "tau_max":        40.0,   # Lecture 7 baseline optimum (s)
        "K":              0.60,   # Half-saturation threshold
        "n":              3.0,    # Contrast sharpness (1, 2, or 3)
        "stop_threshold": 1.50,   # Peer contact radius (m)
        "t_clear":        1.20,   # Clearance cooldown (s)
    }

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK E (Agent Mobility & Boundary Clearance Limits)
    # -------------------------------------------------------------------------
    settings["kinematics"] = {
        "max_speed":     2.00,   # Speed cap for APF (m/s, matches coursework)
        "cruise_speed":  2.00,   # Forward exploration speed for BEECLUST (m/s)
        "avoid_margin":  0.65,   # Wall/obstacle trigger distance for AVOID_WALL (m)
    }

    return settings


class Lab4AgentNode(Node):
    """
    ROS 2 Agent Node for Lab 4 Swarm Aggregation & Obstacle Avoidance.
    Supports Artificial Potential Fields (APF), Density-Based BEECLUST, and
    Lecture 7 Cue-Modulated BEECLUST with 4-state reactive FSM telemetry.
    """

    def __init__(self) -> None:
        super().__init__("lab4_agent_controller")

        # Declare ROS 2 parameters (empty string inherits student workbench!)
        self.declare_parameter("agent_id", 0)
        self.declare_parameter("config_file", "")
        self.declare_parameter("algorithm_mode", "")
        self.declare_parameter("subscribe_mode", "")   # '' | 'all' | 'local_sensor'
        self.declare_parameter("gains_json", "")
        self.declare_parameter("dt", 0.1)
        self.declare_parameter("seed", -1)

        self.agent_id = int(self.get_parameter("agent_id").value)
        self.dt = max(0.02, float(self.get_parameter("dt").value))

        cfg_arg = str(self.get_parameter("config_file").value).strip()
        self.config_file = _resolve_config_file(cfg_arg)
        with open(self.config_file, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

        arena = config["arena_params"]
        self.scenario_type = str(config.get("scenario_type", "obstacle_aggregation"))
        self.num_agents = int(arena["num_agents"])
        self.env_size = float(arena["env_size_x"])
        self.has_obstacle = int(arena.get("num_obstacles", 0)) > 0 and float(arena.get("obstacle_radius", 0.0)) > 0.0
        self.obs_pos = np.asarray(arena.get("obstacle_pos", [self.env_size / 2.0, self.env_size / 2.0]), dtype=float)
        self.obs_radius = float(arena.get("obstacle_radius", 0.0))
        self.obs_shape = str(arena.get("obstacle_shape", "none"))
        self.wall_type = str(arena.get("wall_type", "none"))
        self.cue_cfg = dict(config.get("cue_field", {"enabled": False}))

        meta = config.get("lab4_metadata", {})
        cfg_seed = int(meta.get("seed", 42))
        param_seed = int(self.get_parameter("seed").value)
        base_seed = param_seed if param_seed >= 0 else cfg_seed
        # Distinct deterministic RNG stream per agent for reproducible BEECLUST turns
        self.rng = np.random.default_rng(base_seed * 1009 + self.agent_id * 37 + 17)

        # Resolve initial heading from YAML (or deterministic RNG fallback)
        raw_headings = config.get("initial_conditions", {}).get("headings", [])
        if len(raw_headings) == self.num_agents:
            self.heading = float(raw_headings[self.agent_id])
        else:
            self.heading = float(self.rng.uniform(0.0, 2.0 * math.pi))

        # Merge student workbench defaults with CLI / launch overrides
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
            self.get_logger().warning(f"Unknown algorithm_mode='{raw_algo}'; falling back to auto.")
            self.algorithm_mode = "beeclust_cue" if self.scenario_type == "cue_aggregation" else "potential_field"

        raw_sub = (
            str(self.get_parameter("subscribe_mode").value).strip().lower()
            or str(student["subscribe_mode"]).strip().lower()
        )
        if raw_sub not in ("all", "local_sensor"):
            raw_sub = "all"
        if self.algorithm_mode == "potential_field" and raw_sub == "local_sensor":
            if self.agent_id == 0:
                self.get_logger().warning(
                    "APF requires neighbour coordinates; automatically using subscribe_mode='all'."
                )
            raw_sub = "all"
        self.subscribe_mode = raw_sub

        # Copy gain dicts and apply optional JSON overrides
        self.apf_params = dict(student["potential_field"])
        self.bc_density_params = dict(student["beeclust_density"])
        self.bc_cue_params = dict(student["beeclust_cue"])
        self.kin_params = dict(student["kinematics"])

        gains_raw = str(self.get_parameter("gains_json").value).strip()
        if gains_raw:
            try:
                overrides = json.loads(gains_raw)
            except json.JSONDecodeError as exc:
                self.get_logger().error(f"Invalid gains_json='{gains_raw}': {exc}")
                raise
            for key, val in overrides.items():
                matched = False
                for grp in (self.apf_params, self.bc_density_params, self.bc_cue_params, self.kin_params):
                    if key in grp:
                        grp[key] = float(val)
                        matched = True
                if not matched and self.agent_id == 0:
                    self.get_logger().warning(f"Ignoring unknown Lab 4 gain override '{key}'.")

        # Initialize coordination library and agent state buffers
        self.controller = CoordinationAlgorithm(dt=self.dt)
        self.positions = np.zeros((self.num_agents, 2), dtype=float)
        self.pos_received = np.zeros(self.num_agents, dtype=bool)
        self.local_cue_val: Optional[float] = None
        self.local_peer_count: Optional[int] = None

        # BEECLUST 4-State FSM variables
        self.fsm_state: int = FSM_MOVE_FORWARD
        self.wait_timer: float = 0.0
        self.clear_cooldown: float = 0.0

        # ---------------------------------------------------------------------
        # ROS 2 SUBSCRIBERS (Practice Task: inspect with `ros2 node info /agent_0`)
        # ---------------------------------------------------------------------
        self.subs = []
        if self.subscribe_mode == "all":
            for i in range(self.num_agents):
                sub = self.create_subscription(
                    Point,
                    f"/agent_{i}/state",
                    lambda msg, aid=i: self.state_callback(msg, aid),
                    10,
                )
                self.subs.append(sub)
        else:
            # Kilobot-style minimal sensing: own state + local scalar cue + IR peer count
            self.subs.append(
                self.create_subscription(
                    Point,
                    f"/agent_{self.agent_id}/state",
                    lambda msg, aid=self.agent_id: self.state_callback(msg, aid),
                    10,
                )
            )
            self.subs.append(
                self.create_subscription(
                    Float32,
                    f"/agent_{self.agent_id}/local_cue",
                    self.local_cue_callback,
                    10,
                )
            )
            self.subs.append(
                self.create_subscription(
                    Int32,
                    f"/agent_{self.agent_id}/local_peers",
                    self.local_peers_callback,
                    10,
                )
            )

        # ---------------------------------------------------------------------
        # ROS 2 PUBLISHERS (Practice Task: inspect with `ros2 topic echo`)
        # ---------------------------------------------------------------------
        self.cmd_pub = self.create_publisher(Twist, f"/agent_{self.agent_id}/cmd_vel", 10)
        self.coord_pub = self.create_publisher(Point, f"/agent_{self.agent_id}/absolute_coordinate", 10)
        self.fsm_pub = self.create_publisher(Int32, f"/agent_{self.agent_id}/fsm_state", 10)
        self.timer_pub = self.create_publisher(Float32, f"/agent_{self.agent_id}/wait_timer", 10)

        self.timer = self.create_timer(self.dt, self.control_loop)

        self.get_logger().info(
            f"Lab 4 Agent {self.agent_id} ready | algo={self.algorithm_mode} | "
            f"subs={len(self.subs)} ({self.subscribe_mode.upper()}) | "
            f"wall={self.wall_type} | obs={self.obs_shape if self.has_obstacle else 'none'} | "
            f"cue={'ON' if self.cue_cfg.get('enabled', False) else 'OFF'}"
        )
        if self.agent_id == 0 and self.algorithm_mode == "beeclust_cue" and not self.cue_cfg.get("enabled", False):
            self.get_logger().warning(
                "algorithm_mode='beeclust_cue' selected, but cue_field is disabled in YAML! "
                "Re-run sim_lab4_init.py with --scenario cue_aggregation or --enable-cue."
            )

    def state_callback(self, msg: Point, agent_id: int) -> None:
        self.positions[agent_id] = [float(msg.x), float(msg.y)]
        self.pos_received[agent_id] = True

    def local_cue_callback(self, msg: Float32) -> None:
        self.local_cue_val = float(msg.data)

    def local_peers_callback(self, msg: Int32) -> None:
        self.local_peer_count = int(msg.data)

    def _compute_apf_velocity(self, my_pos: np.ndarray) -> np.ndarray:
        """Coursework Task 2: Artificial Potential Field + Khatib obstacle/wall avoidance."""
        neighbors = [
            self.positions[i]
            for i in range(self.num_agents)
            if i != self.agent_id and self.pos_received[i]
        ]

        u_agg = self.controller.aggregation_potential_field(
            current_pos=my_pos,
            neighbor_positions=neighbors,
            k_att=float(self.apf_params["k_att"]),
            k_rep=float(self.apf_params["k_rep"]),
            rep_dist=float(self.apf_params["rep_dist"]),
        )

        # Geometric obstacle repulsion
        u_obs = np.zeros(2, dtype=float)
        if self.has_obstacle:
            u_obs += self.controller.obstacle_avoidance(
                current_pos=my_pos,
                obs_pos=self.obs_pos,
                obs_radius=self.obs_radius,
                k_rep=float(self.apf_params["k_obs"]),
                safe_margin=float(self.apf_params["obs_margin"]),
            )

        # Outer arena boundaries + internal walls (supports 'none', 'vertical', AND 's_curve')
        k_wall = float(self.apf_params["k_wall"])
        w_margin = float(self.apf_params["wall_margin"])
        u_wall = np.zeros(2, dtype=float)
        x, y = float(my_pos[0]), float(my_pos[1])
        for dist_val, axis, sign in (
            (x, 0, +1.0),
            (self.env_size - x, 0, -1.0),
            (y, 1, +1.0),
            (self.env_size - y, 1, -1.0),
        ):
            d_c = max(0.05, dist_val)
            if d_c < w_margin:
                u_wall[axis] += sign * k_wall * ((1.0 / d_c) - (1.0 / w_margin)) * (1.0 / (d_c ** 2))

        for seg_a, seg_b in _wall_segments(self.env_size, self.wall_type):
            u_wall += _segment_repulsion(my_pos, seg_a, seg_b, k_wall, w_margin)

        u_total = u_agg + u_obs + u_wall
        max_spd = float(self.kin_params["max_speed"])
        speed = float(np.linalg.norm(u_total))
        if speed > max_spd:
            u_total = (u_total / speed) * max_spd

        if speed > 0.05:
            self.heading = math.atan2(float(u_total[1]), float(u_total[0]))
            self.fsm_state = FSM_MOVE_FORWARD
        else:
            # Near-zero velocity in APF indicates either converged equilibrium or local-minimum trap
            self.fsm_state = FSM_WAIT
        self.wait_timer = 0.0
        return u_total

    def _compute_beeclust_velocity(self, my_pos: np.ndarray) -> np.ndarray:
        """
        Reactive 4-State BEECLUST FSM (Lecture 7 Slide 16 + Coursework Task 3):
          0: MOVE_FORWARD -> ballistic cruise along persistent heading
          1: AVOID_WALL   -> specular reflection + noise off wall/obstacle (no wait!)
          2: WAIT         -> stationary pause for tau (density-based or Hill cue law)
          3: TURN_RANDOM  -> random new heading + clearance cooldown t_clear
        """
        is_cue_mode = (self.algorithm_mode == "beeclust_cue")
        params = self.bc_cue_params if is_cue_mode else self.bc_density_params
        stop_threshold = float(params["stop_threshold"])
        t_clear = float(params["t_clear"])
        cruise_speed = float(self.kin_params["cruise_speed"])
        avoid_margin = float(self.kin_params["avoid_margin"])

        self.clear_cooldown = max(0.0, self.clear_cooldown - self.dt)

        # State 2: WAIT (hold motors stopped until timer expires)
        if self.fsm_state == FSM_WAIT:
            self.wait_timer = max(0.0, self.wait_timer - self.dt)
            if self.wait_timer <= 0.0:
                self.fsm_state = FSM_TURN_RANDOM
                self.heading = float(self.rng.uniform(0.0, 2.0 * math.pi))
                self.clear_cooldown = t_clear
                return cruise_speed * np.array([math.cos(self.heading), math.sin(self.heading)], dtype=float)
            return np.zeros(2, dtype=float)

        # State 1: AVOID_WALL (always check walls & geometric obstacle before peer contact)
        nrm = _nearest_boundary_normal(
            pos=my_pos,
            env_size=self.env_size,
            wall_type=self.wall_type,
            has_obstacle=self.has_obstacle,
            obs_pos=self.obs_pos,
            obs_radius=self.obs_radius,
            margin=avoid_margin,
        )
        if nrm is not None:
            v_dir = np.array([math.cos(self.heading), math.sin(self.heading)], dtype=float)
            dot_vn = float(np.dot(v_dir, nrm))
            if dot_vn < 0.0:
                v_ref = v_dir - 2.0 * dot_vn * nrm
                self.heading = math.atan2(float(v_ref[1]), float(v_ref[0])) + float(self.rng.uniform(-0.35, 0.35))
            else:
                self.heading = math.atan2(float(nrm[1]), float(nrm[0])) + float(self.rng.uniform(-0.45, 0.45))
            self.fsm_state = FSM_AVOID_WALL
            return cruise_speed * np.array([math.cos(self.heading), math.sin(self.heading)], dtype=float)

        # Check IR peer contact once clearance cooldown has elapsed
        if self.clear_cooldown <= 0.0:
            if self.subscribe_mode == "local_sensor" and self.local_peer_count is not None:
                local_density = int(self.local_peer_count)
            else:
                local_density = 0
                for i in range(self.num_agents):
                    if i == self.agent_id or not self.pos_received[i]:
                        continue
                    if float(np.linalg.norm(self.positions[i] - my_pos)) < stop_threshold:
                        local_density += 1

            if local_density > 0:
                if is_cue_mode and self.cue_cfg.get("enabled", False):
                    cue_i = (
                        self.local_cue_val
                        if (self.subscribe_mode == "local_sensor" and self.local_cue_val is not None)
                        else _evaluate_cue_point(my_pos, self.cue_cfg)
                    )
                    w_dur = _hill_wait_time(
                        intensity=cue_i,
                        tau_max=float(self.bc_cue_params["tau_max"]),
                        k_half=float(self.bc_cue_params["K"]),
                        hill_n=float(self.bc_cue_params["n"]),
                    )
                else:
                    w_dur = float(self.bc_density_params["base_stop_time"]) + (
                        local_density * float(self.bc_density_params["density_multiplier"])
                    )

                if w_dur >= self.dt:
                    self.fsm_state = FSM_WAIT
                    self.wait_timer = w_dur
                    return np.zeros(2, dtype=float)
                else:
                    # Open arena (negligible cue): deflect randomly without stopping
                    self.fsm_state = FSM_TURN_RANDOM
                    self.heading = float(self.rng.uniform(0.0, 2.0 * math.pi))
                    self.clear_cooldown = 0.5 * t_clear
                    return cruise_speed * np.array([math.cos(self.heading), math.sin(self.heading)], dtype=float)

        # State 0 / State 3: MOVE_FORWARD (or finishing TURN_RANDOM clearance window)
        self.fsm_state = FSM_TURN_RANDOM if self.clear_cooldown > 0.0 else FSM_MOVE_FORWARD
        return cruise_speed * np.array([math.cos(self.heading), math.sin(self.heading)], dtype=float)

    def control_loop(self) -> None:
        if not self.pos_received[self.agent_id]:
            return

        my_pos = self.positions[self.agent_id]
        if self.algorithm_mode == "potential_field":
            u_total = self._compute_apf_velocity(my_pos)
        else:
            u_total = self._compute_beeclust_velocity(my_pos)

        # Publish velocity command (angular.z carries current heading for visualisation)
        cmd_msg = Twist()
        cmd_msg.linear.x = float(u_total[0])
        cmd_msg.linear.y = float(u_total[1])
        cmd_msg.angular.z = float(self.heading)
        self.cmd_pub.publish(cmd_msg)

        # Publish coordinate (backward compatible with coursework sim_aggr_node)
        coord_msg = Point()
        coord_msg.x = float(my_pos[0])
        coord_msg.y = float(my_pos[1])
        coord_msg.z = float(self.heading)
        self.coord_pub.publish(coord_msg)

        # Publish BEECLUST FSM state & wait timer for Lab 4 telemetry & Terminal 2 ROS practice
        fsm_msg = Int32()
        fsm_msg.data = int(self.fsm_state)
        self.fsm_pub.publish(fsm_msg)

        timer_msg = Float32()
        timer_msg.data = float(self.wait_timer)
        self.timer_pub.publish(timer_msg)


# Backward-compatible class alias
AggrAgentNode = Lab4AgentNode


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Lab4AgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
