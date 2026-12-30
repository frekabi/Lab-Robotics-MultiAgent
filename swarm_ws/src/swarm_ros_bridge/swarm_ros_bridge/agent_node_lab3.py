#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               agent_node_lab3.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/agent_node_lab3.py
Description:        ROS 2 Agent Node for Lab 3: Swarm Flocking & Formation
                    Control (COMP4241, Durham University).

                    Supports 3-DoF nonholonomic unicycle agents
                    (x_dot = v*sin(theta), y_dot = v*cos(theta), theta_dot = w)
                    across all Lab 3 & coursework scenarios:
                      - 'flocking'     : Olfati-Saber leaderless flocking (Task 1)
                      - 'viscoelastic' : Lyapunov-stable viscoelastic formation
                                         control (Task 2, Lecture 4)
                      - 'first_order'  : First-order offset formation baseline
                                         (Lab 3 controller comparison, Lecture 4)
                      - 'undamped'     : Second-order formation with c = 0
                                         (Lab 3 damping study, Lecture 4)

                    ROS 2 Topic Interface (per agent i):
                      Subscriptions:
                        - /agent_<j>/pose          (geometry_msgs/msg/Pose)
                        - /agent_<j>/vel           (geometry_msgs/msg/Twist)
                        (All agents when subscribe_all_agents=True, or strictly
                         connected graph neighbors when False — Student ROS Task!)
                      Publications:
                        - /agent_<i>/cmd_vel       (geometry_msgs/msg/Twist)
                        - /agent_<i>/control_force (geometry_msgs/msg/Vector3)
                          [x = F_x, y = F_y, z = ||F_i|| for Lecture 4 F_T metric]

                    NOTE: Compatible with `sim_lab3_params.yml` (from
                    `sim_lab3_init.py`) and legacy `sim_form_params.yml`.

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

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist, Vector3

try:
    from .coordination_lib import CoordinationAlgorithm
except ImportError:
    from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm


def _resolve_config_file(raw_path: str) -> str:
    """
    Resolve YAML config path from explicit argument, cwd, or `<swarm_ws>/`.
    Supports `sim_lab3_params.yml` (default) and legacy `sim_form_params.yml`.
    """
    raw = str(raw_path).strip()
    if raw and os.path.isfile(raw):
        return os.path.abspath(raw)

    candidates = [raw] if raw else []
    for default_name in ("sim_lab3_params.yml", "sim_form_params.yml"):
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
        f"Cannot find Lab 3 config '{raw or 'sim_lab3_params.yml'}'. "
        "Run `python3 src/swarm_ros_bridge/sim_lab3_init.py` from `/workspace/swarm_ws` first."
    )


def get_lab3_student_settings() -> Dict[str, Any]:
    """
    ===========================================================================
    STUDENT WORKBENCH — LAB 3 & FORMATION COURSEWORK CONFIGURATION
    ===========================================================================
    Because `swarm_ros_bridge` is built with `--symlink-install`, edits made
    inside this function take effect on the next `ros2 launch` without needing
    to rebuild. CLI launch arguments (e.g. `network_type:=proximity_conditioned`
    or `controller_mode:=undamped`) override these defaults for sweep runs.
    ===========================================================================
    """
    settings: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK A (Network Topology & ROS 2 Pub/Sub Architecture)
    # -------------------------------------------------------------------------
    # 1. Choose active communication graph:
    #      'proximity_conditioned'  (local sensing/comms, A_prox)
    #      'fully_connected'        (all-to-all global comms, A_full)
    settings["network_type"] = "proximity_conditioned"

    # 2. ROS 2 Architecture Check (run `ros2 node info /agent_0` in Terminal 2):
    #      True  -> subscribes to ALL 2*N agent pose/vel topics, then filters
    #               in software using `active_adj` (coursework default).
    #      False -> truly decentralized DDS wiring: subscribes ONLY to its own
    #               pose/vel plus connected neighbors in `active_adj`!
    #    Compare subscription counts in `ros2 node info /agent_0`!
    settings["subscribe_all_agents"] = True

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK B (Controller Mode Selection)
    # -------------------------------------------------------------------------
    # Options:
    #   'auto'         -> picks 'flocking' if YAML scenario is 'flocking',
    #                     else 'viscoelastic' if YAML is 'leader_follower'.
    #   'flocking'     -> Coursework Task 1: Olfati-Saber leaderless flocking
    #   'viscoelastic' -> Coursework Task 2: Lyapunov viscoelastic (c > 0)
    #   'first_order'  -> Lab 3 Lecture 4 comparison: 1st-order offset rule
    #   'undamped'     -> Lab 3 Lecture 4 comparison: 2nd-order undamped (c = 0)
    settings["controller_mode"] = "auto"

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK C (Task 1: Olfati-Saber Leaderless Flocking Gains)
    # Tune these when `scenario_type == 'flocking'` in `sim_lab3_params.yml`:
    #   - target_heading_deg : global navigation bearing (0 deg = North/+y,
    #                          90 deg = East/+x, matching x_dot = v*sin(theta))
    #   - k_cohesion         : alpha-lattice attraction/repulsion gain
    #   - k_alignment        : velocity consensus gain (drives psi -> 1)
    #   - k_nav              : weak pull toward global target_heading
    # -------------------------------------------------------------------------
    settings["flocking"] = {
        "target_heading_deg": 45.0,
        "k_cohesion":         0.35,
        "k_alignment":        0.60,
        "k_nav":              0.15,
    }

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK D (Task 2: Formation Control Gains — Lecture 4)
    # Tune these when `scenario_type == 'leader_follower'`:
    #   - k       : virtual spring stiffness (Lecture 4 stability bound:
    #               k < k_max = (1 - gamma) / (2 * d_max))
    #   - c       : virtual damper coefficient (dissipates velocity errors;
    #               ignored and forced to 0.0 when controller_mode=='undamped')
    #   - gamma   : leader global target attraction gain (0 for followers)
    #   - gamma_c : optional leader velocity damping (e.g. 0.0 matches original
    #               coursework; 0.08 enables full Lecture 4 leader damping)
    #   - epsilon : gain used when controller_mode == 'first_order'
    # -------------------------------------------------------------------------
    settings["formation"] = {
        "k":       0.08,   # Try 0.03 (below k_max), 0.08, 0.20, 0.50 (sensitivity!)
        "c":       0.80,   # Try 0.0 (undamped), 0.25, 0.80, 1.90
        "gamma":   0.16,   # Leader target attraction
        "gamma_c": 0.08,   # Leader velocity damping (set 0.0 for coursework baseline)
        "epsilon": 0.20,   # First-order formation coupling gain
    }

    # -------------------------------------------------------------------------
    # TODO — STUDENT TASK E (3-DoF Unicycle Kinematic Limits)
    # Note: Coursework `unicycle_mapping()` defaults to max_speed=0.1 m/s.
    # Lab 3 increases this to 0.40 m/s so formations settle clearly inside 40 s.
    # -------------------------------------------------------------------------
    settings["kinematics"] = {
        "k_omega":   2.5,   # Heading proportional gain
        "max_vel":   0.50,  # Cartesian control vector saturation (m/s or force)
        "max_speed": 0.40,  # Unicycle forward speed cap (m/s)
        "max_omega": 2.5,   # Unicycle turn-rate cap (rad/s)
    }

    return settings


class Lab3AgentNode(Node):
    """
    ROS 2 Agent Node controlling a single 3-DoF unicycle robot in Lab 3.
    Subscribes to peer poses/velocities and publishes `/agent_<i>/cmd_vel`
    (Twist) and `/agent_<i>/control_force` (Vector3: Fx, Fy, ||F||).
    """

    def __init__(self) -> None:
        super().__init__("lab3_agent_controller")

        # Declare ROS 2 parameters (empty string defaults inherit student workbench!)
        self.declare_parameter("agent_id", 0)
        self.declare_parameter("config_file", "")
        self.declare_parameter("network_type", "")
        self.declare_parameter("controller_mode", "")
        self.declare_parameter("subscribe_mode", "")   # '' | 'all' | 'neighbors_only'
        self.declare_parameter("gains_json", "")       # Optional JSON override dict
        self.declare_parameter("dt", 0.1)

        self.agent_id = int(self.get_parameter("agent_id").value)
        self.dt = max(0.02, float(self.get_parameter("dt").value))

        cfg_arg = str(self.get_parameter("config_file").value).strip()
        yaml_file = _resolve_config_file(cfg_arg)
        self.config_file = yaml_file

        with open(yaml_file, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.scenario_type = str(config.get("scenario_type", "flocking"))
        self.num_agents = int(config["arena_params"]["num_agents"])
        self.leader_ids = [int(x) for x in config["agents"].get("leader_ids", [])]
        self.is_leader = self.agent_id in self.leader_ids

        # Load formation target positions & communication adjacency matrices
        targets = config["initial_conditions"].get("target_positions", [])
        self.all_targets: Optional[np.ndarray] = (
            np.asarray(targets, dtype=float) if len(targets) > 0 else None
        )
        self.target_pos: Optional[np.ndarray] = (
            self.all_targets[self.agent_id] if self.all_targets is not None else None
        )

        self.adj_full = np.asarray(config["initial_conditions"]["adjacency_matrix_full"], dtype=int)
        self.adj_prox = np.asarray(config["initial_conditions"]["adjacency_matrix_prox"], dtype=int)
        meta = config.get("lab3_metadata", {})
        self.desired_spacing = float(meta.get("safe_dist", 2.0))

        # Merge student workbench defaults with any CLI / launch overrides
        student = get_lab3_student_settings()
        self.network_type = (
            str(self.get_parameter("network_type").value).strip()
            or student["network_type"]
        )
        if self.network_type not in ("fully_connected", "proximity_conditioned"):
            self.get_logger().warning(
                f"Unknown network_type='{self.network_type}'; falling back to 'proximity_conditioned'."
            )
            self.network_type = "proximity_conditioned"

        raw_mode = (
            str(self.get_parameter("controller_mode").value).strip()
            or student["controller_mode"]
        )
        if raw_mode == "auto":
            self.controller_mode = "flocking" if self.scenario_type == "flocking" else "viscoelastic"
        elif raw_mode in ("flocking", "first_order", "undamped", "viscoelastic"):
            self.controller_mode = raw_mode
        else:
            self.get_logger().warning(
                f"Unknown controller_mode='{raw_mode}'; falling back to auto."
            )
            self.controller_mode = "flocking" if self.scenario_type == "flocking" else "viscoelastic"

        sub_mode_arg = str(self.get_parameter("subscribe_mode").value).strip().lower()
        if sub_mode_arg == "neighbors_only":
            self.subscribe_all_agents = False
        elif sub_mode_arg == "all":
            self.subscribe_all_agents = True
        else:
            self.subscribe_all_agents = bool(student["subscribe_all_agents"])

        # Copy gain dicts and apply any optional JSON overrides (for sensitivity sweeps)
        self.flock_params = dict(student["flocking"])
        self.form_params = dict(student["formation"])
        self.kin_params = dict(student["kinematics"])

        gains_raw = str(self.get_parameter("gains_json").value).strip()
        if gains_raw:
            overrides = json.loads(gains_raw)
            for key, val in overrides.items():
                if key in self.flock_params:
                    self.flock_params[key] = float(val)
                elif key in self.form_params:
                    self.form_params[key] = float(val)
                elif key in self.kin_params:
                    self.kin_params[key] = float(val)
                else:
                    self.get_logger().warning(f"Ignoring unknown override gain '{key}'.")

        # Select active communication graph & neighbor list
        self.active_adj = self.adj_full if self.network_type == "fully_connected" else self.adj_prox
        self.my_neighbors: List[int] = [
            i for i, connected in enumerate(self.active_adj[self.agent_id])
            if connected > 0 and i != self.agent_id
        ]

        # Initialize coordination library & state buffers
        self.controller = CoordinationAlgorithm(dt=self.dt)
        self.poses = np.zeros((self.num_agents, 3), dtype=float)  # [x, y, theta]
        self.vels = np.zeros((self.num_agents, 2), dtype=float)   # [vx, vy]
        self.data_received = np.zeros(self.num_agents, dtype=bool)

        # ---------------------------------------------------------------------
        # ROS 2 SUBSCRIBERS (Practice Task: inspect with `ros2 node info /agent_0`)
        # ---------------------------------------------------------------------
        if self.subscribe_all_agents:
            sub_ids = list(range(self.num_agents))
        else:
            # Truly decentralized DDS subscriptions: self + active graph neighbors
            sub_ids = sorted(set(self.my_neighbors) | {self.agent_id})
        self.subscribed_ids = sub_ids

        self.subs = []
        self.subs_v = []
        for i in sub_ids:
            sub_p = self.create_subscription(
                Pose,
                f"/agent_{i}/pose",
                lambda msg, aid=i: self.pose_callback(msg, aid),
                10,
            )
            sub_v = self.create_subscription(
                Twist,
                f"/agent_{i}/vel",
                lambda msg, aid=i: self.vel_callback(msg, aid),
                10,
            )
            self.subs.append(sub_p)
            self.subs_v.append(sub_v)

        # ---------------------------------------------------------------------
        # ROS 2 PUBLISHERS (Practice Task: inspect with `ros2 topic echo`)
        # ---------------------------------------------------------------------
        self.cmd_pub = self.create_publisher(Twist, f"/agent_{self.agent_id}/cmd_vel", 10)
        self.force_pub = self.create_publisher(Vector3, f"/agent_{self.agent_id}/control_force", 10)

        self.timer = self.create_timer(self.dt, self.control_loop)

        # Log concise startup summary (extra Lecture 4 stability check on agent 0)
        self.get_logger().info(
            f"Lab 3 Agent {self.agent_id} ready | role={'LEADER' if self.is_leader else 'FOLLOWER'} | "
            f"mode={self.controller_mode} | net={self.network_type} | "
            f"deg={len(self.my_neighbors)} | subs={len(self.subs) + len(self.subs_v)} "
            f"({'ALL' if self.subscribe_all_agents else 'NEIGHBORS_ONLY'})"
        )
        if self.agent_id == 0:
            sb = self.controller.compute_viscoelastic_stability_bound(
                self.active_adj,
                gamma_max=float(self.form_params["gamma"]),
            )
            self.get_logger().info(
                f"[Graph Check] net={self.network_type} | d_max={sb['d_max']} | "
                f"lambda_2={sb['fiedler_lambda2']:.3f} | connected={sb['is_connected']} | "
                f"k_max={sb['k_max']}"
            )
            if (
                self.controller_mode in ("viscoelastic", "undamped")
                and sb["k_max"] is not None
                and float(self.form_params["k"]) >= sb["k_max"]
            ):
                self.get_logger().warning(
                    f"[Lecture 4 Stability Warning] Configured k={self.form_params['k']:.3f} >= "
                    f"theoretical cap k_max={sb['k_max']:.4f} (may oscillate or overshoot)."
                )

    def pose_callback(self, msg: Pose, agent_id: int) -> None:
        """Store incoming 3-DoF agent pose [x, y, theta] from simulator."""
        self.poses[agent_id] = [msg.position.x, msg.position.y, msg.orientation.z]
        self.data_received[agent_id] = True

    def vel_callback(self, msg: Twist, agent_id: int) -> None:
        """Store incoming 2-D Cartesian agent velocity [vx, vy]."""
        self.vels[agent_id] = [msg.linear.x, msg.linear.y]

    def _gather_neighbor_states(self) -> List[Dict[str, Any]]:
        """Collect pose, velocity, and desired relative offset l_ij for active neighbors."""
        neighbors: List[Dict[str, Any]] = []
        for neighbor_idx in self.my_neighbors:
            if not self.data_received[neighbor_idx]:
                continue
            if self.all_targets is not None and self.target_pos is not None:
                l_ij = self.all_targets[neighbor_idx] - self.target_pos
            else:
                l_ij = np.zeros(2, dtype=float)
            neighbors.append({
                "pos":  self.poses[neighbor_idx][:2],
                "vel":  self.vels[neighbor_idx],
                "l_ij": l_ij,
            })
        return neighbors

    def _compute_control_vector(
        self,
        my_pos: np.ndarray,
        my_vel: np.ndarray,
        neighbors: List[Dict[str, Any]],
    ):
        """Dispatch to the selected Lab 3 / coursework coordination controller."""
        max_vel = float(self.kin_params["max_vel"])

        if self.controller_mode == "flocking":
            target_heading = math.radians(float(self.flock_params["target_heading_deg"]))
            return self.controller.flocking_olfati_saber(
                current_pos=my_pos,
                current_vel=my_vel,
                neighbor_states=neighbors,
                target_heading=target_heading,
                k_cohesion=float(self.flock_params["k_cohesion"]),
                k_alignment=float(self.flock_params["k_alignment"]),
                k_nav=float(self.flock_params["k_nav"]),
                desired_spacing=self.desired_spacing,
                max_vel=max_vel,
                return_raw_force=True,
            )

        if self.controller_mode == "first_order":
            return self.controller.first_order_formation(
                current_pos=my_pos,
                neighbor_states=neighbors,
                target_pos=self.target_pos,
                is_leader=self.is_leader,
                epsilon=float(self.form_params["epsilon"]),
                gamma_k=float(self.form_params["gamma"]),
                max_vel=max_vel,
                return_raw_force=True,
            )

        if self.controller_mode == "undamped":
            return self.controller.viscoelastic_formation(
                current_pos=my_pos,
                current_vel=my_vel,
                neighbor_states=neighbors,
                target_pos=self.target_pos,
                target_vel=np.zeros(2, dtype=float),
                is_leader=self.is_leader,
                k=float(self.form_params["k"]),
                c=0.0,  # Forced zero damping for Lecture 4 comparison
                gamma=float(self.form_params["gamma"]),
                max_vel=max_vel,
                gamma_c=0.0,
                return_raw_force=True,
            )

        # Default leader-follower mode: 'viscoelastic'
        return self.controller.viscoelastic_formation(
            current_pos=my_pos,
            current_vel=my_vel,
            neighbor_states=neighbors,
            target_pos=self.target_pos,
            target_vel=np.zeros(2, dtype=float),
            is_leader=self.is_leader,
            k=float(self.form_params["k"]),
            c=float(self.form_params["c"]),
            gamma=float(self.form_params["gamma"]),
            max_vel=max_vel,
            gamma_c=float(self.form_params["gamma_c"]),
            return_raw_force=True,
        )

    def control_loop(self) -> None:
        if not self.data_received[self.agent_id]:
            return

        my_pos = self.poses[self.agent_id][:2]
        my_theta = float(self.poses[self.agent_id][2])
        my_vel = self.vels[self.agent_id]
        neighbors = self._gather_neighbor_states()

        u_cartesian, raw_force = self._compute_control_vector(my_pos, my_vel, neighbors)

        # Map 2-D Cartesian command to 3-DoF unicycle (v, omega)
        v, omega = self.controller.unicycle_mapping(
            u_x=float(u_cartesian[0]),
            u_y=float(u_cartesian[1]),
            current_theta=my_theta,
            k_omega=float(self.kin_params["k_omega"]),
            max_speed=float(self.kin_params["max_speed"]),
            max_omega=float(self.kin_params["max_omega"]),
        )

        # Publish unicycle velocity command
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(omega)
        self.cmd_pub.publish(cmd)

        # Publish uncapped control force vector for Lecture 4 F_T = sum(||F_i||)
        f_msg = Vector3()
        f_msg.x = float(raw_force[0])
        f_msg.y = float(raw_force[1])
        f_msg.z = float(np.linalg.norm(raw_force))
        self.force_pub.publish(f_msg)


# Backward-compatible class alias in case external scripts import FormAgentNode
FormAgentNode = Lab3AgentNode


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Lab3AgentNode()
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
