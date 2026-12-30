#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               agent_node_lab5.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/agent_node_lab5.py
Description:        Unified ROS 2 agent node for Lab 5 (Post-Disaster SAR
                    Heterogeneous MARS).

                    Loads scenario, arena, robot, and default framework
                    parameters from `<swarm_ws>/sim_lab5_config.yml` (generated
                    by `src/swarm_ros_bridge/sim_lab5_init.py`) via
                    `lab5_config.py`. Reads `robot_id` and `agent_type`
                    (1 = Support/Relay UGV, 2 = Agile Thermal Scout) from
                    launch parameters, instantiates the corresponding brain
                    from `lab5_framework_alg.py`, and executes local
                    sense-think-act cycles on each perception packet from
                    `sim_node_lab5.py`.

                    STUDENT WORKBENCH:
                      Edit ONLY the `# TODO — STUDENT TASK` parameter blocks in
                      `get_type1_student_tunables()` and
                      `get_type2_student_tunables()` below to experiment with
                      Parts 1-5 individually and finalize your Overall Mission
                      configuration. You do NOT need to edit
                      `lab5_framework_alg.py`.

Author:             Fatemeh Rekabi Bana
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
===============================================================================
"""

from __future__ import annotations

import json
from typing import Any, Dict

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String

try:
    from . import lab5_config as cfg
    from . import lab5_framework_alg as alg
except ImportError:
    import lab5_config as cfg
    import lab5_framework_alg as alg


# ==============================================================================
# STUDENT WORKBENCH — PARAMETER TUNING FOR PARTS 1-5 & OVERALL MISSION
# ==============================================================================
# How to use this section:
#   1. First generate `<swarm_ws>/sim_lab5_config.yml` from `swarm_ws/`:
#        python3 src/swarm_ros_bridge/sim_lab5_init.py
#   2. Run each state individually (e.g., `active_states:="1"`, then `"2"`, ...)
#      with default values first to establish your baseline in `sim_lab5_replay.py`.
#   3. Modify 1-3 parameters in the relevant `# TODO — STUDENT TASK` block below,
#      re-run that state, and compare performance plots & failure modes.
#   4. For the Overall Mission (`active_states:="1,2,3,4,5"`), lock in your best
#      combined configuration across all 5 states and analyse mission success and
#      any failure points (link breaks, missed targets, battery depletion, jams).
# ==============================================================================

def get_type1_student_tunables() -> Dict[str, Any]:
    """
    Tunable framework parameters for Type 1 Support & Relay UGVs (T1R1-T1R3).
    All defaults are loaded from `sim_lab5_config.yml` via `lab5_config.py`.
    """
    cfg.ensure_loaded()
    tunables: Dict[str, Any] = {}

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 1 — State S1: T1 Formation & Consensus)
    # Practice S1 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1"
    # Try changing:
    #   - Formation (k_p, k_f, d_col): e.g. lower k_f (0.15) vs high k_f (1.2);
    #     observe settling time, link distance margin (<= 9 m), and debris clearance.
    #   - Consensus (alpha, beta, c_th): check stability bound (2*alpha + beta < 1)!
    #     Try c_th = 0.60 (premature S1->S2!) vs 0.92, or alpha = 0.48 (oscillation).
    # --------------------------------------------------------------------------
    tunables.update({
        "k_p":   cfg.S1_FORMATION_PARAMS["k_p"],    # default: 0.60 s^-1
        "k_f":   cfg.S1_FORMATION_PARAMS["k_f"],    # default: 0.50 s^-1
        "d_col": cfg.S1_FORMATION_PARAMS["d_col"],  # default: 1.60 m
        "alpha": cfg.S1_CONSENSUS_PARAMS["alpha"],  # default: 0.28
        "beta":  cfg.S1_CONSENSUS_PARAMS["beta"],   # default: 0.10
        "c_th":  cfg.S1_CONSENSUS_PARAMS["c_th"],   # default: 0.92
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 2 — State S2: T1 Constrained Anchor Shift)
    # Practice S2 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="2"
    # Try changing:
    #   - k_shift: 0.0 (static triangle) vs 0.18 (slow shift) vs 0.50 (fast shift).
    #   - d_safe_link: 9.0 m (safe) vs 11.8 m (risk of breaking 12 m backbone!).
    # --------------------------------------------------------------------------
    tunables.update({
        "k_shift":     cfg.S2_EXPLORATION_PARAMS["k_shift"],      # default: 0.18
        "d_safe_link": cfg.S2_EXPLORATION_PARAMS["d_safe_link"],  # default: 9.00 m
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 3 — State S3: Multi-Hop Target Deduplication)
    # Practice S3 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="3"
    # Try changing:
    #   - dedup_radius: 0.5 m (causes duplicate target counts) vs 2.0 m vs 6.0 m
    #     (risk of merging two distinct survivors into one!).
    # --------------------------------------------------------------------------
    tunables.update({
        "dedup_radius": cfg.S3_VERIFICATION_PARAMS["dedup_radius"],  # default: 2.00 m
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 4 — State S4: T1 Dock Queue Load Balancing)
    # Practice S4 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="4"
    # Try changing:
    #   - redirect_load_th: 2 (redirect overflow scout to idle T1) vs 99 (disable
    #     load balancing and observe longer wait queues / lower min battery SoC).
    # --------------------------------------------------------------------------
    tunables.update({
        "redirect_load_th": cfg.S4_RECHARGING_PARAMS["redirect_load_th"],  # default: 2
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 5 — State S5: Recall Beacon & T1 Retraction)
    # Practice S5 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="5"
    # Try changing:
    #   - recall_tx_range: 8.5 m (tether beacon) vs 4.0 m (short-range check-in).
    #   - t1_retract_speed: 0.35 m/s vs 0.15 m/s (check overall return time).
    # --------------------------------------------------------------------------
    tunables.update({
        "recall_tx_range":  cfg.S5_FLOCKING_PARAMS["recall_tx_range"],   # default: 8.50 m
        "t1_retract_speed": cfg.S5_FLOCKING_PARAMS["t1_retract_speed"],  # default: 0.35 m/s
    })

    return tunables


def get_type2_student_tunables() -> Dict[str, Any]:
    """
    Tunable framework parameters for Type 2 Agile Thermal Scouts (T2R1-T2R6).
    All defaults are loaded from `sim_lab5_config.yml` via `lab5_config.py`.
    """
    cfg.ensure_loaded()
    tunables: Dict[str, Any] = {}

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 2 — State S2: Tethered Frontier Exploration)
    # Practice S2 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="2"
    # Try changing:
    #   - tether_radius: 5.5 m (tight -> missed corners) vs 8.5 m vs 12.0 m
    #     (wide -> higher coverage, but risky once S4 battery drain turns on!).
    #   - w_repel: 0.0 (no anti-overlap) vs 1.40 vs 3.0; inspect overlap ratio.
    #   - w_frontier: 0.3 vs 1.00 vs 2.0; compare coverage growth curve in replay.
    # --------------------------------------------------------------------------
    tunables.update({
        "tether_radius": cfg.S2_EXPLORATION_PARAMS["tether_radius"],  # default: 8.50 m
        "w_repel":       cfg.S2_EXPLORATION_PARAMS["w_repel"],        # default: 1.40
        "w_frontier":    cfg.S2_EXPLORATION_PARAMS["w_frontier"],     # default: 1.00
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 3 — State S3: Thermal Verification & Decoy Filter)
    # Practice S3 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="3"
    # Try changing:
    #   - i_inspect (0.35) & i_confirm (0.65): set i_confirm = 0.38 to see the
    #     weak decoy (I_peak = 0.40) trigger a false positive! Set 0.95 to see
    #     scouts miss real survivors on outer-rim passes.
    #   - tau_verify: 0.5 s vs 2.0 s vs 5.0 s (speed vs verification accuracy).
    # --------------------------------------------------------------------------
    tunables.update({
        "i_inspect":  cfg.S3_VERIFICATION_PARAMS["i_inspect"],   # default: 0.35
        "i_confirm":  cfg.S3_VERIFICATION_PARAMS["i_confirm"],   # default: 0.65
        "tau_verify": cfg.S3_VERIFICATION_PARAMS["tau_verify"],  # default: 2.00 s
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 4 — State S4: Battery Safety & Dock Queueing)
    # Practice S4 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="4"
    # Try changing:
    #   - e_rth_pct: 0.35 (safe) vs 0.15 (scouts die en route to charging pad!).
    #   - e_exit_pct: 0.95 (clean hysteresis) vs 0.40 (rapid charge-chattering).
    #   - use_dynamic_rth: True vs False (compare survival when tether is wide).
    #   - queue_radius (2.20 m) & w_yield (1.80): observe outer-ring yielding.
    # --------------------------------------------------------------------------
    tunables.update({
        "e_rth_pct":       cfg.S4_RECHARGING_PARAMS["e_rth_pct"],        # default: 0.35
        "e_exit_pct":      cfg.S4_RECHARGING_PARAMS["e_exit_pct"],       # default: 0.95
        "use_dynamic_rth": cfg.S4_RECHARGING_PARAMS["use_dynamic_rth"],  # default: True
        "queue_radius":    cfg.S4_RECHARGING_PARAMS["queue_radius"],     # default: 2.20 m
        "w_yield":         cfg.S4_RECHARGING_PARAMS["w_yield"],          # default: 1.80
    })

    # --------------------------------------------------------------------------
    # TODO — STUDENT TASK (Part 5 — State S5: Guided Flocking Return-to-Base)
    # Practice S5 alone:
    #   ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="5"
    # Try changing:
    #   - w_sep: 2.60 (safe) vs 0.40 (inter-scout distance drops below 0.80 m!).
    #   - w_ali: 0.60 vs 0.0 (unaligned flock) vs 2.5 (sluggish heading turns).
    #   - w_goal: 1.00 vs 0.25 (slow return exceeds 30 s battery budget!).
    # --------------------------------------------------------------------------
    tunables.update({
        "w_sep":  cfg.S5_FLOCKING_PARAMS["w_sep"],   # default: 2.60
        "w_ali":  cfg.S5_FLOCKING_PARAMS["w_ali"],   # default: 0.60
        "w_goal": cfg.S5_FLOCKING_PARAMS["w_goal"],  # default: 1.00
    })

    return tunables


# ==============================================================================
# Unified ROS 2 Agent Node (Type 1 Support UGV or Type 2 Thermal Scout)
# ==============================================================================
class AgentNodeLab5(Node):
    """
    Lightweight ROS 2 wrapper around `Type1AgentBrain` and `Type2AgentBrain`.
    Subscribes to range-gated perception packets from `sim_node_lab5.py` and
    publishes velocity commands (`Twist`) and outgoing radio packets (`String`).
    """

    def __init__(self) -> None:
        super().__init__("agent_node_lab5")

        # Declare ROS 2 launch parameters
        self.declare_parameter("config_file", "")
        self.declare_parameter("robot_id", "T1R1")
        self.declare_parameter("agent_type", 1)
        self.declare_parameter("active_states", "")
        self.declare_parameter("seed", -1)
        self.declare_parameter("tunables_json", "")

        # Load YAML configuration first (`sim_lab5_config.yml`)
        config_file_arg = str(self.get_parameter("config_file").value).strip()
        cfg.ensure_loaded(config_file_arg or None)

        self.robot_id: str = str(self.get_parameter("robot_id").value)
        self.agent_type: int = int(self.get_parameter("agent_type").value)
        raw_states = str(self.get_parameter("active_states").value).strip()
        self.active_states = cfg.parse_active_states(
            raw_states if raw_states else cfg.DEFAULT_ACTIVE_STATES
        )
        seed_arg = int(self.get_parameter("seed").value)
        self.seed: int = seed_arg if seed_arg >= 0 else int(cfg.DEFAULT_SEED)
        tunables_raw = str(self.get_parameter("tunables_json").value).strip()

        ic = cfg.get_preset_initial_conditions(self.active_states)
        init_state = int(ic["states"][self.robot_id])

        if self.agent_type == 1:
            tunables = get_type1_student_tunables()
        elif self.agent_type == 2:
            tunables = get_type2_student_tunables()
        else:
            raise ValueError(f"Unsupported agent_type={self.agent_type}; expected 1 or 2.")

        if tunables_raw:
            tunables.update(json.loads(tunables_raw))

        if self.agent_type == 1:
            self.brain = alg.Type1AgentBrain(
                robot_id=self.robot_id,
                active_states=self.active_states,
                tunables=tunables,
                initial_state=init_state,
                initial_consensus=float(ic["t1_consensus"][self.robot_id]),
                config_file=config_file_arg or None,
            )
        else:
            self.brain = alg.Type2AgentBrain(
                robot_id=self.robot_id,
                active_states=self.active_states,
                tunables=tunables,
                initial_state=init_state,
                seed=self.seed,
                config_file=config_file_arg or None,
            )

        self.sim_done: bool = False

        cmd_topic = cfg.ROS_TOPICS["cmd_vel_fmt"].format(rid=self.robot_id)
        comm_topic = cfg.ROS_TOPICS["comm_out_fmt"].format(rid=self.robot_id)
        self.pub_cmd = self.create_publisher(Twist, cmd_topic, 10)
        self.pub_comm = self.create_publisher(String, comm_topic, 10)

        perc_topic = cfg.ROS_TOPICS["perception_fmt"].format(rid=self.robot_id)
        self.sub_perc = self.create_subscription(String, perc_topic, self._on_perception, 10)
        self.sub_status = self.create_subscription(String, cfg.ROS_TOPICS["sim_status"], self._on_sim_status, 10)

        self.get_logger().info(
            f"[{self.robot_id}] Ready (Type {self.agent_type}, init=S{init_state}, "
            f"active_states={self.active_states}, cfg={cfg.LOADED_CONFIG_PATH})"
        )

    def _on_perception(self, msg: String) -> None:
        """Event-driven sense-think-act step triggered by `sim_node_lab5.py`."""
        if self.sim_done:
            return
        try:
            perception = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warning(f"[{self.robot_id}] Bad perception JSON: {exc}")
            return

        cmd_vel, comm_out = self.brain.step(perception)

        twist = Twist()
        twist.linear.x = float(cmd_vel[0])
        twist.linear.y = float(cmd_vel[1])
        self.pub_cmd.publish(twist)

        comm_msg = String()
        comm_msg.data = json.dumps(comm_out, separators=(",", ":"))
        self.pub_comm.publish(comm_msg)

    def _on_sim_status(self, msg: String) -> None:
        """Stop cleanly once `sim_node_lab5.py` signals mission completion."""
        try:
            status = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if status.get("done", False) and not self.sim_done:
            self.sim_done = True
            self.pub_cmd.publish(Twist())
            self.get_logger().info(
                f"[{self.robot_id}] Simulation finished ({status.get('stop_reason', 'done')}). Stopping."
            )
            rclpy.shutdown()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AgentNodeLab5()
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
