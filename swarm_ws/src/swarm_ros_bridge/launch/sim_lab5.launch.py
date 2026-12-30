#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab5.launch.py
Location:           <swarm_ws>/src/swarm_ros_bridge/launch/sim_lab5.launch.py
Description:        ROS 2 Python launch file for Lab 5 (Post-Disaster Search
                    and Rescue Heterogeneous Multi-Agent Robotic System).

                    Reads scenario, arena, robot, and default framework
                    settings from `<swarm_ws>/sim_lab5_config.yml` (generated
                    by `src/swarm_ros_bridge/sim_lab5_init.py`) and spawns all
                    10 ROS 2 nodes for the SAR warehouse mission:
                      - 3 x Type 1 Support & Relay UGVs (T1R1, T1R2, T1R3)
                      - 6 x Type 2 Agile Thermal Scouts (T2R1 - T2R6)
                      - 1 x Simulation Coordinator & Logger (sim_node_lab5)
                      - Optional: `ros2 bag record` when `enable_rosbag:=true`

                    Automatically shuts down all nodes cleanly once
                    `sim_node_lab5` completes and saves its `.npz` archive.

                    QUICK USAGE (from `<swarm_ws>/`):
                      # Step 0 — Generate YAML configuration once (or after edits)
                      python3 src/swarm_ros_bridge/sim_lab5_init.py

                      # Run using defaults stored inside `sim_lab5_config.yml`
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py

                      # Parts 1-5 — Practice individual states (overrides YAML)
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1"
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="2"
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="3"
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="4"
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="5"

                      # Progressive Multi-State Chains
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1,2"
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1,2,3,4"

                      # Overall Mission (All 5 States Continuous)
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1,2,3,4,5"

                      # Fast Headless Sweep (e.g. parameter sensitivity tests)
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1,2,3,4,5" \
                          enable_live_viz:=false sim_rate_scale:=2.5

                      # Custom YAML configuration path
                      ros2 launch swarm_ros_bridge sim_lab5.launch.py \
                          config_file:=/path/to/my_lab5_config.yml

Author:             Fatemeh Rekabi Bana
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
===============================================================================
"""

from __future__ import annotations

import datetime
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    RegisterEventHandler,
    Shutdown,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# ==============================================================================
# STUDENT WORKBENCH — LAUNCH DEFAULTS (PARTS 1-5 & OVERALL MISSION)
# ==============================================================================
# TODO — STUDENT TASK:
#   1. First generate `<swarm_ws>/sim_lab5_config.yml` by running:
#        python3 src/swarm_ros_bridge/sim_lab5_init.py
#   2. Leave `DEFAULT_ACTIVE_STATES = ""` to inherit `default_active_states`
#      from `sim_lab5_config.yml`, OR pass `active_states:="1"` (or "2".."5",
#      "1,2,3,4,5") on the command line to override for Parts 1-5 & Overall.
#   3. For fast batch tuning without X11 overhead, pass `enable_live_viz:=false`
#      and `sim_rate_scale:=2.5`, then inspect results via:
#        ros2 run swarm_ros_bridge sim_lab5_replay
# ==============================================================================
DEFAULT_PACKAGE_NAME: str = "swarm_ros_bridge"
DEFAULT_YAML_FILENAME: str = "sim_lab5_config.yml"
DEFAULT_ACTIVE_STATES: str = ""          # Empty -> inherits `sim_lab5_config.yml`
DEFAULT_LOG_DIR: str = "lab5_logs"

T1_ROBOT_IDS = ("T1R1", "T1R2", "T1R3")
T2_ROBOT_IDS = ("T2R1", "T2R2", "T2R3", "T2R4", "T2R5", "T2R6")


def _discover_default_config_file() -> str:
    """
    Locate `<swarm_ws>/sim_lab5_config.yml` relative to cwd or this launch file.
    Returns empty string if not yet generated so node auto-discovery/error
    guidance handles it cleanly without breaking `--show-args`.
    """
    search_roots = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    checked: set[Path] = set()
    for root in search_roots:
        for folder in (root, *root.parents[:7]):
            candidate = folder / DEFAULT_YAML_FILENAME
            if candidate in checked:
                continue
            checked.add(candidate)
            if candidate.is_file():
                return str(candidate)
    return ""


def generate_launch_description() -> LaunchDescription:
    """Build the 10-node ROS 2 LaunchDescription for Lab 5."""

    default_cfg_path = _discover_default_config_file()

    # --------------------------------------------------------------------------
    # 1. Declare Configurable Launch Arguments
    # --------------------------------------------------------------------------
    declared_args = [
        DeclareLaunchArgument(
            "package_name",
            default_value=DEFAULT_PACKAGE_NAME,
            description="ROS 2 ament_python package containing Lab 5 nodes.",
        ),
        DeclareLaunchArgument(
            "config_file",
            default_value=default_cfg_path,
            description=(
                "Path to `sim_lab5_config.yml` generated by `sim_lab5_init.py` "
                "(empty auto-discovers `<swarm_ws>/sim_lab5_config.yml`)."
            ),
        ),
        DeclareLaunchArgument(
            "active_states",
            default_value=DEFAULT_ACTIVE_STATES,
            description=(
                "Comma-separated state IDs in {1,2,3,4,5} to activate "
                "(e.g. '1', '3', '1,2', or '1,2,3,4,5'; empty inherits YAML)."
            ),
        ),
        DeclareLaunchArgument(
            "max_time",
            default_value="-1.0",
            description=(
                "Simulation horizon in seconds (<= 0 uses state preset default: "
                "60/90/60/60/40 s standalone or 180 s multi-state)."
            ),
        ),
        DeclareLaunchArgument(
            "seed",
            default_value="-1",
            description="Random seed for Type 2 exploration (< 0 inherits YAML default_seed).",
        ),
        DeclareLaunchArgument(
            "log_dir",
            default_value=DEFAULT_LOG_DIR,
            description="Directory where segmented .npz archives (and optional rosbags) are saved.",
        ),
        DeclareLaunchArgument(
            "enable_live_viz",
            default_value="true",
            description="Enable real-time arena + KPI online control panel (true/false).",
        ),
        DeclareLaunchArgument(
            "viz_hz",
            default_value="-1.0",
            description="Refresh rate (Hz) of the live dashboard (<= 0 inherits YAML viz_update_hz).",
        ),
        DeclareLaunchArgument(
            "sim_rate_scale",
            default_value="1.0",
            description="Simulation speed multiplier (1.0 = real time; >1.0 = faster headless runs).",
        ),
        DeclareLaunchArgument(
            "startup_wait_s",
            default_value="1.5",
            description="Max seconds sim_node_lab5 waits for all 9 agents before starting clock.",
        ),
        DeclareLaunchArgument(
            "enable_rosbag",
            default_value="false",
            description="Optionally record raw /lab5/* ROS 2 topics via `ros2 bag record` (true/false).",
        ),
        DeclareLaunchArgument(
            "t1_tunables_json",
            default_value="",
            description="Optional JSON dict overriding Type 1 student tunables from CLI.",
        ),
        DeclareLaunchArgument(
            "t2_tunables_json",
            default_value="",
            description="Optional JSON dict overriding Type 2 student tunables from CLI.",
        ),
        DeclareLaunchArgument(
            "coord_tunables_json",
            default_value="",
            description="Optional JSON dict overriding coordinator/Base tunables from CLI.",
        ),
    ]

    pkg_name        = LaunchConfiguration("package_name")
    config_file     = LaunchConfiguration("config_file")
    active_states   = LaunchConfiguration("active_states")
    max_time        = LaunchConfiguration("max_time")
    seed            = LaunchConfiguration("seed")
    log_dir         = LaunchConfiguration("log_dir")
    enable_live_viz = LaunchConfiguration("enable_live_viz")
    viz_hz          = LaunchConfiguration("viz_hz")
    sim_rate_scale  = LaunchConfiguration("sim_rate_scale")
    startup_wait_s  = LaunchConfiguration("startup_wait_s")
    enable_rosbag   = LaunchConfiguration("enable_rosbag")
    t1_tunables     = LaunchConfiguration("t1_tunables_json")
    t2_tunables     = LaunchConfiguration("t2_tunables_json")
    coord_tunables  = LaunchConfiguration("coord_tunables_json")

    # Strongly typed ParameterValues (prevents ROS 2 Humble type-mismatch errors,
    # e.g., `active_states:="1"` being auto-cast to int instead of str!)
    param_config_file = ParameterValue(config_file, value_type=str)
    param_states      = ParameterValue(active_states, value_type=str)
    param_max_time    = ParameterValue(max_time, value_type=float)
    param_seed        = ParameterValue(seed, value_type=int)
    param_log_dir     = ParameterValue(log_dir, value_type=str)
    param_live_viz    = ParameterValue(enable_live_viz, value_type=bool)
    param_viz_hz      = ParameterValue(viz_hz, value_type=float)
    param_rate_scale  = ParameterValue(sim_rate_scale, value_type=float)
    param_wait_s      = ParameterValue(startup_wait_s, value_type=float)
    param_t1_tunables = ParameterValue(t1_tunables, value_type=str)
    param_t2_tunables = ParameterValue(t2_tunables, value_type=str)
    param_c_tunables  = ParameterValue(coord_tunables, value_type=str)

    # --------------------------------------------------------------------------
    # 2. Spawn 3 x Type 1 Support & Relay UGV Nodes (T1R1 - T1R3)
    # --------------------------------------------------------------------------
    agent_nodes = []
    for rid in T1_ROBOT_IDS:
        agent_nodes.append(
            Node(
                package=pkg_name,
                executable="agent_node_lab5",
                name=f"agent_{rid.lower()}",
                output="screen",
                parameters=[{
                    "config_file":   param_config_file,
                    "robot_id":      rid,
                    "agent_type":    1,
                    "active_states": param_states,
                    "seed":          param_seed,
                    "tunables_json": param_t1_tunables,
                }],
            )
        )

    # --------------------------------------------------------------------------
    # 3. Spawn 6 x Type 2 Agile Thermal Scout Nodes (T2R1 - T2R6)
    # --------------------------------------------------------------------------
    for rid in T2_ROBOT_IDS:
        agent_nodes.append(
            Node(
                package=pkg_name,
                executable="agent_node_lab5",
                name=f"agent_{rid.lower()}",
                output="screen",
                parameters=[{
                    "config_file":   param_config_file,
                    "robot_id":      rid,
                    "agent_type":    2,
                    "active_states": param_states,
                    "seed":          param_seed,
                    "tunables_json": param_t2_tunables,
                }],
            )
        )

    # --------------------------------------------------------------------------
    # 4. Spawn Simulation Coordinator & `.npz` Data Collector (`sim_node_lab5`)
    # --------------------------------------------------------------------------
    sim_node = Node(
        package=pkg_name,
        executable="sim_node_lab5",
        name="sim_node_lab5",
        output="screen",
        parameters=[{
            "config_file":     param_config_file,
            "active_states":   param_states,
            "max_time":        param_max_time,
            "seed":            param_seed,
            "log_dir":         param_log_dir,
            "enable_live_viz": param_live_viz,
            "viz_hz":          param_viz_hz,
            "sim_rate_scale":  param_rate_scale,
            "startup_wait_s":  param_wait_s,
            "tunables_json":   param_c_tunables,
        }],
    )

    # --------------------------------------------------------------------------
    # 5. Optional Raw ROS 2 Bag Recorder (`enable_rosbag:=true`)
    # --------------------------------------------------------------------------
    ts_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    bag_out_path = PathJoinSubstitution([log_dir, f"rosbag_lab5_{ts_tag}"])
    rosbag_proc = ExecuteProcess(
        cmd=["ros2", "bag", "record", "--regex", "/lab5/.*", "-o", bag_out_path],
        output="screen",
        condition=IfCondition(enable_rosbag),
    )

    # --------------------------------------------------------------------------
    # 6. Auto-Shutdown Entire Launch Session When `sim_node_lab5` Exits
    # --------------------------------------------------------------------------
    shutdown_on_sim_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=sim_node,
            on_exit=[
                LogInfo(msg="[sim_lab5.launch] sim_node_lab5 exited — shutting down Lab 5 fleet."),
                Shutdown(reason="Lab 5 simulation finished and saved archive."),
            ],
        )
    )

    banner = LogInfo(
        msg=[
            "[sim_lab5.launch] Launching Lab 5 SAR MARS (3 Type 1 + 6 Type 2 + sim_node_lab5) | ",
            "config_file=", config_file,
            " | active_states=[", active_states, "] | live_viz=", enable_live_viz,
        ]
    )

    return LaunchDescription(
        declared_args
        + [banner]
        + agent_nodes
        + [sim_node, rosbag_proc, shutdown_on_sim_exit]
    )
