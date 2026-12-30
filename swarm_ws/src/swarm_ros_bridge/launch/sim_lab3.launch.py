#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab3.launch.py
Location:           <swarm_ws>/src/swarm_ros_bridge/launch/sim_lab3.launch.py
Description:        ROS 2 Humble Launch File for Lab 3: Swarm Flocking &
                    Formation Control (COMP4241, Durham University).

                    Replaces/extends the coursework `sim_form.launch.py` with:
                      1. Runtime YAML config auto-discovery (defaults to
                         `sim_lab3_params.yml`, falls back to legacy
                         `sim_form_params.yml` when `config_file` is omitted).
                      2. Dynamic spawning of `sim_node_lab3` plus N
                         `agent_node_lab3` nodes (`/agent_0` .. `/agent_<N-1>`,
                         matching `ros2 node info /agent_0` lab tasks).
                      3. Full launch-argument overrides compatible with Lab 3
                         controller comparisons, topology studies, ROS 2
                         subscription-wiring checks, and gain sweeps.
                      4. Automatic fleet shutdown (`OnProcessExit` -> `ShutdownEvent`)
                         once `sim_node_lab3` finishes and exports its `.npz`
                         archive and 2x3 PNG report.

                    Quick Usage (from `/workspace/swarm_ws`):
                      # Default run (inherits settings from agent_node_lab3.py)
                      ros2 launch swarm_ros_bridge sim_lab3.launch.py

                      # Flocking / leader-follower headless fast sweep
                      ros2 launch swarm_ros_bridge sim_lab3.launch.py \
                        network_type:=proximity_conditioned \
                        controller_mode:=viscoelastic \
                        gains_json:='{"k": 0.08, "c": 0.80}' \
                        run_tag:=k008 \
                        enable_live_viz:=false sim_rate_scale:=3.0

                      # Check decentralized DDS subscriptions with `ros2 node info /agent_0`
                      ros2 launch swarm_ros_bridge sim_lab3.launch.py \
                        subscribe_mode:=neighbors_only

                      # Save offline replay GIF alongside 2x3 PNG report
                      ros2 launch swarm_ros_bridge sim_lab3.launch.py \
                        save_gif_on_exit:=true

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
import os
from pathlib import Path
from typing import List, Tuple

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown as ShutdownEvent
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


_VALID_NETWORKS = ("fully_connected", "proximity_conditioned")
_VALID_CONTROLLERS = ("auto", "flocking", "first_order", "undamped", "viscoelastic")
_VALID_SUB_MODES = ("all", "neighbors_only")


def _resolve_config_file(raw_path: str) -> str:
    """
    Resolve YAML config path from explicit argument, cwd, or `<swarm_ws>/`.
    If `raw_path` is empty, searches `sim_lab3_params.yml` then legacy `sim_form_params.yml`.
    If `raw_path` is explicitly provided and missing, raises FileNotFoundError.
    """
    raw = str(raw_path).strip()
    if raw:
        if os.path.isfile(raw):
            return os.path.abspath(raw)
        candidates = [raw]
    else:
        candidates = ["sim_lab3_params.yml", "sim_form_params.yml"]

    search_roots = [Path.cwd().resolve(), Path(__file__).resolve().parent]
    for root in search_roots:
        for folder in (root, *root.parents[:6]):
            for name in candidates:
                cand = folder / name
                if cand.is_file():
                    return str(cand)

    target_desc = raw if raw else "sim_lab3_params.yml (or sim_form_params.yml)"
    raise FileNotFoundError(
        f"[sim_lab3.launch] Configuration file '{target_desc}' not found. "
        "Run `python3 src/swarm_ros_bridge/sim_lab3_init.py` from `/workspace/swarm_ws` first."
    )


def _parse_bool(raw: str, name: str) -> bool:
    val = str(raw).strip().lower()
    if val in ("true", "1", "yes", "on"):
        return True
    if val in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"[sim_lab3.launch] Invalid boolean for '{name}': '{raw}' (use true/false).")


def _validate_and_load(context) -> Tuple[str, dict, dict]:
    """Read and validate launch configurations against allowed Lab 3 values."""
    cfg_raw = LaunchConfiguration("config_file").perform(context)
    resolved_yaml = _resolve_config_file(cfg_raw)

    with open(resolved_yaml, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict) or "arena_params" not in config:
        raise ValueError(f"[sim_lab3.launch] Invalid YAML schema in '{resolved_yaml}' (missing 'arena_params').")

    network_type = LaunchConfiguration("network_type").perform(context).strip()
    if network_type and network_type not in _VALID_NETWORKS:
        raise ValueError(
            f"[sim_lab3.launch] Invalid network_type='{network_type}'. "
            f"Allowed: {_VALID_NETWORKS} (or '' to inherit agent_node_lab3.py)."
        )

    controller_mode = LaunchConfiguration("controller_mode").perform(context).strip()
    if controller_mode and controller_mode not in _VALID_CONTROLLERS:
        raise ValueError(
            f"[sim_lab3.launch] Invalid controller_mode='{controller_mode}'. "
            f"Allowed: {_VALID_CONTROLLERS} (or '' to inherit agent_node_lab3.py)."
        )

    subscribe_mode = LaunchConfiguration("subscribe_mode").perform(context).strip().lower()
    if subscribe_mode and subscribe_mode not in _VALID_SUB_MODES:
        raise ValueError(
            f"[sim_lab3.launch] Invalid subscribe_mode='{subscribe_mode}'. "
            f"Allowed: {_VALID_SUB_MODES} (or '' to inherit agent_node_lab3.py)."
        )

    gains_json = LaunchConfiguration("gains_json").perform(context).strip()
    if gains_json:
        try:
            parsed = json.loads(gains_json)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"[sim_lab3.launch] Malformed gains_json='{gains_json}': {exc}. "
                'Example: gains_json:=\'{"k": 0.08, "c": 0.80}\''
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"[sim_lab3.launch] gains_json must decode to a JSON object, got {type(parsed).__name__}.")

    dt = float(LaunchConfiguration("dt").perform(context))
    if dt <= 0.0:
        raise ValueError(f"[sim_lab3.launch] dt must be > 0, got {dt}.")

    time_steps = int(LaunchConfiguration("time_steps").perform(context))
    if time_steps < 1:
        raise ValueError(f"[sim_lab3.launch] time_steps must be >= 1, got {time_steps}.")

    viz_stride = max(1, int(LaunchConfiguration("viz_stride").perform(context)))
    sim_rate_scale = float(LaunchConfiguration("sim_rate_scale").perform(context))
    if sim_rate_scale <= 0.0:
        raise ValueError(f"[sim_lab3.launch] sim_rate_scale must be > 0, got {sim_rate_scale}.")

    startup_wait_s = max(0.0, float(LaunchConfiguration("startup_wait_s").perform(context)))
    gif_stride = max(1, int(LaunchConfiguration("gif_stride").perform(context)))
    gif_fps = max(1.0, float(LaunchConfiguration("gif_fps").perform(context)))

    agent_output = LaunchConfiguration("agent_output").perform(context).strip().lower()
    if agent_output not in ("log", "screen"):
        raise ValueError(f"[sim_lab3.launch] Invalid agent_output='{agent_output}' (use 'log' or 'screen').")

    opts = {
        "network_type":        network_type,
        "controller_mode":     controller_mode,
        "subscribe_mode":      subscribe_mode,
        "gains_json":          gains_json,
        "run_tag":             LaunchConfiguration("run_tag").perform(context).strip(),
        "dt":                  dt,
        "time_steps":          time_steps,
        "log_dir":             LaunchConfiguration("log_dir").perform(context).strip(),
        "reports_dir":         LaunchConfiguration("reports_dir").perform(context).strip(),
        "enable_live_viz":     _parse_bool(LaunchConfiguration("enable_live_viz").perform(context), "enable_live_viz"),
        "viz_stride":          viz_stride,
        "sim_rate_scale":      sim_rate_scale,
        "startup_wait_s":      startup_wait_s,
        "save_report_on_exit": _parse_bool(LaunchConfiguration("save_report_on_exit").perform(context), "save_report_on_exit"),
        "save_gif_on_exit":    _parse_bool(LaunchConfiguration("save_gif_on_exit").perform(context), "save_gif_on_exit"),
        "gif_stride":          gif_stride,
        "gif_fps":             gif_fps,
        "show_legacy_plots":   _parse_bool(LaunchConfiguration("show_legacy_plots").perform(context), "show_legacy_plots"),
        "agent_output":        agent_output,
    }
    return resolved_yaml, config, opts


def _launch_setup(context, *args, **kwargs) -> List:
    resolved_yaml, config, opts = _validate_and_load(context)

    num_agents = int(config["arena_params"]["num_agents"])
    scenario_type = str(config.get("scenario_type", "flocking"))
    leader_ids = [int(x) for x in config.get("agents", {}).get("leader_ids", [])]

    actions: List = [
        LogInfo(
            msg=(
                f"[sim_lab3.launch] Launching Lab 3 ({scenario_type}, N={num_agents}, leaders={leader_ids}) | "
                f"config={resolved_yaml} | "
                f"net={opts['network_type'] or 'workbench'} | "
                f"ctrl={opts['controller_mode'] or 'workbench'} | "
                f"subs={opts['subscribe_mode'] or 'workbench'} | "
                f"steps={opts['time_steps']} (dt={opts['dt']}s, rate={opts['sim_rate_scale']}x) | "
                f"live_viz={opts['enable_live_viz']} | save_gif={opts['save_gif_on_exit']}"
            )
        )
    ]

    # 1. Simulation Physics, Live Dashboard & Data-Collector Node
    sim_params = {
        "config_file":         ParameterValue(resolved_yaml, value_type=str),
        "network_type":        ParameterValue(opts["network_type"], value_type=str),
        "controller_mode":     ParameterValue(opts["controller_mode"], value_type=str),
        "subscribe_mode":      ParameterValue(opts["subscribe_mode"], value_type=str),
        "gains_json":          ParameterValue(opts["gains_json"], value_type=str),
        "run_tag":             ParameterValue(opts["run_tag"], value_type=str),
        "dt":                  opts["dt"],
        "time_steps":          opts["time_steps"],
        "log_dir":             ParameterValue(opts["log_dir"], value_type=str),
        "reports_dir":         ParameterValue(opts["reports_dir"], value_type=str),
        "enable_live_viz":     opts["enable_live_viz"],
        "viz_stride":          opts["viz_stride"],
        "sim_rate_scale":      opts["sim_rate_scale"],
        "startup_wait_s":      opts["startup_wait_s"],
        "save_report_on_exit": opts["save_report_on_exit"],
        "save_gif_on_exit":    opts["save_gif_on_exit"],
        "gif_stride":          opts["gif_stride"],
        "gif_fps":             opts["gif_fps"],
        "show_legacy_plots":   opts["show_legacy_plots"],
    }

    sim_node = Node(
        package="swarm_ros_bridge",
        executable="sim_node_lab3",
        name="sim_node_lab3",
        parameters=[sim_params],
        output="screen",
        emulate_tty=True,
    )
    actions.append(sim_node)

    # 2. Dynamic Fleet of Agent Control Nodes (/agent_0 .. /agent_<N-1>)
    #    Keep agent_0 on 'screen' so students immediately see the Lecture 4
    #    graph check, subscription count, and any agent syntax/import error.
    for i in range(num_agents):
        agent_params = {
            "agent_id":        i,
            "config_file":     ParameterValue(resolved_yaml, value_type=str),
            "network_type":    ParameterValue(opts["network_type"], value_type=str),
            "controller_mode": ParameterValue(opts["controller_mode"], value_type=str),
            "subscribe_mode":  ParameterValue(opts["subscribe_mode"], value_type=str),
            "gains_json":      ParameterValue(opts["gains_json"], value_type=str),
            "dt":              opts["dt"],
        }
        actions.append(
            Node(
                package="swarm_ros_bridge",
                executable="agent_node_lab3",
                name=f"agent_{i}",
                parameters=[agent_params],
                output="screen" if i == 0 else opts["agent_output"],
                emulate_tty=(i == 0 or opts["agent_output"] == "screen"),
            )
        )

    # 3. Clean fleet shutdown once sim_node_lab3 completes (or exits early)
    actions.append(
        RegisterEventHandler(
            OnProcessExit(
                target_action=sim_node,
                on_exit=[
                    LogInfo(msg="[sim_lab3.launch] sim_node_lab3 exited — shutting down Lab 3 fleet."),
                    EmitEvent(event=ShutdownEvent(reason="sim_node_lab3 finished")),
                ],
            )
        )
    )

    return actions


def generate_launch_description() -> LaunchDescription:
    declared_args = [
        DeclareLaunchArgument(
            "config_file",
            default_value="",
            description="Path to Lab 3 YAML config (auto-discovers sim_lab3_params.yml or sim_form_params.yml if empty).",
        ),
        DeclareLaunchArgument(
            "network_type",
            default_value="",
            description="Override network topology: 'proximity_conditioned' or 'fully_connected' (empty = agent_node_lab3.py setting).",
        ),
        DeclareLaunchArgument(
            "controller_mode",
            default_value="",
            description="Override controller: 'auto', 'flocking', 'first_order', 'undamped', or 'viscoelastic' (empty = workbench setting).",
        ),
        DeclareLaunchArgument(
            "subscribe_mode",
            default_value="",
            description="ROS 2 DDS subscription wiring: 'all' or 'neighbors_only' (empty = workbench setting).",
        ),
        DeclareLaunchArgument(
            "gains_json",
            default_value="",
            description='Optional JSON dict overriding controller/kinematic gains, e.g. \'{"k": 0.08, "c": 0.80}\'.',
        ),
        DeclareLaunchArgument(
            "run_tag",
            default_value="",
            description="Optional short suffix appended to run_id to label experiments (e.g. 'k008_prox').",
        ),
        DeclareLaunchArgument(
            "dt",
            default_value="0.1",
            description="Simulation integration timestep (s).",
        ),
        DeclareLaunchArgument(
            "time_steps",
            default_value="400",
            description="Total simulation steps (400 * 0.1 s = 40.0 s).",
        ),
        DeclareLaunchArgument(
            "sim_rate_scale",
            default_value="1.0",
            description="Wall-clock speed multiplier (>1.0 runs faster for headless sweeps).",
        ),
        DeclareLaunchArgument(
            "startup_wait_s",
            default_value="1.5",
            description="Initial handshake wait (s) for agents to publish first cmd_vel before t=0.",
        ),
        DeclareLaunchArgument(
            "log_dir",
            default_value="results",
            description="Directory for saved .npz mission archives (relative to swarm_ws/ or absolute).",
        ),
        DeclareLaunchArgument(
            "reports_dir",
            default_value="results",
            description="Directory for exported 2x3 PNG reports and replay GIFs.",
        ),
        DeclareLaunchArgument(
            "enable_live_viz",
            default_value="true",
            description="Enable live 2-panel dashboard when DISPLAY is available ('true'/'false').",
        ),
        DeclareLaunchArgument(
            "viz_stride",
            default_value="2",
            description="Update live dashboard every N simulation steps.",
        ),
        DeclareLaunchArgument(
            "save_report_on_exit",
            default_value="true",
            description="Auto-save headless 2x3 PNG performance report on exit ('true'/'false').",
        ),
        DeclareLaunchArgument(
            "save_gif_on_exit",
            default_value="false",
            description="Auto-export offline animated replay GIF on exit ('true'/'false').",
        ),
        DeclareLaunchArgument(
            "gif_stride",
            default_value="6",
            description="Frame stride used when exporting replay GIF.",
        ),
        DeclareLaunchArgument(
            "gif_fps",
            default_value="10.0",
            description="Playback frame rate (FPS) for exported replay GIF.",
        ),
        DeclareLaunchArgument(
            "show_legacy_plots",
            default_value="false",
            description="Also open legacy coursework 6-subplot/formation popups on exit ('true'/'false').",
        ),
        DeclareLaunchArgument(
            "agent_output",
            default_value="log",
            description="Output destination for agent_1..agent_<N-1>: 'log' (clean terminal) or 'screen'.",
        ),
    ]

    return LaunchDescription(declared_args + [OpaqueFunction(function=_launch_setup)])
