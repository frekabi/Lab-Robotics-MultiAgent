#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab2.launch.py
Description:        ROS 2 Launch File for Lab 2 (Discrete-Time Consensus
                    Algorithms: Leaderless Average Consensus and
                    Leader-Follower Consensus).

                    Reads `sim_lab2_params.yml` from the current working
                    directory to determine `num_agents`, accepts two CLI launch
                    arguments (`graph_type` and `epsilon`), launches the
                    central simulation node (`sim_node_lab2`) and all N
                    namespaced distributed agent nodes (`/agent_<i>/agent_node_lab2`),
                    and cleanly shuts down all agent nodes once `sim_node_lab2`
                    exits.

Usage Examples:
    # Default run (uses ring graph & epsilon_default from sim_lab2_params.yml)
    ros2 launch swarm_ros_bridge sim_lab2.launch.py

    # Part 3 / Part 5: Switch communication graph topology via launch argument
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=path
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=ring
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=star
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=complete

    # Part 4: Step-size (epsilon) sensitivity sweep via launch arguments
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=star epsilon:=0.05
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=star epsilon:=0.28
    ros2 launch swarm_ros_bridge sim_lab2.launch.py graph_type:=star epsilon:=0.38

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       December 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import os
import yaml

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    """
    Dynamically build all Lab 2 ROS 2 node actions after resolving CLI launch
    arguments and reading `sim_lab2_params.yml`.
    """
    config_file = 'sim_lab2_params.yml'
    graph_type = LaunchConfiguration('graph_type').perform(context).strip().lower()
    epsilon_str = LaunchConfiguration('epsilon').perform(context).strip()

    try:
        epsilon = float(epsilon_str)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid launch argument epsilon:='{epsilon_str}'. Must be a numeric value (e.g., 0.15)."
        ) from exc

    if not os.path.exists(config_file):
        raise FileNotFoundError(
            f"Cannot find '{config_file}' in {os.getcwd()}. "
            "Run `python3 src/swarm_ros_bridge/sim_lab2_init.py` from your workspace root first."
        )

    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    meta = config.get('lab2_meta', {})
    arena = config.get('arena_params', {})
    cons = config.get('consensus_params', {})

    scenario = str(meta.get('scenario', 'leaderless'))
    available_graphs = list(meta.get('available_graphs', ['path', 'ring', 'star', 'complete']))
    num_agents = int(arena.get('num_agents', 6))

    if not graph_type:
        graph_type = str(meta.get('default_graph_type', 'ring'))

    if graph_type not in available_graphs:
        raise ValueError(
            f"Unknown graph_type:='{graph_type}'. Valid options are: {available_graphs}."
        )

    eff_epsilon = epsilon if epsilon > 0.0 else float(cons.get('epsilon_default', 0.15))

    actions = [
        LogInfo(
            msg=(
                f"[Lab 2 Launch] scenario={scenario} | N={num_agents} agents | "
                f"graph_type={graph_type} | epsilon={eff_epsilon:.3f}"
            )
        )
    ]

    # 1. Spawn N distributed agent nodes under namespaces /agent_0 ... /agent_{N-1}
    for agent_id in range(num_agents):
        agent_node = Node(
            package='swarm_ros_bridge',
            executable='agent_node_lab2',
            namespace=f'agent_{agent_id}',
            name='agent_node_lab2',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'agent_id': agent_id,
                'graph_type': graph_type,
                'epsilon': float(epsilon),
            }],
        )
        actions.append(agent_node)

    # 2. Spawn central simulation, visualisation, and logging node (/sim_node_lab2)
    sim_node = Node(
        package='swarm_ros_bridge',
        executable='sim_node_lab2',
        name='sim_node_lab2',
        output='screen',
        emulate_tty=True,
        parameters=[{
            'config_file': config_file,
            'graph_type': graph_type,
            'epsilon': float(epsilon),
        }],
    )
    actions.append(sim_node)

    # 3. Cleanly shut down all agent nodes as soon as sim_node_lab2 finishes
    shutdown_on_sim_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=sim_node,
            on_exit=[
                LogInfo(msg='[Lab 2 Launch] sim_node_lab2 exited. Shutting down all agent nodes...'),
                Shutdown(reason='Lab 2 simulation completed'),
            ],
        )
    )
    actions.append(shutdown_on_sim_exit)

    return actions


def generate_launch_description():
    # ==========================================================================
    # ROS 2 CLI Launch Arguments (2 arguments for topology & sensitivity sweeps)
    # ==========================================================================
    graph_type_arg = DeclareLaunchArgument(
        'graph_type',
        default_value='ring',
        description="Communication graph topology: 'path', 'ring', 'star', or 'complete'.",
    )

    epsilon_arg = DeclareLaunchArgument(
        'epsilon',
        default_value='-1.0',
        description='Consensus step size epsilon (> 0 overrides sim_lab2_params.yml default).',
    )

    return LaunchDescription([
        graph_type_arg,
        epsilon_arg,
        OpaqueFunction(function=launch_setup),
    ])
