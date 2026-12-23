#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab1.launch.py
Description:        ROS 2 launch file for Lab 1 (ROS 2 fundamentals and
                    reciprocal area sweeping). Launches the central simulation
                    monitor / rosbag node (sim_node_lab1) and four namespaced
                    sweeping agent nodes (agent_0 .. agent_3), with a guided
                    FINAL TASK block to add agents 4, 5, and 6.

                    Run from /workspace/swarm_ws after running sim_lab1_init.py:
                        ros2 launch swarm_ros_bridge sim_lab1.launch.py

                    Optional launch arguments (3 max):
                        config_file:=sim_lab1_params.yml
                        enable_visualization:=false
                        auto_shutdown:=true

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
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    """Validate the generated YAML file and build all Lab 1 node actions."""
    config_file = LaunchConfiguration('config_file').perform(context).strip()
    enable_vis = LaunchConfiguration('enable_visualization').perform(context).strip()
    auto_shutdown = LaunchConfiguration('auto_shutdown').perform(context).strip()

    if not os.path.exists(config_file):
        raise FileNotFoundError(
            f"Cannot find '{config_file}' in {os.getcwd()}. "
            "Please run 'python3 src/swarm_ros_bridge/sim_lab1_init.py' first."
        )

    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    yaml_num_agents = int(config['arena_params']['num_agents'])

    # -------------------------------------------------------------------------
    # 1. Central Simulation Monitor & Rosbag Recorder Node (3 launch params)
    # -------------------------------------------------------------------------
    sim_node = Node(
        package='swarm_ros_bridge',
        executable='sim_node_lab1',
        name='sim_node_lab1',
        parameters=[{
            'config_file': config_file,
            'enable_visualization': enable_vis,
            'auto_shutdown': auto_shutdown,
        }],
        output='screen',
    )

    # -------------------------------------------------------------------------
    # 2. Four Namespaced Sweeping Agent Nodes (agent_0 .. agent_3)
    #    Each agent receives 3 parameters: agent_id, config_file, strip_index
    #    (strip_index = -1 tells the node to use strip_assignment from YAML).
    # -------------------------------------------------------------------------
    agent_nodes = [
        Node(
            package='swarm_ros_bridge',
            executable='agent_node_lab1',
            namespace='agent_0',
            name='agent_node',
            parameters=[{
                'agent_id': 0,
                'config_file': config_file,
                'strip_index': -1,
            }],
            output='screen',
        ),
        Node(
            package='swarm_ros_bridge',
            executable='agent_node_lab1',
            namespace='agent_1',
            name='agent_node',
            parameters=[{
                'agent_id': 1,
                'config_file': config_file,
                'strip_index': -1,
            }],
            output='screen',
        ),
        Node(
            package='swarm_ros_bridge',
            executable='agent_node_lab1',
            namespace='agent_2',
            name='agent_node',
            parameters=[{
                'agent_id': 2,
                'config_file': config_file,
                'strip_index': -1,
            }],
            output='screen',
        ),
        Node(
            package='swarm_ros_bridge',
            executable='agent_node_lab1',
            namespace='agent_3',
            name='agent_node',
            parameters=[{
                'agent_id': 3,
                'config_file': config_file,
                'strip_index': -1,
            }],
            output='screen',
        ),

        # =====================================================================
        # FINAL TASK (7 Agents): Add 3 More Namespaced Agent Nodes
        # ---------------------------------------------------------------------
        # To run the 7-agent simulation:
        #   1. In sim_lab1_init.py, set num_agents_setting = 7 and re-run it
        #      to regenerate sim_lab1_params.yml.
        #   2. In sim_node_lab1.py, add subscribers & callbacks for agents
        #      4, 5, and 6, and update bag_prefix to 'lab1_sweep_7agents'.
        #   3. Uncomment the 3 Node(...) blocks below for agent_4..agent_6.
        # =====================================================================
        # Node(
        #     package='swarm_ros_bridge',
        #     executable='agent_node_lab1',
        #     namespace='agent_4',
        #     name='agent_node',
        #     parameters=[{
        #         'agent_id': 4,
        #         'config_file': config_file,
        #         'strip_index': -1,
        #     }],
        #     output='screen',
        # ),
        # Node(
        #     package='swarm_ros_bridge',
        #     executable='agent_node_lab1',
        #     namespace='agent_5',
        #     name='agent_node',
        #     parameters=[{
        #         'agent_id': 5,
        #         'config_file': config_file,
        #         'strip_index': -1,
        #     }],
        #     output='screen',
        # ),
        # Node(
        #     package='swarm_ros_bridge',
        #     executable='agent_node_lab1',
        #     namespace='agent_6',
        #     name='agent_node',
        #     parameters=[{
        #         'agent_id': 6,
        #         'config_file': config_file,
        #         'strip_index': -1,
        #     }],
        #     output='screen',
        # ),
    ]

    if len(agent_nodes) != yaml_num_agents:
        print(
            f"[WARNING] sim_lab1.launch.py is launching {len(agent_nodes)} agent nodes, "
            f"but '{config_file}' has num_agents = {yaml_num_agents}. "
            "Make sure sim_lab1_init.py, sim_node_lab1.py, and sim_lab1.launch.py match."
        )

    return [sim_node] + agent_nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'config_file',
            default_value='sim_lab1_params.yml',
            description='Path to YAML parameter file generated by sim_lab1_init.py.',
        ),
        DeclareLaunchArgument(
            'enable_visualization',
            default_value='',
            description="Optional override for live plot: '' (use YAML), 'true', or 'false'.",
        ),
        DeclareLaunchArgument(
            'auto_shutdown',
            default_value='',
            description="Optional override to stop sim_node after bag closes: '' (use YAML), 'true', or 'false'.",
        ),
        OpaqueFunction(function=launch_setup),
    ])
