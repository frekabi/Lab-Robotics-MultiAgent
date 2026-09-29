#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               [Insert Filename Here, e.g., agent_node.py]
Description:        [Briefly describe what this script does, e.g., ROS 2 Agent 
                    Node for simulating average consensus and leader-follower 
                    formation control.]
                    
Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      [Insert Module Name/Code, e.g., Multi-Agent Systems]
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import numpy as np

# Adjust imports based on your exact file names
from swarm_ws.src.swarm_ros_bridge.swarm_ros_bridge.multi_agent_gym import MultiAgentArena 
from swarm_ws.src.swarm_ros_bridge.swarm_ros_bridge.swarm_sim import SwarmSimulation
from swarm_ws.src.swarm_ros_bridge.swarm_ros_bridge.visualizer import EnvironmentVisualizer

# --- 1. Simulation & Environment Setup ---
dt = 0.1
time_steps = 150
num_agents = 3

# Initialize the Gymnasium Arena
env = MultiAgentArena(
    num_agents=num_agents,
    num_obstacles=1,
    obstacle_shape='circular',
    obstacle_pos=(5.0, 5.0),
    obstacle_radius=1.0,
    env_size_x=10.0,
    env_size_y=10.0,
    resolution=0.1
)

# Add Wall Option 1: A vertical wall
env.create_vertical_wall(x_pct=0.5, from_bottom=True)

# Initialize the Core Simulation Manager
sim = SwarmSimulation(env=env, num_agents=num_agents, kinematics_order=1, dt=dt)
# Initialize the Visualizer
vis = EnvironmentVisualizer(
    env_size_x=env.env_size_x, 
    env_size_y=env.env_size_y, 
    occupancy_map=env.occupancy_map,
    num_agents=num_agents,
    obstacles=env.base_obstacles  # <-- Add this parameter
)

# --- 2. Initial States & Waypoints ---
# 3 agents starting in the top-left
start_pos = np.array([
    [1.0, 9.0],
    [1.0, 8.5],
    [1.5, 9.0]
]) 

# 3 agents ending in the bottom-right
goal_pos = np.array([
    [9.0, 1.0],
    [9.0, 1.5],
    [8.5, 1.0]
])  

# Intermediate waypoints to clear the obstacle
waypoints = np.array([
    [9.0, 9.0],
    [9.0, 8.5],
    [8.5, 9.0]
])

# Initialize positions in the simulation
sim.initialize(start_positions=start_pos)

# --- 3. Simulation Loop ---
for step in range(time_steps):
    commands = np.zeros((num_agents, 2))
    
    # Calculate control inputs for each agent
    for i in range(num_agents):
        current_pos = sim.states[i, 0:2] 
        
        # Control Logic: Move to waypoint, then to goal
        dist_to_waypoint = (waypoints[i] - current_pos)
        target = goal_pos[i] if dist_to_waypoint[0] < 0.1 else waypoints[i]
        
        error = target - current_pos
        distance = np.linalg.norm(error)
        
        if distance > 0.1:
            commands[i] = 2 * (error/distance)  # Move at speed 2 units/sec
        else:
            commands[i] = np.array([0.0, 0.0])
            
    # Delegate integration and state logging to the simulation class
    sim.update_states(commands)
    
    # Update live animation inside the loop
    vis.update_animation_step(
        current_states=sim.states,
        state_history=np.array(sim.state_history)
    )

# --- 4. Final Evaluation & Plotting ---
sim.finalize(
    visualizer=vis,
    scenario_type='aggregation', 
    target_points=goal_pos,
    log_filename="test_run_log.npz"
)