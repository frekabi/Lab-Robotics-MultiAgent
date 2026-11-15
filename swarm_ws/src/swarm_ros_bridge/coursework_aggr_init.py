#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               coursework_aggr_init.py
Description:        Environment Initialisation Script for Swarm Aggregation
                    & Obstacle Avoidance Coursework (Task 1).
                    
Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      Multi-Agent Systems
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import numpy as np
import yaml
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import sys

def is_free_space(x, y, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=1.0):
    if x < margin or x > env_size - margin or y < margin or y > env_size - margin:
        return False
        
    map_center = env_size / 2.0
    
    if has_obstacle:
        # Bounding box check for obstacle clearance
        if abs(x - obs_x) < (obs_radius + margin) and abs(y - obs_y) < (obs_radius + margin):
            return False
            
    if wall_type == 'vertical':
        if abs(x - map_center) < margin and y < map_center + margin:
            return False
            
    if wall_type == 's_curve':
        stem1 = (abs(x - env_size * 0.4) < margin) and (y < env_size * 0.4 + margin)
        arm1  = (abs(y - env_size * 0.4) < margin) and (env_size * 0.4 - margin < x < env_size * 0.6 + margin)
        if stem1 or arm1:
            return False
            
        stem2 = (abs(x - env_size * 0.6) < margin) and (y > env_size * 0.6 - margin)
        arm2  = (abs(y - env_size * 0.6) < margin) and (env_size * 0.4 - margin < x < env_size * 0.6 + margin)
        if stem2 or arm2:
            return False
            
    return True

def preview_environment(env_size, initial_positions, has_obstacle, wall_type, obs_x, obs_y, obs_radius, obs_shape):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, env_size)
    ax.set_ylim(0, env_size)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title("Coursework Aggregation Environment Preview\n(Please save this figure for your report; close window to continue)")

    map_center = env_size / 2.0
    wall_width = 0.03 * env_size
    if wall_type == 'vertical':
        ax.add_patch(patches.Rectangle((map_center - wall_width/2, 0), wall_width, map_center, color='gray', alpha=0.6, label='Wall'))
    elif wall_type == 's_curve':
        w_thick = wall_width * 1.5
        ax.add_patch(patches.Rectangle((env_size*0.4 - w_thick/2, 0), w_thick, env_size*0.4, color='gray', alpha=0.6, label='Wall'))
        ax.add_patch(patches.Rectangle((env_size*0.4 - w_thick/2, env_size*0.4 - w_thick/2), env_size*0.2 + w_thick, w_thick, color='gray', alpha=0.6))
        ax.add_patch(patches.Rectangle((env_size*0.6 - w_thick/2, env_size*0.6), w_thick, env_size*0.4, color='gray', alpha=0.6))
        ax.add_patch(patches.Rectangle((env_size*0.4 - w_thick/2, env_size*0.6 - w_thick/2), env_size*0.2 + w_thick, w_thick, color='gray', alpha=0.6))

    if has_obstacle:
        if obs_shape == 'circular':
            ax.add_patch(patches.Circle((obs_x, obs_y), obs_radius, color='red', alpha=0.5, label='Obstacle'))
        elif obs_shape == 'square':
            ax.add_patch(patches.Rectangle((obs_x - obs_radius, obs_y - obs_radius), obs_radius*2, obs_radius*2, color='red', alpha=0.5, label='Obstacle'))
        elif obs_shape == 'triangle':
            polygon = patches.Polygon([[obs_x - obs_radius, obs_y - obs_radius],
                                       [obs_x + obs_radius, obs_y - obs_radius],
                                       [obs_x, obs_y + obs_radius]], color='red', alpha=0.5, label='Obstacle')
            ax.add_patch(polygon)

    ax.scatter(initial_positions[:, 0], initial_positions[:, 1], c='purple', marker='o', s=45, alpha=0.7, label='Initial Agent Spawns')

    ax.legend(loc='upper right', bbox_to_anchor=(1.40, 1.0))
    plt.tight_layout()
    plt.show()

def generate_aggr_params(num_agents=15, has_obstacle=True, wall_type='vertical', obs_shape='circular', num_obstacles=1, obs_size=1.8, obs_pos=None):
    # =========================================================
    # VALIDATION: Check agent bounds and obstacle rules
    # =========================================================
    if not (8 <= num_agents <= 20):
        print(f"\n[WARNING] You requested {num_agents} agents.")
        print("For optimal coursework evaluation, please select a number between 8 and 20.")
        sys.exit(1)

    env_size = 18.0  # Fixed larger environment for foraging
    
    if has_obstacle:
        if num_obstacles > 1:
            print(f"\n[WARNING] The standard coursework agent node only supports 1 obstacle.")
            print(f"Overriding num_obstacles from {num_obstacles} to 1.")
            num_obstacles = 1
            
        if not (1.0 <= obs_size <= 3.5):
            print(f"\n[WARNING] Obstacle size {obs_size} is out of bounds (1.0 to 3.5).")
            print("Overriding to default size 1.8 to prevent blocking the environment.")
            obs_size = 1.8
            
        valid_shapes = ['circular', 'square', 'triangle']
        if obs_shape not in valid_shapes:
            print(f"\n[WARNING] Invalid shape '{obs_shape}'. Must be one of {valid_shapes}.")
            print("Overriding to 'circular'.")
            obs_shape = 'circular'
            
        obs_radius = float(obs_size)
        
        safe_margin = obs_radius + 1.0
        if obs_pos is not None and len(obs_pos) == 2:
            obs_x = max(safe_margin, min(env_size - safe_margin, float(obs_pos[0])))
            obs_y = max(safe_margin, min(env_size - safe_margin, float(obs_pos[1])))
        else:
            obs_x, obs_y = env_size / 2.0, env_size / 2.0
    else:
        num_obstacles = 0
        obs_radius = 0.0
        obs_x, obs_y = env_size / 2.0, env_size / 2.0
        obs_shape = 'none'

    # Random Initial Scatter (Collision-Free, Highly Dispersed)
    initial_positions = []
    while len(initial_positions) < num_agents:
        px = np.random.uniform(1.0, env_size - 1.0)
        py = np.random.uniform(1.0, env_size - 1.0)
        if is_free_space(px, py, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=1.5):
            initial_positions.append([px, py])
    initial_positions = np.array(initial_positions)
    
    # Fully Connected Network (Required for decentralized peer sensing)
    A_fully = np.ones((num_agents, num_agents), dtype=int)
    np.fill_diagonal(A_fully, 0)

    params = {
        'arena_params': {
            'num_agents': num_agents,
            'env_size_x': env_size,
            'env_size_y': env_size,
            'num_obstacles': num_obstacles,
            'obstacle_pos': [float(obs_x), float(obs_y)],
            'obstacle_radius': float(obs_radius),
            'obstacle_shape': str(obs_shape),
            'wall_type': wall_type
        },
        'initial_conditions': {
            'positions': initial_positions.tolist(),
            'adjacency_matrix': A_fully.tolist()
        }
    }
    
    filename = 'coursework_aggr_params.yml'
    with open(filename, 'w') as f:
        yaml.dump(params, f, default_flow_style=False)
        
    print(f"\n===========================================================")
    print(f" GENERATED AGGREGATION PARAMETERS")
    print(f" Saved to: {filename}")
    print(f"===========================================================")
    print(f" Total Agents: {num_agents}")
    print(f" Obstacle: {has_obstacle} | Shape: {obs_shape} | Size: {obs_size}")
    print(f" Position: [{obs_x:.1f}, {obs_y:.1f}]")
    print(f" Walls: {wall_type}")
    print(f"===========================================================\n")
    
    preview_environment(env_size, initial_positions, has_obstacle, wall_type, obs_x, obs_y, obs_radius, obs_shape)

if __name__ == '__main__':
    # =====================================================================
    # STUDENT TASK 1: Environment Configuration
    # Modify the parameters below to set up your aggregation experiment.
    # =====================================================================

    # 1. Choose number of agents (Must be between 8 and 20)
    num_agents_setting = 15

    # 2. Choose boundary wall configuration
    # Options: 'none', 'vertical', 's_curve'
    wall_type_setting = 'vertical'

    # 3. Choose whether the environment contains a central obstacle
    has_obs = True
    
    # 4. Configure obstacle properties (Only applies if has_obs = True)
    if has_obs:
        obs_shape_setting = 'square'    # Options: 'circular', 'square', 'triangle'
        obs_number_setting = 1          # Keep at 1 for standard coursework compatibility
        obs_size_setting = 1.2          # Half-width/Radius (must be between 1.0 and 3.5)
        obs_pos_setting = [5.0, 9.0]    # [x, y] coordinates in the 18x18 arena
    else:
        obs_shape_setting = 'none'
        obs_number_setting = 0
        obs_size_setting = 0.0
        obs_pos_setting = None

    # 5. Generate configuration file and preview environment
    generate_aggr_params(
        num_agents=num_agents_setting, 
        has_obstacle=has_obs, 
        wall_type=wall_type_setting,
        obs_shape=obs_shape_setting,
        num_obstacles=obs_number_setting,
        obs_size=obs_size_setting,
        obs_pos=obs_pos_setting
    )