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
import yaml
import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def is_free_space(x, y, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=1.0):
    if x < margin or x > env_size - margin or y < margin or y > env_size - margin:
        return False
        
    map_center = env_size / 2.0
    
    if has_obstacle:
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

def preview_environment(env_size, targets, initial_positions, has_obstacle, wall_type, obs_x, obs_y, obs_radius, obs_shape, leader_ids, follower_ids, scenario):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, env_size)
    ax.set_ylim(0, env_size)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title(f"Coursework Environment Preview: {scenario.replace('_', ' ').title()}\n(Close window to accept or re-run)")

    map_center = env_size / 2.0
    wall_width = 0.03 * env_size
    if wall_type == 'vertical':
        ax.add_patch(patches.Rectangle((map_center - wall_width/2, 0), wall_width, map_center, color='gray', alpha=0.6))
    elif wall_type == 's_curve':
        w_thick = wall_width * 1.5
        ax.add_patch(patches.Rectangle((env_size*0.4 - w_thick/2, 0), w_thick, env_size*0.4, color='gray', alpha=0.6))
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

    if scenario == 'average_consensus':
        # Single point target for all agents
        ax.scatter(targets[0, 0], targets[0, 1], c='blue', marker='*', s=200, label='Global Target Point')
        ax.scatter(initial_positions[:, 0], initial_positions[:, 1], c='purple', marker='o', s=45, alpha=0.7, label='Initial Agent Spawns')
    else:
        # Leader Polygon and Follower Centroid
        if len(leader_ids) >= 2:
            leader_coords = targets[leader_ids]
            poly = patches.Polygon(leader_coords, fill=False, edgecolor='blue', linestyle='--', linewidth=1.5, label='Leader Target Polygon')
            ax.add_patch(poly)

        ax.scatter(targets[leader_ids, 0], targets[leader_ids, 1], c='blue', marker='^', s=120, label='Leader Targets')
        if len(follower_ids) > 0:
            ax.scatter(targets[follower_ids[0], 0], targets[follower_ids[0], 1], c='green', marker='X', s=90, label='Follower Target (Centroid)')
        ax.scatter(initial_positions[:, 0], initial_positions[:, 1], c='purple', marker='o', s=45, alpha=0.7, label='Initial Agent Spawns')

    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.0))
    plt.tight_layout()
    plt.show()

def generate_coursework_cs_params(scenario='average_consensus', num_consensus_agents=5, num_leaders=3, followers_per_leader=2, agent_radius=0.5, has_obstacle=False, wall_type='none'):
    """
    scenario options: 'average_consensus', 'leader_follower'
    """
    if scenario == 'average_consensus':
        total_agents = max(3, min(10, num_consensus_agents))
        num_leaders = total_agents  # Treated as peers internally to avoid NaN centroid errors in agent_node
        followers_per_leader = 0
        leader_indices = list(range(total_agents))
        follower_indices = []
    else:
        num_leaders = max(2, min(5, num_leaders))
        followers_per_leader = max(1, min(6, followers_per_leader))
        total_agents = num_leaders + (num_leaders * followers_per_leader)

    env_size = float(12.0 + (total_agents * 0.6))
    
    if has_obstacle:
        obs_radius = np.random.uniform(0.05 * env_size, 0.15 * env_size)
        obs_x = np.random.uniform(obs_radius + 1.0, env_size - obs_radius - 1.0)
        obs_y = np.random.uniform(obs_radius + 1.0, env_size - obs_radius - 1.0)
        obs_shape = np.random.choice(['circular', 'square', 'triangle'])
    else:
        obs_radius = 0.0
        obs_x, obs_y = env_size / 2.0, env_size / 2.0
        obs_shape = 'square'

    safe_dist = agent_radius * 2.5
    formation_bound = (safe_dist / math.sin(math.pi / max(3, num_leaders))) + safe_dist if scenario == 'leader_follower' else safe_dist * 2

    # Target Generation Loop
    targets = np.zeros((total_agents, 2))
    valid_formation_found = False
    
    while not valid_formation_found:
        center_x = np.random.uniform(formation_bound + 1.0, env_size - formation_bound - 1.0)
        center_y = np.random.uniform(formation_bound + 1.0, env_size - formation_bound - 1.0)
        
        if not is_free_space(center_x, center_y, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=1.0):
            continue

        if scenario == 'average_consensus':
            # All agents target the exact same central point
            for i in range(total_agents):
                targets[i] = [center_x, center_y]
            valid_formation_found = True
            
        else:
            # Leader-Follower Target Generation
            theta = np.random.uniform(0, 2.0 * math.pi)
            r_poly = safe_dist / math.sin(math.pi / num_leaders) if num_leaders > 2 else safe_dist
            
            temp_targets = []
            formation_collision = False
            
            # Leaders form the outer polygon
            for i in range(num_leaders):
                lead_angle = theta + (i * 2.0 * math.pi / num_leaders)
                lx = center_x + r_poly * math.cos(lead_angle)
                ly = center_y + r_poly * math.sin(lead_angle)
                temp_targets.append([lx, ly])
                
                if not is_free_space(lx, ly, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=0.5):
                    formation_collision = True
                    break

            if formation_collision:
                continue
                
            # Followers target the centroid (center_x, center_y)
            for i in range(num_leaders * followers_per_leader):
                temp_targets.append([center_x, center_y])
                
            targets = np.array(temp_targets)
            valid_formation_found = True

    # Random Initial Scatter (Collision-Free)
    initial_positions = []
    while len(initial_positions) < total_agents:
        px = np.random.uniform(1.0, env_size - 1.0)
        py = np.random.uniform(1.0, env_size - 1.0)
        if is_free_space(px, py, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=1.0):
            initial_positions.append([px, py])
    initial_positions = np.array(initial_positions)
    
    # ==========================================
    # BUG FIX: Leader/Follower Assignment Alignment
    # Ensure IDs match the target generation order
    # ==========================================
    if scenario == 'leader_follower':
        leader_indices = list(range(num_leaders))
        follower_indices = list(range(num_leaders, total_agents))
    
    # Generate Adjacency Matrices
    A_star = np.zeros((total_agents, total_agents), dtype=int)
    A_fully = np.ones((total_agents, total_agents), dtype=int)
    np.fill_diagonal(A_fully, 0)
    A_ham = np.zeros((total_agents, total_agents), dtype=int)
    
    if scenario == 'average_consensus':
        # Star Network (Agent 0 is hub)
        hub = 0
        for i in range(1, total_agents):
            A_star[hub, i] = 1
            A_star[i, hub] = 1
            
        # Hamiltonian Cycle (Spatial sort by initial positions relative to environment center)
        env_center = np.array([env_size/2.0, env_size/2.0])
        angles = np.arctan2(initial_positions[:, 1] - env_center[1], initial_positions[:, 0] - env_center[0])
        sorted_indices = np.argsort(angles)
        for i in range(total_agents):
            curr_node = sorted_indices[i]
            next_node = sorted_indices[(i + 1) % total_agents]
            A_ham[curr_node, next_node] = 1
            A_ham[next_node, curr_node] = 1
    else:
        # Star Network
        for i in range(num_leaders):
            A_star[leader_indices[i], leader_indices[(i+1)%num_leaders]] = 1
            A_star[leader_indices[(i+1)%num_leaders], leader_indices[i]] = 1
        for i, follower_idx in enumerate(follower_indices):
            assigned_leader = leader_indices[i // followers_per_leader]
            A_star[follower_idx, assigned_leader] = 1
            A_star[assigned_leader, follower_idx] = 1

        # Hamiltonian Cycle (Spatial sort by initial positions)
        env_center = np.array([env_size/2.0, env_size/2.0])
        angles = np.arctan2(initial_positions[:, 1] - env_center[1], initial_positions[:, 0] - env_center[0])
        sorted_indices = np.argsort(angles)
        for i in range(total_agents):
            curr_node = sorted_indices[i]
            next_node = sorted_indices[(i + 1) % total_agents]
            A_ham[curr_node, next_node] = 1
            A_ham[next_node, curr_node] = 1

    params = {
        'arena_params': {
            'num_agents': total_agents,
            'env_size_x': env_size,
            'env_size_y': env_size,
            'num_obstacles': 1 if has_obstacle else 0,
            'obstacle_pos': [float(obs_x), float(obs_y)],
            'obstacle_radius': float(obs_radius),
            'obstacle_shape': str(obs_shape),
            'wall_type': wall_type
        },
        'agents': {
            'leader_ids': leader_indices,
            'follower_ids': follower_indices,
            'safe_radius': float(agent_radius)
        },
        'initial_conditions': {
            'positions': initial_positions.tolist(),
            'targets': targets.tolist(),
            'adjacency_matrices': {
                'star_network': A_star.tolist(),
                'fully_connected': A_fully.tolist(),
                'hamiltonian': A_ham.tolist()
            }
        }
    }
    
    with open('coursework_cs_params.yml', 'w') as f:
        yaml.dump(params, f, default_flow_style=False)
        
    print(f"\n===========================================================")
    print(f" GENERATED COURSEWORK PARAMETERS: {scenario.upper()}")
    print(f"===========================================================")
    print(f" Total Agents: {total_agents}")
    if scenario == 'leader_follower':
        print(f" Leaders: {num_leaders} | Followers per Leader: {followers_per_leader}")
    print(f" Obstacle: {has_obstacle} ({obs_shape}) | Walls: {wall_type}")
    
    print(f"\n--- Adjacency Matrix: Star Network ---")
    print(A_star)
    print(f"\n--- Adjacency Matrix: Hamiltonian Cycle ---")
    print(A_ham)
    print(f"\n--- Adjacency Matrix: Fully Connected ---")
    print(A_fully)
    print(f"===========================================================\n")
    
    preview_environment(env_size, targets, initial_positions, has_obstacle, wall_type, obs_x, obs_y, obs_radius, obs_shape, leader_indices, follower_indices, scenario)

if __name__ == '__main__':
    # =====================================================================
    # STUDENT TASK: Environment Configuration
    # Uncomment exactly ONE of the function calls below to generate your 
    # coursework environment. 
    # =====================================================================

    # ---------------------------------------------------------------------
    # SCENARIO 1: Average Consensus (Peer-to-Peer)
    # Uncomment this block if you want to simulate the Average Consensus scenario.
    # 
    # Parameters:
    # - scenario: 'average_consensus' (Do not change)
    # - num_consensus_agents: Total agents in the swarm. Must be between 3 and 10.
    # - has_obstacle: True or False. Set to True to spawn a geometric obstacle.
    # - wall_type: Choose 'none', 'vertical', or 's_curve' for boundary walls.
    # ---------------------------------------------------------------------
    # generate_coursework_cs_params(
    #     scenario='average_consensus', 
    #     num_consensus_agents=10,  
    #     has_obstacle=False, 
    #     wall_type='none'
    # )
    
    # ---------------------------------------------------------------------
    # SCENARIO 2: Leader-Follower Formation
    # Uncomment this block if you want to simulate the Leader-Follower scenario.
    # 
    # Parameters:
    # - scenario: 'leader_follower' (Do not change)
    # - num_consensus_agents: (Ignored in this scenario)
    # - num_leaders: Number of leaders in the target polygon. Must be between 2 and 5.
    # - followers_per_leader: Followers tracking each leader. Must be between 1 and 6.
    # - has_obstacle: True or False. Set to True to spawn a geometric obstacle.
    # - wall_type: Choose 'none', 'vertical', or 's_curve' for boundary walls.
    # ---------------------------------------------------------------------
    generate_coursework_cs_params(
        scenario='leader_follower', 
        num_consensus_agents=1, 
        num_leaders=5, 
        followers_per_leader=1, 
        has_obstacle=False, 
        wall_type='none'
    )