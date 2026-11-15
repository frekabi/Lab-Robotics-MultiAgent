#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               coursework_form_init.py
Description:        Environment Initialisation Script for Swarm Flocking 
                    & Formation Control Coursework (Tasks 1 & 2).
                    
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
import sys

def preview_formation_environment(env_size, initial_positions, initial_headings, target_positions, leader_ids, scenario, target_angle_deg):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, env_size)
    ax.set_ylim(0, env_size)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title(f"Coursework 3: {scenario.replace('_', ' ').title()}\n(Please save this figure for your report; close window to continue)")

    u = np.sin(initial_headings)
    v = np.cos(initial_headings)
    ax.quiver(initial_positions[:, 0], initial_positions[:, 1], u, v, 
              color='purple', alpha=0.7, scale=25, headwidth=4, label='Initial Agent Poses')

    if scenario == 'leader_follower' and target_positions is not None:
        rotated_triangle = (3, 0, 90 - target_angle_deg)
        
        for i, pos in enumerate(target_positions):
            if i in leader_ids:
                ax.scatter(pos[0], pos[1], c='green', marker=rotated_triangle, s=120, label='Target (Leader)' if i==0 else "")
            else:
                ax.scatter(pos[0], pos[1], c='blue', marker=rotated_triangle, s=90, label='Target (Follower)' if i==len(leader_ids) else "")

    ax.legend(loc='upper right', bbox_to_anchor=(1.40, 1.0))
    plt.tight_layout()
    plt.show()

def generate_form_params(scenario='flocking', num_agents=15, num_leaders=1, target_angle_deg=30.0, 
                         neighbor_radius=8.0, max_neighbors=4):
    env_size = 20.0
    center = env_size / 2.0
    scatter_radius = env_size * 0.4 
    safe_dist = 2.0

    # =========================================================
    # VALIDATION: Check agent bounds and scenario rules
    # =========================================================
    if scenario == 'flocking':
        if not (10 <= num_agents <= 30):
            print(f"\n[WARNING] Flocking requires 10 to 30 agents. You requested {num_agents}.")
            sys.exit(1)
        num_leaders = 0
        leader_ids = []
        target_positions = None
        
    elif scenario == 'leader_follower':
        num_followers = num_agents - num_leaders
        if not (1 <= num_leaders <= 3):
            print(f"\n[WARNING] Leader-Follower requires 1-3 leaders. You requested {num_leaders}.")
            sys.exit(1)
        if not (5 * num_leaders <= num_followers <= 10 * num_leaders):
            print(f"\n[WARNING] Requires 5-10 followers per leader. You have {num_leaders} leaders and {num_followers} followers.")
            sys.exit(1)
            
        if not (15.0 <= target_angle_deg <= 60.0):
            print(f"\n[WARNING] Target angle {target_angle_deg} is out of bounds (15 to 60). Overriding to 30.0.")
            target_angle_deg = 30.0
            
        leader_ids = list(range(num_leaders))
        
        target_positions = []
        grid_dim = math.ceil(math.sqrt(num_agents))
        target_center = np.random.uniform(5.0, 15.0, size=2)
        
        angle_rad = math.radians(target_angle_deg)
        rot_matrix = np.array([[math.cos(angle_rad), -math.sin(angle_rad)], 
                               [math.sin(angle_rad),  math.cos(angle_rad)]])
                               
        for i in range(num_agents):
            row, col = divmod(i, grid_dim)
            local_pos = np.array([col * safe_dist, row * safe_dist])
            rotated_pos = np.dot(rot_matrix, local_pos)
            target_positions.append(target_center + rotated_pos)
        target_positions = np.array(target_positions)

    initial_positions = []
    initial_headings = []
    
    if scenario == 'leader_follower':
        # Shift the entire initial formation slightly away from the target
        global_shift = np.random.uniform(-4.0, 4.0, size=2)
        for i in range(num_agents):
            # Add small local scatter from their ideal slot
            local_noise = np.random.uniform(-1.5, 1.5, size=2)
            px, py = target_positions[i] + global_shift + local_noise
            
            # Keep orientation entirely random
            heading = np.random.uniform(0, 1.5 * math.pi)
            initial_positions.append([px, py])
            initial_headings.append(heading)
    else:
        # Original random scatter logic for leaderless flocking
        while len(initial_positions) < num_agents:
            r = np.random.uniform(0, scatter_radius)
            theta = np.random.uniform(0, 2 * math.pi)
            px, py = center + r * math.cos(theta), center + r * math.sin(theta)
            heading = np.random.uniform(0, 1.5 * math.pi) 
            
            initial_positions.append([px, py])
            initial_headings.append(heading)
        
    initial_positions = np.array(initial_positions)
    initial_headings = np.array(initial_headings)
    initial_states = np.column_stack((initial_positions, initial_headings))
    
    # ---------------------------------------------------------
    # GENERATE STATIC NETWORK GRAPHS
    # ---------------------------------------------------------
    # 1. Fully Connected
    A_full = np.ones((num_agents, num_agents), dtype=int)
    np.fill_diagonal(A_full, 0)
    
    # 2. Proximity Conditioned (Uses target shape for Formation, initial shape for Flocking)
    A_prox = np.zeros((num_agents, num_agents), dtype=int)
    reference_positions = target_positions if target_positions is not None else initial_positions
    
    for i in range(num_agents):
        distances = []
        for j in range(num_agents):
            if i != j:
                dist = np.linalg.norm(reference_positions[i] - reference_positions[j])
                distances.append((dist, j))
        
        # Filter by radius and sort closest first
        valid_neighbors = [j for dist, j in sorted(distances) if dist <= neighbor_radius]
        
        # Cap at max_neighbors
        for j in valid_neighbors[:max_neighbors]:
            A_prox[i, j] = 1
            
    # Enforce an undirected graph (symmetry) to satisfy Lyapunov stability requirements
    A_prox = np.maximum(A_prox, A_prox.T)

    params = {
        'scenario_type': scenario,
        'arena_params': {'num_agents': num_agents, 'env_size_x': env_size, 'env_size_y': env_size},
        'agents': {'leader_ids': leader_ids},
        'initial_conditions': {
            'states_3dof': initial_states.tolist(),
            'target_positions': target_positions.tolist() if target_positions is not None else [],
            'adjacency_matrix_full': A_full.tolist(),
            'adjacency_matrix_prox': A_prox.tolist()
        }
    }
    
    filename = 'coursework_form_params.yml'
    with open(filename, 'w') as f:
        yaml.dump(params, f, default_flow_style=False)
        
    # ---------------------------------------------------------
    # CONSOLE OUTPUT
    # ---------------------------------------------------------
    print(f"\n===========================================================")
    print(f" GENERATED FORMATION PARAMETERS")
    print(f" Saved to: {filename}")
    print(f"===========================================================")
    print(f" Scenario:     {scenario.replace('_', ' ').title()}")
    print(f" Total Agents: {num_agents} (Leaders: {num_leaders})")
    if scenario == 'leader_follower':
        print(f" Target Angle: {target_angle_deg}°")
    print(f" Proximity Graph Limits: Radius = {neighbor_radius}m | Max Neig = {max_neighbors}")
    print(f"===========================================================")
    print(f" Network Graph 1: Fully Connected")
    print(A_full)
    print(f"\n Network Graph 2: Proximity Conditioned")
    print(A_prox)
    print(f"===========================================================\n")
    print(f"[IMPORTANT] Please rename '{filename}' to <your_student_ID>_FormConfig_tskX.yml for your report.\n")
    
    preview_formation_environment(env_size, initial_positions, initial_headings, target_positions, leader_ids, scenario, target_angle_deg)


if __name__ == '__main__':
    # =====================================================================
    # STUDENT TASK: Environment Configuration
    # Step 1: Choose your scenario by uncommenting ONE of the lines below.
    # Step 2: Configure the parameters inside the corresponding block.
    # =====================================================================
    
    active_scenario_setting = 'flocking'
    # active_scenario_setting = 'leader_follower'

    if active_scenario_setting == 'flocking':
        # -----------------------------------------------------------------
        # TASK 1: LEADERLESS FLOCKING
        # -----------------------------------------------------------------
        num_agents_setting = 15                 # Range: 10 to 30
        neighbor_radius_setting = 6.0                  
        max_neighbors_setting = 3               # Limits: 2 to 4
        
        generate_form_params(
            scenario='flocking',
            num_agents=num_agents_setting,
            neighbor_radius=neighbor_radius_setting,                  
            max_neighbors=max_neighbors_setting
        )
        
    elif active_scenario_setting == 'leader_follower':
        # -----------------------------------------------------------------
        # TASK 2: VISCOELASTIC LEADER-FOLLOWER FORMATION
        # -----------------------------------------------------------------
        num_agents_setting = 14                 # Ensure 5-10 followers per leader
        num_leaders_setting = 2                 # Range: 1 to 3
        target_angle_deg_setting = 30.0         # Range: 15.0 to 60.0
        neighbor_radius_setting = 8.0                  
        max_neighbors_setting = 4               # Limits: 2 to 4
        
        generate_form_params(
            scenario='leader_follower',
            num_agents=num_agents_setting,      
            num_leaders=num_leaders_setting,
            target_angle_deg=target_angle_deg_setting,
            neighbor_radius=neighbor_radius_setting,                  
            max_neighbors=max_neighbors_setting
        )