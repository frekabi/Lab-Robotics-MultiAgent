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

class CoordinationAlgorithm:
    def __init__(self, dt=0.1):
        self.dt = dt
        
        # INTENTIONALLY POOR DEFAULTS - Students must tune these
        self.consensus_gain = 1.5      # Too high: causes oscillation
        self.leader_gain = 0.0         # Zeroed: followers will ignore leaders
        self.safe_distance = 0.1       # Too small: causes collisions
        self.nav_gain = 0.0            # Zeroed: leaders will not move to targets

    # ==========================================
    # PART 1: CONSENSUS ALGORITHMS
    # ==========================================
    def consensus_average(self, agent_id, current_pos, neighbor_positions, adjacency_row):
        """
        Classic Average Consensus (Linear Rendezvous).
        Drives the agent to the geometric center of its neighbors.
        """
        u = np.zeros(2)
        for j, pos_j in enumerate(neighbor_positions):
            if adjacency_row[j] > 0:
                # u_i = SUM(A_ij * (x_j - x_i))
                u += adjacency_row[j] * (np.array(pos_j) - np.array(current_pos))
                
        return self.consensus_gain * u

    def consensus_leader_follower(self, agent_id, current_pos, neighbor_positions, adjacency_row, is_leader=False, target_pos=None, leader_pos=None, relative_target=None):
        """
        Leader-Follower Consensus.
        Leaders navigate to absolute target coordinates using nav_gain.
        Followers maintain a specific relative vector to their leader using leader_gain.
        """
        u = np.zeros(2)
        
        # 1. Peer-to-peer consensus on absolute state
        for j, pos_j in enumerate(neighbor_positions):
            if adjacency_row[j] > 0:
                if is_leader:
                    u += adjacency_row[j] * (np.array(pos_j)  - (np.array(current_pos) - np.array(target_pos)))
                else:
                    u += adjacency_row[j] * (np.array(pos_j) - np.array(current_pos))
        u *= self.consensus_gain
        
        # 2. Navigation / Tracking Term
        if is_leader and target_pos is not None:
            # Leaders are attracted to their global target destination
            nav_error = np.array(target_pos) - np.array(current_pos)
            u += self.nav_gain * nav_error
            
        elif not is_leader and leader_pos is not None and relative_target is not None:
            # Followers track their assigned leader offset by the desired relative vector
            error_to_leader = np.array(leader_pos) - np.array(current_pos)
            tracking_error = error_to_leader - np.array(relative_target)
            u += self.leader_gain * tracking_error
            
        return u

    # ==========================================
    # PART 2: AGGREGATION ALGORITHMS (Placeholders)
    # ==========================================
    def aggregation_potential_field(self, agent_id, current_pos, neighbor_positions, obstacles):
        """Placeholder for Artificial Potential Fields (Attractive/Repulsive)."""
        pass

    def aggregation_behavioral(self, agent_id, current_pos, neighbor_positions):
        """Placeholder for Reynolds' Boids (Cohesion, Separation, Alignment)."""
        pass

    # ==========================================
    # PART 3: FORMATION ALGORITHMS (Placeholders)
    # ==========================================
    def formation_distance_based(self, agent_id, current_pos, neighbor_positions, desired_distances):
        """Placeholder for rigid distance-based formation control."""
        pass

    def formation_bearing_based(self, agent_id, current_pos, neighbor_positions, desired_bearings):
        """Placeholder for vision/bearing-based formation control."""
        pass