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
import math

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

    def aggregation_potential_field(self, current_pos, neighbor_positions, k_att, k_rep, rep_dist):
        """
        Continuous physics-based aggregation using Artificial Potential Fields.
        
        Mathematical Logic:
        Agents interact via virtual forces similar to molecular dynamics (e.g., Lennard-Jones).
        For every neighbor 'j' at distance 'd' from the current agent 'i':
        - Attraction (d > rep_dist): A linear spring-like force pulls the swarm together.
          F_att = k_att * (pos_j - pos_i)
        - Repulsion (d <= rep_dist): An inversely proportional force prevents physical overlap.
          F_rep = -k_rep * (pos_j - pos_i) / d^2
          
        The final velocity is the linear superposition (vector sum) of all pairwise forces.
        """
        u = np.zeros(2)
        for pos_j in neighbor_positions:
            vector_to_neighbor = np.array(pos_j) - np.array(current_pos)
            dist = np.linalg.norm(vector_to_neighbor)
            
            if dist == 0:
                continue
                
            if dist > rep_dist:
                # Attraction (pull swarm together)
                u += k_att * vector_to_neighbor
            else:
                # Repulsion (prevent physical overlap)
                u -= k_rep * (vector_to_neighbor / (dist**2))
                
        return u

    def aggregation_beeclust(self, current_pos, current_state, timer, neighbor_positions, stop_threshold, base_stop_time, density_multiplier, dt):
        """
        Probabilistic bio-inspired aggregation (Finite State Machine).
        
        Algorithm Logic:
        Derived from the BEECLUST algorithm mimicking how honeybees cluster.
        Agents operate a decentralized 2-state machine: 'moving' and 'stopped'.
        
        1. Moving State: The agent performs a random walk. If it detects a peer 
           within the 'stop_threshold', a collision event occurs, and it transitions 
           to the 'stopped' state.
        2. Stopped State: The agent remains stationary for a specific duration. 
           This stop time is directly proportional to the local density of peers:
           Timer = base_stop_time + (local_density * density_multiplier)
           
        Result: High-density areas cause longer stopping times, creating a positive 
        feedback loop that naturally forms a single massive cluster over time.
        
        Returns: (velocity_vector, new_state, new_timer)
        """
        # Count neighbors within the stopping threshold
        local_density = 0
        for pos_j in neighbor_positions:
            dist = np.linalg.norm(np.array(pos_j) - np.array(current_pos))
            if 0 < dist < stop_threshold:
                local_density += 1

        if current_state == 'moving':
            if local_density > 0:
                # Collision with peer! Transition to stopped state.
                current_state = 'stopped'
                # Stop time scales with local density
                timer = base_stop_time + (local_density * density_multiplier)
                u = np.zeros(2)
            else:
                # Simple random walk (correlated)
                angle = np.random.uniform(0, 2 * np.pi)
                u = np.array([np.cos(angle), np.sin(angle)]) * 1.5
                
        elif current_state == 'stopped':
            u = np.zeros(2)
            timer -= dt
            if timer <= 0:
                current_state = 'moving'

        return u, current_state, timer

    # ==========================================
    # PART 3: FORMATION ALGORITHMS (Placeholders)
    # ==========================================
    def flocking_olfati_saber(self, current_pos, current_vel, neighbor_states, target_heading, k_cohesion, k_alignment, k_nav):
        """
        Leaderless Flocking based on the Olfati-Saber model.
        
        Mathematical Logic:
        The control input U is the sum of three terms:
        1. Gradient-based cohesion/separation: Sum of attractive/repulsive forces to neighbors.
           f_g = sum( phi(||p_j - p_i||) * n_ij )
        2. Velocity consensus (Alignment): Damping term matching neighbor velocities.
           f_d = sum( v_j - v_i )
        3. Navigational feedback: A weak pull toward a global flocking heading.
           f_gamma = c * (target_vel - v_i)
        """
        u = np.zeros(2)
        if not neighbor_states:
            return u
            
        for state in neighbor_states:
            pos_j, vel_j = state['pos'], state['vel']
            r_ij = np.array(pos_j) - np.array(current_pos)
            dist = np.linalg.norm(r_ij)
            
            if dist > 0:
                # 1. Cohesion/Separation (Simplified Alpha-Lattice)
                spring_force = k_cohesion * (dist - 2.0) # 2.0 is the desired spacing
                u += spring_force * (r_ij / dist)
                
                # 2. Alignment (Velocity Consensus)
                u += k_alignment * (np.array(vel_j) - np.array(current_vel))
                
        # 3. Navigational Heading
        nav_vector = np.array([math.sin(target_heading), math.cos(target_heading)])
        u += k_nav * (nav_vector - np.array(current_vel))
        
        return u

    def viscoelastic_formation(self, current_pos, current_vel, neighbor_states, target_pos, target_vel, is_leader, k, c, gamma, max_vel=0.1):
        """
        Heterogeneous Viscoelastic Formation Control.
        
        Mathematical Logic:
        Models interactions as physical springs and dampers to guarantee Lyapunov stability.
        - Neighbor Interaction: f_ij = k * (r_ij - l_ij) + c * v_ij
          where l_ij is the desired relative offset in the target formation.
        - Target Gravity (Leaders only): f_o = gamma * pos_error + (gamma * 0.5) * vel_error
        """
        u = np.zeros(2)
        
        # 1. Agent-to-Agent Viscoelastic Interaction
        for state in neighbor_states:
            pos_j, vel_j, l_ij = state['pos'], state['vel'], state['l_ij']
            
            r_ij = np.array(pos_j) - np.array(current_pos)
            v_ij = np.array(vel_j) - np.array(current_vel)
            
            # Position error (Spring) and Velocity error (Damper) relative to formation shape
            u += k * (r_ij - l_ij) + c * v_ij
            
        # 2. Global Target Gravity (Only applied if the agent is a Leader)
        if is_leader and target_pos is not None:
            pos_error = np.array(target_pos) - np.array(current_pos)
            vel_error = np.array(target_vel) - np.array(current_vel)
            u += gamma * pos_error #+ (gamma * 0.5) * vel_error
            
        # Cap maximum velocity magnitude
        magnitude = np.linalg.norm(u)
        if magnitude > max_vel:
            u = (u / magnitude) * max_vel
            
        return u
    
    def unicycle_mapping(self, u_x, u_y, current_theta, k_omega=2.0):
        """
        Maps a 2D Cartesian control vector into 3-DoF nonholonomic commands (v, omega).
        Follows the kinematic rule: x_dot = v*sin(theta), y_dot = v*cos(theta).
        """
        target_magnitude = np.linalg.norm([u_x, u_y])
        
        if target_magnitude < 0.001:
            return 0.0, 0.0
            
        # Due to x_dot = v*sin(theta) and y_dot = v*cos(theta), 
        # the angle is computed as atan2(u_x, u_y) relative to North.
        desired_heading = math.atan2(u_x, u_y)
        
        # Calculate shortest angular error
        heading_error = math.atan2(math.sin(desired_heading - current_theta), 
                                   math.cos(desired_heading - current_theta))
        
        # Linear velocity drops if the robot needs to make a sharp turn
        v = target_magnitude * math.cos(heading_error)
        
        # Prevent reversing; only drive forward
        v = max(0.0, v)
        v = min(v, 0.1)  # Cap at max speed of 0.1 m/s
        omega = k_omega * heading_error
        
        return v, omega
    # ==========================================
    # PART 4: Obstacle Avoidance (Static Geometric Obstacles)
    # ==========================================
    def obstacle_avoidance(self, current_pos, obs_pos, obs_radius, k_rep, safe_margin=1.5):
        """
        Calculates a repulsive vector away from a static geometric obstacle using 
        Khatib's Artificial Potential Field method.
        
        Mathematical Logic:
        Let 'd' be the distance from the agent to the obstacle center. 
        Let 'd0' be the influence boundary (obs_radius + safe_margin).
        If the agent enters the influence margin (d < d0), it experiences a repulsive 
        force F_rep derived from the negative gradient of a repulsive potential field.
        
        Magnitude: |F_rep| = k_rep * (1/d - 1/d0) * (1/d^2)
        Direction: A normalized unit vector pointing directly away from the obstacle.
        """
        u = np.zeros(2)
        vector_to_center = np.array(current_pos) - np.array(obs_pos)
        dist_to_center = np.linalg.norm(vector_to_center)
        
        # Calculate distance to the boundary, clamped to prevent div-by-zero crashes
        dist_to_surface = max(0.01, dist_to_center - obs_radius)
        
        # Only repel if inside the influence margin
        if dist_to_surface < safe_margin:
            direction = vector_to_center / dist_to_center
            # Khatib's repulsive magnitude using surface distance
            magnitude = k_rep * ((1.0 / dist_to_surface) - (1.0 / safe_margin)) * (1.0 / (dist_to_surface**2))
            u = direction * magnitude
            
        return u
    def wall_avoidance(self, current_pos, env_size, wall_type, k_rep, safe_margin=1.5):
        """
        Calculates a repulsive vector away from environment boundaries and internal walls.
        """
        u = np.zeros(2)
        x, y = current_pos[0], current_pos[1]
        
        # 1. Outer Environment Boundaries
        if x < safe_margin: u[0] += k_rep * (1.0/max(0.01, x) - 1.0/safe_margin) * (1.0/max(0.01, x)**2)
        if x > env_size - safe_margin: u[0] -= k_rep * (1.0/max(0.01, env_size - x) - 1.0/safe_margin) * (1.0/max(0.01, env_size - x)**2)
        if y < safe_margin: u[1] += k_rep * (1.0/max(0.01, y) - 1.0/safe_margin) * (1.0/max(0.01, y)**2)
        if y > env_size - safe_margin: u[1] -= k_rep * (1.0/max(0.01, env_size - y) - 1.0/safe_margin) * (1.0/max(0.01, env_size - y)**2)

        # 2. Internal Walls (e.g., Vertical Wall at center)
        map_center = env_size / 2.0
        if wall_type == 'vertical':
            # Wall is at x = map_center, spanning from y=0 to y=map_center
            if y < map_center + safe_margin:
                dist_to_wall = abs(x - map_center)
                if dist_to_wall < safe_margin:
                    direction = 1.0 if x > map_center else -1.0
                    u[0] += direction * k_rep * (1.0/max(0.01, dist_to_wall) - 1.0/safe_margin) * (1.0/max(0.01, dist_to_wall)**2)

        return u