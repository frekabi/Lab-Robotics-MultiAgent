#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               coordination_lib.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/coordination_lib.py
Description:        Library of coordination algorithms containing all controller
                    logic for consensus, aggregation, flocking, formation
                    control, obstacle avoidance, and collective performance
                    metrics (COMP4241 Labs & Coursework).

                    Backward Compatibility Note:
                      All original coursework method signatures and default
                      behaviours are preserved verbatim so existing Lab 1,
                      Lab 2, and coursework nodes run without modification.
                      Additional optional keyword arguments and Lab 3 helper
                      methods (`first_order_formation`,
                      `compute_viscoelastic_stability_bound`,
                      `compute_swarm_metrics`) extend Part 3 for Lab 3
                      performance analysis and sensitivity studies.

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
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
                    u += adjacency_row[j] * (np.array(pos_j) - (np.array(current_pos) - np.array(target_pos)))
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
    # PART 2: AGGREGATION ALGORITHMS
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
    # PART 3: FORMATION & FLOCKING ALGORITHMS
    # ==========================================
    def flocking_olfati_saber(
        self,
        current_pos,
        current_vel,
        neighbor_states,
        target_heading,
        k_cohesion,
        k_alignment,
        k_nav,
        desired_spacing=2.0,
        max_vel=None,
        return_raw_force=False,
    ):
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

        Optional Lab 3 parameters (backward-compatible defaults):
          - desired_spacing (float): Equilibrium inter-agent spacing (default: 2.0 m).
          - max_vel (float | None): Optional speed cap on returned control vector.
          - return_raw_force (bool): If True, returns `(u, raw_force)` for control-effort logging.
        """
        cur_pos = np.asarray(current_pos, dtype=float)
        cur_vel = np.asarray(current_vel, dtype=float)
        u = np.zeros(2, dtype=float)

        for state in neighbor_states:
            pos_j = np.asarray(state['pos'], dtype=float)
            vel_j = np.asarray(state['vel'], dtype=float)
            r_ij = pos_j - cur_pos
            dist = float(np.linalg.norm(r_ij))

            if dist > 1e-6:
                # 1. Cohesion/Separation (Simplified Alpha-Lattice)
                spring_force = k_cohesion * (dist - desired_spacing)
                u += spring_force * (r_ij / dist)

                # 2. Alignment (Velocity Consensus)
                u += k_alignment * (vel_j - cur_vel)

        # 3. Navigational Heading (applied even for isolated agents in disconnected graphs)
        nav_vector = np.array([math.sin(target_heading), math.cos(target_heading)], dtype=float)
        u += k_nav * (nav_vector - cur_vel)

        raw_force = u.copy()
        if max_vel is not None:
            magnitude = float(np.linalg.norm(u))
            if magnitude > max_vel:
                u = (u / magnitude) * max_vel

        if return_raw_force:
            return u, raw_force
        return u

    def viscoelastic_formation(
        self,
        current_pos,
        current_vel,
        neighbor_states,
        target_pos,
        target_vel,
        is_leader,
        k,
        c,
        gamma,
        max_vel=0.1,
        gamma_c=0.0,
        return_raw_force=False,
    ):
        """
        Heterogeneous Viscoelastic Formation Control (Lecture 4, 2nd-order model).

        Mathematical Logic:
        Models interactions as physical springs and dampers to guarantee Lyapunov stability.
        - Neighbor Interaction: f_ij = k * (r_ij - l_ij) + c * v_ij
          where l_ij = p_j* - p_i* is the desired relative offset in the target formation.
        - Target Gravity (Leaders only):
          f_0 = gamma * (p_i* - p_i) + gamma_c * (v_i* - v_i)

        Optional Lab 3 parameters (backward-compatible defaults):
          - gamma_c (float): Leader velocity damping gain (default: 0.0 matches coursework;
            e.g. `gamma * 0.5` enables full Lecture 4 leader damping).
          - return_raw_force (bool): If True, returns `(u_capped, u_raw)` so Lab 3 can
            record uncapped control effort F_T = sum(||F_i||).
        """
        cur_pos = np.asarray(current_pos, dtype=float)
        cur_vel = np.asarray(current_vel, dtype=float)
        u = np.zeros(2, dtype=float)

        # 1. Agent-to-Agent Viscoelastic Interaction
        for state in neighbor_states:
            pos_j = np.asarray(state['pos'], dtype=float)
            vel_j = np.asarray(state['vel'], dtype=float)
            l_ij = np.asarray(state['l_ij'], dtype=float)

            r_ij = pos_j - cur_pos
            v_ij = vel_j - cur_vel

            # Position error (Spring) and Velocity error (Damper) relative to formation shape
            u += k * (r_ij - l_ij) + c * v_ij

        # 2. Global Target Gravity (Only applied if the agent is a Leader)
        if is_leader and target_pos is not None:
            pos_error = np.asarray(target_pos, dtype=float) - cur_pos
            t_vel = np.zeros(2, dtype=float) if target_vel is None else np.asarray(target_vel, dtype=float)
            vel_error = t_vel - cur_vel
            u += gamma * pos_error + gamma_c * vel_error

        raw_force = u.copy()

        # Cap maximum velocity magnitude
        magnitude = float(np.linalg.norm(u))
        if max_vel is not None and magnitude > max_vel:
            u = (u / magnitude) * max_vel

        if return_raw_force:
            return u, raw_force
        return u

    def first_order_formation(
        self,
        current_pos,
        neighbor_states,
        target_pos=None,
        is_leader=False,
        epsilon=0.20,
        gamma_k=0.16,
        max_vel=0.1,
        return_raw_force=False,
    ):
        """
        First-Order Offset Formation Control (Lecture 4 baseline for Lab 3 comparison).

        Mathematical Logic:
          u_i = epsilon * sum_{j in N_i} (p_j - p_i - l_ij) + gamma_k * (p_i* - p_i) [leaders]

        Enables direct Lab 3 comparison against Undamped (c=0) and Viscoelastic (c>0)
        formation controllers using the same neighbor_states dictionary format.
        """
        cur_pos = np.asarray(current_pos, dtype=float)
        u = np.zeros(2, dtype=float)

        for state in neighbor_states:
            pos_j = np.asarray(state['pos'], dtype=float)
            l_ij = np.asarray(state['l_ij'], dtype=float)
            u += epsilon * ((pos_j - cur_pos) - l_ij)

        if is_leader and target_pos is not None:
            u += gamma_k * (np.asarray(target_pos, dtype=float) - cur_pos)

        raw_force = u.copy()
        magnitude = float(np.linalg.norm(u))
        if max_vel is not None and magnitude > max_vel:
            u = (u / magnitude) * max_vel

        if return_raw_force:
            return u, raw_force
        return u

    def unicycle_mapping(self, u_x, u_y, current_theta, k_omega=2.0, max_speed=0.1, max_omega=None):
        """
        Maps a 2D Cartesian control vector into 3-DoF nonholonomic commands (v, omega).
        Follows the kinematic rule: x_dot = v*sin(theta), y_dot = v*cos(theta).

        Optional Lab 3 parameters (backward-compatible defaults):
          - max_speed (float): Linear velocity cap in m/s (default: 0.1 m/s).
          - max_omega (float | None): Optional angular velocity cap in rad/s.
        """
        target_magnitude = float(np.linalg.norm([u_x, u_y]))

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
        v = min(v, max_speed)
        omega = k_omega * heading_error
        if max_omega is not None:
            omega = max(-max_omega, min(max_omega, omega))

        return v, omega

    @staticmethod
    def compute_viscoelastic_stability_bound(adjacency_matrix, gamma_max=0.16):
        """
        Lecture 4 stability bound helper for viscoelastic formation gain tuning:
            k_max < (1 - gamma_max) / (2 * d_max)
        Returns a dictionary with d_max, algebraic connectivity lambda_2, and k_max.
        """
        A = (np.asarray(adjacency_matrix, dtype=float) > 0).astype(float)
        n = int(A.shape[0])
        np.fill_diagonal(A, 0.0)
        A = np.maximum(A, A.T)
        degrees = np.sum(A, axis=1)
        d_max = int(np.max(degrees)) if n > 0 else 0
        L = np.diag(degrees) - A
        eigvals = np.linalg.eigvalsh(L) if n > 0 else np.array([0.0])
        lambda_2 = float(max(0.0, eigvals[1])) if n >= 2 else 0.0
        k_max = float((1.0 - gamma_max) / (2.0 * d_max)) if (d_max > 0 and gamma_max < 1.0) else None
        return {
            "d_max": d_max,
            "fiedler_lambda2": round(lambda_2, 4),
            "is_connected": bool(lambda_2 > 1e-6),
            "gamma_max": float(gamma_max),
            "k_max": round(k_max, 4) if k_max is not None else None,
        }

    @staticmethod
    def compute_swarm_metrics(positions, headings, forces=None, target_positions=None, adjacency_matrix=None):
        """
        Compute Lecture 4 & Coursework collective performance metrics at a timestep:
          - alignment (psi in [0, 1])      : (1/N) * ||sum_i [sin(theta_i), cos(theta_i)]||
          - cohesiveness (D >= 0)          : sigma_c / mu_c (coefficient of variation of radii)
          - mean_radius (mu_c, m)          : average distance from swarm centroid p_c
          - total_force (F_T >= 0)         : sum_i ||F_i|| (if `forces` provided)
          - min_inter_agent_dist (m)       : minimum pairwise separation across all agents
          - formation_pos_error (m)        : mean ||p_i - p_i*|| (if `target_positions` provided)
          - formation_shape_error (m)      : mean ||(p_j - p_i) - (p_j* - p_i*)|| over edges
        """
        pos = np.asarray(positions, dtype=float)
        theta = np.asarray(headings, dtype=float)
        n = int(pos.shape[0])
        if n == 0:
            return {
                "alignment": 0.0,
                "cohesiveness": 0.0,
                "mean_radius": 0.0,
                "total_force": 0.0,
                "min_inter_agent_dist": 0.0,
                "formation_pos_error": None,
                "formation_shape_error": None,
            }

        # 1. Degree of Alignment (psi)
        unit_vecs = np.column_stack((np.sin(theta), np.cos(theta)))
        alignment = float(np.linalg.norm(np.sum(unit_vecs, axis=0)) / n)

        # 2. Cohesiveness (D = sigma_c / mu_c)
        centroid = np.mean(pos, axis=0)
        radii = np.linalg.norm(pos - centroid, axis=1)
        mu_c = float(np.mean(radii))
        sigma_c = float(np.std(radii, ddof=1)) if n > 1 else 0.0
        cohesiveness = float(sigma_c / mu_c) if mu_c > 1e-9 else 0.0

        # 3. Minimum Inter-Agent Distance (Collision Margin)
        if n > 1:
            diff = pos[:, None, :] - pos[None, :, :]
            dist_mat = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dist_mat, np.inf)
            min_dist = float(np.min(dist_mat))
        else:
            min_dist = 0.0

        # 4. Total Force / Control Effort (F_T)
        total_force = None
        if forces is not None:
            f_arr = np.asarray(forces, dtype=float)
            total_force = float(np.sum(np.linalg.norm(f_arr, axis=1)))

        # 5. Formation Tracking & Shape Errors (Leader-Follower)
        form_pos_err = None
        form_shape_err = None
        if target_positions is not None and len(target_positions) == n:
            tgt = np.asarray(target_positions, dtype=float)
            form_pos_err = float(np.mean(np.linalg.norm(pos - tgt, axis=1)))

            if adjacency_matrix is not None:
                A = np.asarray(adjacency_matrix, dtype=float)
                edge_errs = []
                for i in range(n):
                    for j in range(i + 1, n):
                        if A[i, j] > 0 or A[j, i] > 0:
                            r_ij = pos[j] - pos[i]
                            l_ij = tgt[j] - tgt[i]
                            edge_errs.append(float(np.linalg.norm(r_ij - l_ij)))
                form_shape_err = float(np.mean(edge_errs)) if edge_errs else 0.0

        return {
            "alignment":             round(alignment, 4),
            "cohesiveness":          round(cohesiveness, 4),
            "mean_radius":           round(mu_c, 4),
            "total_force":           round(total_force, 4) if total_force is not None else None,
            "min_inter_agent_dist":  round(min_dist, 4),
            "formation_pos_error":   round(form_pos_err, 4) if form_pos_err is not None else None,
            "formation_shape_error": round(form_shape_err, 4) if form_shape_err is not None else None,
        }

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
        if x < safe_margin:
            u[0] += k_rep * (1.0 / max(0.01, x) - 1.0 / safe_margin) * (1.0 / max(0.01, x)**2)
        if x > env_size - safe_margin:
            u[0] -= k_rep * (1.0 / max(0.01, env_size - x) - 1.0 / safe_margin) * (1.0 / max(0.01, env_size - x)**2)
        if y < safe_margin:
            u[1] += k_rep * (1.0 / max(0.01, y) - 1.0 / safe_margin) * (1.0 / max(0.01, y)**2)
        if y > env_size - safe_margin:
            u[1] -= k_rep * (1.0 / max(0.01, env_size - y) - 1.0 / safe_margin) * (1.0 / max(0.01, env_size - y)**2)

        # 2. Internal Walls (e.g., Vertical Wall at center)
        map_center = env_size / 2.0
        if wall_type == 'vertical':
            # Wall is at x = map_center, spanning from y=0 to y=map_center
            if y < map_center + safe_margin:
                dist_to_wall = abs(x - map_center)
                if dist_to_wall < safe_margin:
                    direction = 1.0 if x > map_center else -1.0
                    u[0] += direction * k_rep * (1.0 / max(0.01, dist_to_wall) - 1.0 / safe_margin) * (1.0 / max(0.01, dist_to_wall)**2)

        return u
