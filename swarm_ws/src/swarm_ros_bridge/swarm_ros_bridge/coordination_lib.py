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
    @staticmethod
    def evaluate_cue_field(positions, cue_cfg):
        """
        Evaluate the Lecture 7 bimodal Gaussian scalar cue field I(p) in [0, 1]
        for a single 2-D point or an (N, 2) array of agent positions.
        """
        pts = np.atleast_2d(np.asarray(positions, dtype=float))
        if not cue_cfg or not cue_cfg.get("enabled", False):
            return np.zeros(pts.shape[0], dtype=float)
        g = cue_cfg["global_peak"]
        l = cue_cfg["local_peak"]
        cg = np.asarray(g["center"], dtype=float)
        cl = np.asarray(l["center"], dtype=float)
        dg2 = np.sum((pts - cg) ** 2, axis=1)
        dl2 = np.sum((pts - cl) ** 2, axis=1)
        val = (
            float(g["intensity"]) * np.exp(-dg2 / (2.0 * float(g["sigma"]) ** 2))
            + float(l["intensity"]) * np.exp(-dl2 / (2.0 * float(l["sigma"]) ** 2))
        )
        return np.clip(val, 0.0, 1.0)

    @staticmethod
    def beeclust_hill_wait_time(intensity, tau_max=40.0, k_half=0.60, hill_n=3.0):
        """Lecture 7 BEECLUST Hill waiting-time law: tau(I) = tau_max * I^n / (I^n + K^n)."""
        val = max(0.0, float(intensity))
        if val <= 0.0:
            return 0.0
        num = val ** float(hill_n)
        den = num + (float(k_half) ** float(hill_n))
        return float(tau_max) * (num / den) if den > 1e-12 else 0.0

    @staticmethod
    def compute_aggregation_metrics(
        positions,
        cluster_radius=2.5,
        cue_cfg=None,
        has_obstacle=False,
        obs_pos=None,
        obs_radius=0.0,
        fsm_states=None,
        speeds=None,
        stagnation_speed=0.08,
    ):
        """
        Compute Lab 4 & Lecture 7 collective aggregation metrics at one timestep:
          - dispersion (m)          : D(t) = (1/N) * sum ||p_i - p_bar||
          - mean_pairwise_dist (m)  : average inter-agent distance
          - min_inter_agent_dist (m): minimum pairwise separation (safety)
          - cluster_count           : connected components with >= 2 agents within cluster_radius
          - largest_cluster_frac    : fraction of swarm in the largest connected cluster
          - stopped_frac            : fraction in WAIT state (BEECLUST) or below stagnation_speed (APF)
          - min_obs_clearance (m)   : minimum distance to obstacle surface (if obstacle enabled)
          - global_peak_frac        : A_global(t) within R_G of c_G (if cue enabled)
          - local_peak_frac         : A_local(t) within R_L of c_L (if cue enabled)
          - selectivity             : S(t) = A_global(t) - A_local(t) (if cue enabled)
        """
        pos = np.asarray(positions, dtype=float)
        n = int(pos.shape[0])
        if n == 0:
            return {
                "dispersion": 0.0,
                "mean_pairwise_dist": 0.0,
                "min_inter_agent_dist": 0.0,
                "cluster_count": 0,
                "largest_cluster_frac": 0.0,
                "stopped_frac": 0.0,
                "min_obs_clearance": None,
                "global_peak_frac": None,
                "local_peak_frac": None,
                "selectivity": None,
            }

        centroid = np.mean(pos, axis=0)
        radii = np.linalg.norm(pos - centroid, axis=1)
        dispersion = float(np.mean(radii))

        if n > 1:
            diff = pos[:, None, :] - pos[None, :, :]
            dmat = np.linalg.norm(diff, axis=2)
            mean_dist = float(np.sum(dmat) / (n * (n - 1)))
            dmat_no_diag = dmat.copy()
            np.fill_diagonal(dmat_no_diag, np.inf)
            min_dist = float(np.min(dmat_no_diag))
        else:
            dmat = np.zeros((1, 1), dtype=float)
            mean_dist = 0.0
            min_dist = 0.0

        # BFS connected components within cluster_radius
        visited = [False] * n
        comp_sizes = []
        for s in range(n):
            if visited[s]:
                continue
            queue = [s]
            visited[s] = True
            cnt = 0
            while queue:
                u = queue.pop(0)
                cnt += 1
                for v in range(n):
                    if not visited[v] and dmat[u, v] <= float(cluster_radius):
                        visited[v] = True
                        queue.append(v)
            comp_sizes.append(cnt)
        largest_cluster_frac = float(max(comp_sizes) / n)
        cluster_count = int(sum(1 for sz in comp_sizes if sz >= 2))

        if fsm_states is not None and len(fsm_states) == n:
            stopped_frac = float(np.mean(np.asarray(fsm_states, dtype=int) == 2))
        elif speeds is not None and len(speeds) == n:
            stopped_frac = float(np.mean(np.asarray(speeds, dtype=float) < float(stagnation_speed)))
        else:
            stopped_frac = 0.0

        min_obs_clearance = None
        if has_obstacle and obs_pos is not None and float(obs_radius) > 0.0:
            op = np.asarray(obs_pos, dtype=float)
            min_obs_clearance = float(np.min(np.linalg.norm(pos - op, axis=1) - float(obs_radius)))

        global_frac = None
        local_frac = None
        selectivity = None
        if cue_cfg and cue_cfg.get("enabled", False):
            g = cue_cfg["global_peak"]
            l = cue_cfg["local_peak"]
            cg = np.asarray(g["center"], dtype=float)
            cl = np.asarray(l["center"], dtype=float)
            global_frac = float(np.mean(np.linalg.norm(pos - cg, axis=1) <= float(g["zone_radius"])))
            local_frac = float(np.mean(np.linalg.norm(pos - cl, axis=1) <= float(l["zone_radius"])))
            selectivity = global_frac - local_frac

        return {
            "dispersion":           round(dispersion, 4),
            "mean_pairwise_dist":   round(mean_dist, 4),
            "min_inter_agent_dist": round(min_dist, 4),
            "cluster_count":        cluster_count,
            "largest_cluster_frac": round(largest_cluster_frac, 4),
            "stopped_frac":         round(stopped_frac, 4),
            "min_obs_clearance":    round(min_obs_clearance, 4) if min_obs_clearance is not None else None,
            "global_peak_frac":     round(global_frac, 4) if global_frac is not None else None,
            "local_peak_frac":      round(local_frac, 4) if local_frac is not None else None,
            "selectivity":          round(selectivity, 4) if selectivity is not None else None,
        }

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
        Leaderless Flocking based on the Olfati-Saber 2nd-order model.
        Uses operator splitting (exact exponential velocity alignment/navigation
        followed by unattenuated cohesion impulse) so behavior scales cleanly
        across both sparse proximity and dense fully connected graphs at dt=0.1 s.
        """
        cur_pos = np.asarray(current_pos, dtype=float)
        cur_vel = np.asarray(current_vel, dtype=float)
        f_cohesion = np.zeros(2, dtype=float)
        f_align = np.zeros(2, dtype=float)
        sum_neighbor_vel = np.zeros(2, dtype=float)
        deg = 0

        for state in neighbor_states:
            pos_j = np.asarray(state['pos'], dtype=float)
            vel_j = np.asarray(state['vel'], dtype=float)
            r_ij = pos_j - cur_pos
            dist = float(np.linalg.norm(r_ij))

            if dist > 1e-6:
                spring_force = k_cohesion * (dist - desired_spacing)
                f_cohesion += spring_force * (r_ij / dist)
                f_align += k_alignment * (vel_j - cur_vel)
                sum_neighbor_vel += vel_j
                deg += 1

        nav_vector = np.array([math.sin(target_heading), math.cos(target_heading)], dtype=float)
        f_nav = k_nav * (nav_vector - cur_vel)
        raw_force = f_cohesion + f_align + f_nav

        # Step 1: Exact local exponential damping toward neighbor/navigation velocity
        alpha = k_alignment * deg + k_nav
        if alpha > 1e-9:
            v_eq = (k_alignment * sum_neighbor_vel + k_nav * nav_vector) / alpha
            v_damped = v_eq + (cur_vel - v_eq) * math.exp(-alpha * self.dt)
        else:
            v_damped = cur_vel

        # Step 2: Unattenuated cohesion/separation acceleration impulse
        u_vel = v_damped + self.dt * f_cohesion

        if max_vel is not None:
            magnitude = float(np.linalg.norm(u_vel))
            if magnitude > max_vel:
                u_vel = (u_vel / magnitude) * max_vel

        if return_raw_force:
            return u_vel, raw_force
        return u_vel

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
        Heterogeneous Viscoelastic Formation Control (Rekabi-Bana et al.,
        IEEE TASE 2025, Section III, Eq. (6)).

        Integrates the 2nd-order acceleration command via operator splitting:
          1. Exact exponential relative-velocity damping over dt (stable for
             any c >= 0 and any node degree d_i, from sparse to fully connected).
          2. Full unattenuated spring and scout target-attraction impulse dt*f_spring
             (avoids degree-dependent attenuation on dense graphs).
        Reduces identically to v_des = v + dt * f_spring when c = gamma_c = 0.
        """
        cur_pos = np.asarray(current_pos, dtype=float)
        cur_vel = np.asarray(current_vel, dtype=float)
        f_spring = np.zeros(2, dtype=float)
        f_damp = np.zeros(2, dtype=float)
        sum_neighbor_vel = np.zeros(2, dtype=float)
        deg = 0

        # 1. Agent-to-Agent Viscoelastic Interaction: Eq. (6)
        for state in neighbor_states:
            pos_j = np.asarray(state['pos'], dtype=float)
            vel_j = np.asarray(state['vel'], dtype=float)
            l_ij = np.asarray(state['l_ij'], dtype=float)

            r_ij = pos_j - cur_pos
            v_ij = vel_j - cur_vel

            f_spring += k * (r_ij - l_ij)
            f_damp += c * v_ij
            sum_neighbor_vel += vel_j
            deg += 1

        # 2. Global Target Attraction & Damping (Scouts / Leaders only): Eq. (6)
        eff_gamma_c = 0.0
        t_vel = np.zeros(2, dtype=float)
        if is_leader and target_pos is not None:
            pos_error = np.asarray(target_pos, dtype=float) - cur_pos
            t_vel = np.zeros(2, dtype=float) if target_vel is None else np.asarray(target_vel, dtype=float)
            f_spring += gamma * pos_error
            f_damp += gamma_c * (t_vel - cur_vel)
            eff_gamma_c = float(gamma_c)

        raw_force = f_spring + f_damp

        # Step 1: Exact exponential velocity damping (convex -> unconditionally stable)
        alpha = c * deg + eff_gamma_c
        if alpha > 1e-9:
            v_eq = (c * sum_neighbor_vel + eff_gamma_c * t_vel) / alpha
            v_damped = v_eq + (cur_vel - v_eq) * math.exp(-alpha * self.dt)
        else:
            v_damped = cur_vel

        # Step 2: Unattenuated spring + scout target impulse
        u_vel = v_damped + self.dt * f_spring

        magnitude = float(np.linalg.norm(u_vel))
        if max_vel is not None and magnitude > max_vel:
            u_vel = (u_vel / magnitude) * max_vel

        if return_raw_force:
            return u_vel, raw_force
        return u_vel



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
    def compute_lyapunov_damping_matrix(adjacency_matrix, leader_ids, k, gamma=0.16, lam=1.0, q_ratio=0.9):
        """
        Compute the exact Lyapunov-guaranteed damping matrix C_G from
        Theorem 1 (Eq. 13) and Corollaries 1-3 of Rekabi-Bana et al. (IEEE TASE 2025):
            C_G = Q^-1 (Lambda (K_G + Gamma)^-1 Lambda + (K_G + Gamma) Q)
        with scalar diagonal weights Lambda = lam*I and Q = q*I satisfying
        Corollary 3: q < lam^2 / (2 * k * d_max + gamma).
        """
        A = (np.asarray(adjacency_matrix, dtype=float) > 0).astype(float)
        n = int(A.shape[0])
        np.fill_diagonal(A, 0.0)
        A = np.maximum(A, A.T)
        deg = np.sum(A, axis=1)
        d_max = int(np.max(deg)) if n > 0 else 0
        L = np.diag(deg) - A
        G = np.zeros((n, n), dtype=float)
        for lid in leader_ids:
            if 0 <= int(lid) < n:
                G[int(lid), int(lid)] = float(gamma)
        M = float(k) * L + G
        q_max = (float(lam) ** 2) / (2.0 * float(k) * d_max + float(gamma)) if (d_max > 0 or gamma > 0) else 1.0
        q = float(q_ratio) * q_max
        eigs_m = np.linalg.eigvalsh(M)
        if eigs_m[0] <= 1e-12:
            raise ValueError(
                "K_G + Gamma is singular (graph disconnected or no leader with gamma > 0); "
                "Corollary 1 of Theorem 1 is not satisfied."
            )
        C_G = ((float(lam) ** 2) / q) * np.linalg.inv(M) + M

        return {
            "K_plus_Gamma": M,
            "C_G": C_G,
            "k_max_bound": (1.0 - float(gamma)) / (2.0 * d_max) if d_max > 0 else None,
            "q_max_bound": q_max,
            "q_used": q,
            "condition1_satisfied": bool(np.linalg.eigvalsh(M)[0] > 0.0 and np.linalg.eigvalsh(M)[-1] < 1.0),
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
        """
        u = np.zeros(2, dtype=float)
        vector_to_center = np.asarray(current_pos, dtype=float) - np.asarray(obs_pos, dtype=float)
        dist_to_center = float(np.linalg.norm(vector_to_center))

        # Distance to the obstacle surface, clamped to prevent div-by-zero crashes
        dist_to_surface = max(0.01, dist_to_center - float(obs_radius))

        if dist_to_surface < safe_margin:
            direction = (vector_to_center / dist_to_center) if dist_to_center > 1e-6 else np.array([1.0, 0.0])
            magnitude = k_rep * ((1.0 / dist_to_surface) - (1.0 / safe_margin)) * (1.0 / (dist_to_surface ** 2))
            u = direction * magnitude

        return u

    @staticmethod
    def _segment_repulsion(pos, seg_a, seg_b, k_rep, safe_margin):
        """Khatib repulsive vector away from a finite internal wall segment AB."""
        ab = seg_b - seg_a
        denom = float(np.dot(ab, ab))
        t = float(np.clip(np.dot(pos - seg_a, ab) / max(denom, 1e-9), 0.0, 1.0))
        closest = seg_a + t * ab
        diff = pos - closest
        dist = float(np.linalg.norm(diff))
        if dist < safe_margin:
            d_c = max(0.05, dist)
            direction = (diff / dist) if dist > 1e-6 else np.array([1.0, 0.0])
            mag = k_rep * ((1.0 / d_c) - (1.0 / safe_margin)) * (1.0 / (d_c ** 2))
            return direction * mag
        return np.zeros(2, dtype=float)

    def wall_avoidance(self, current_pos, env_size, wall_type, k_rep, safe_margin=1.5):
        """
        Calculates a repulsive vector away from outer arena boundaries and internal
        walls ('none', 'vertical', or 's_curve') using exact point-to-segment
        Khatib repulsion.
        """
        pos = np.asarray(current_pos, dtype=float)
        u = np.zeros(2, dtype=float)
        x, y = float(pos[0]), float(pos[1])

        # 1. Outer Environment Boundaries
        if x < safe_margin:
            d = max(0.05, x)
            u[0] += k_rep * (1.0 / d - 1.0 / safe_margin) * (1.0 / (d ** 2))
        if x > env_size - safe_margin:
            d = max(0.05, env_size - x)
            u[0] -= k_rep * (1.0 / d - 1.0 / safe_margin) * (1.0 / (d ** 2))
        if y < safe_margin:
            d = max(0.05, y)
            u[1] += k_rep * (1.0 / d - 1.0 / safe_margin) * (1.0 / (d ** 2))
        if y > env_size - safe_margin:
            d = max(0.05, env_size - y)
            u[1] -= k_rep * (1.0 / d - 1.0 / safe_margin) * (1.0 / (d ** 2))

        # 2. Internal Walls (exact segment distances fix tip singularity & add s_curve)
        if wall_type == 'vertical':
            segs = [
                (np.array([env_size * 0.5, 0.0]), np.array([env_size * 0.5, env_size * 0.5])),
            ]
        elif wall_type == 's_curve':
            segs = [
                (np.array([env_size * 0.4, 0.0]),            np.array([env_size * 0.4, env_size * 0.4])),
                (np.array([env_size * 0.4, env_size * 0.4]), np.array([env_size * 0.6, env_size * 0.4])),
                (np.array([env_size * 0.6, env_size * 0.6]), np.array([env_size * 0.6, env_size])),
                (np.array([env_size * 0.4, env_size * 0.6]), np.array([env_size * 0.6, env_size * 0.6])),
            ]
        else:
            segs = []

        for seg_a, seg_b in segs:
            u += self._segment_repulsion(pos, seg_a, seg_b, k_rep, safe_margin)

        return u
