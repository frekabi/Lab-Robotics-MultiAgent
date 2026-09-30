#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               visualizer.py
Description:        ROS 2 Agent Node for simulating average consensus, 
                    aggregation, and leader-follower formation control.
                    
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
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines

# --- Global Typographic Settings ---
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 11

class EnvironmentVisualizer:
    def __init__(self, env_size_x: float, env_size_y: float, occupancy_map: np.ndarray, num_agents: int = 1, obstacles: list = None, leader_indices: list = None):
        """
        Initializes the visualizer with the environment boundaries, occupancy grid, and continuous obstacles.
        """
        self.env_size_x = env_size_x
        self.env_size_y = env_size_y
        self.occupancy_map = occupancy_map
        self.num_agents = num_agents
        self.obstacles = obstacles if obstacles is not None else []
        self.agent_colors = plt.cm.turbo(np.linspace(0, 1, self.num_agents))
        self.leader_indices = leader_indices if leader_indices is not None else []

        # --- Live Animation Setup ---
        plt.ion() 
        self.fig_anim, self.ax_anim = plt.subplots(figsize=(10, 8))
        self.fig_anim.subplots_adjust(right=0.75) # Reserve space on the right for the legend
        self.ax_anim.set_xlim(0, self.env_size_x)
        self.ax_anim.set_ylim(0, self.env_size_y)
        self.ax_anim.set_title('Live Swarm Kinematic Animation')
        self.ax_anim.set_xlabel('X Position (m)')
        self.ax_anim.set_ylabel('Y Position (m)')
        self.ax_anim.grid(True)
        
        # Draw discrete occupancy map (walls)
        self.ax_anim.imshow(self.occupancy_map, extent=(0, self.env_size_x, 0, self.env_size_y), 
                            origin='lower', cmap='Greys', alpha=0.3)
        
        # Draw continuous geometric obstacles
        obs_added = False
        for obs in self.obstacles:
            if obs['shape'] == 'circular':
                patch = patches.Circle(obs['center'], radius=obs['radius'], color='red', alpha=0.5, 
                                       label='Obstacle' if not obs_added else "")
                self.ax_anim.add_patch(patch)
                obs_added = True
        
        # Initialize dynamic lists for trails and robot markers
        self.trajectory_lines = []
        self.robot_dots = []
        for i in range(self.num_agents):
            line, = self.ax_anim.plot([], [], '-', color=self.agent_colors[i], alpha=0.5)
            # Differentiate leaders and followers with distinct markers in the live animation
            marker_style = '*' if i in self.leader_indices else 'o'
            marker_size = 12 if i in self.leader_indices else 8
            label_text = f'Agent {i} (L)' if i in self.leader_indices else f'Agent {i}'
            
            dot, = self.ax_anim.plot([], [], marker_style, color=self.agent_colors[i], markersize=marker_size, markeredgecolor='black', label=label_text)
            self.trajectory_lines.append(line)
            self.robot_dots.append(dot)
            
        # Place single-column legend outside the plot
        self.ax_anim.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0.)

    def update_animation_step(self, current_states: np.ndarray, state_history: np.ndarray):
        """Updates the live 2D animation with the current simulation step data."""
        for i in range(self.num_agents):
            self.trajectory_lines[i].set_data(state_history[:, i, 0], state_history[:, i, 1])
            self.robot_dots[i].set_data([current_states[i, 0]], [current_states[i, 1]])
            
        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()

    def update_quiver_animation(self, current_states, velocity_magnitudes):
        """
        Visualizes the 3-DoF swarm dynamically using a quiver plot for headings.
        Updates data arrays instead of clearing the axis to preserve environment elements.
        """
        positions = current_states[:, :2]
        headings = current_states[:, 2]

        for vel in velocity_magnitudes:
            if vel > 0.1:
                vel = 0.1  # Cap at max speed of 0.1 m/s
       
        u = vel * np.sin(headings)
        v = vel * np.cos(headings)
        
        # Create quiver on the first frame if it doesn't exist
        if not hasattr(self, 'quiver_plot'):
            self.ax_anim.set_title("Live Swarm Orientation")
            self.quiver_plot = self.ax_anim.quiver(positions[:, 0], positions[:, 1], u, v, 
                                                   color='blue', scale=5, headwidth=4, alpha=0.8)
        else:
            # Update existing quiver efficiently
            self.quiver_plot.set_offsets(positions)
            self.quiver_plot.set_UVC(u, v)

        # Sync the existing dots from __init__ so they follow the quiver arrows
        for i in range(self.num_agents):
            self.robot_dots[i].set_data([positions[i, 0]], [positions[i, 1]])

        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()

    def plot_states_6_subplots(self, t_data, state_history, target_points):
        """Generates a 2x3 grid showing trajectory, positions, velocities, and target errors."""
        plt.ioff()
        if hasattr(self, 'fig_anim'):
            plt.close(self.fig_anim)
            
        fig, axs = plt.subplots(2, 3, figsize=(18, 10))
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3) 
        fig.suptitle('Swarm States and Trajectories', fontweight='bold')
        
        num_steps = state_history.shape[0]
        snapshot_ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
        snapshot_indices = [int(r * (num_steps - 1)) for r in snapshot_ratios]
        time_cmap = plt.cm.YlOrRd
        snapshot_colors = [time_cmap(0.2 + 0.8 * r) for r in snapshot_ratios]

        # --- Subplot 1: Swarm Trajectory ---
        ax_traj = axs[0, 0]
        ax_traj.set_title("Swarm Trajectory")
        ax_traj.set_xlim(0, self.env_size_x)
        ax_traj.set_ylim(0, self.env_size_y)
        ax_traj.grid(True)
        
        ax_traj.imshow(self.occupancy_map, extent=(0, self.env_size_x, 0, self.env_size_y), 
                       origin='lower', cmap='Greys', alpha=0.3)
                       
        for obs in self.obstacles:
            if obs['shape'] == 'circular':
                ax_traj.add_patch(patches.Circle(obs['center'], radius=obs['radius'], color='red', alpha=0.5))

        for i in range(self.num_agents):
            ax_traj.plot(state_history[:, i, 0], state_history[:, i, 1], color=self.agent_colors[i], alpha=0.5, linewidth=1.5)
            
        for idx, step in enumerate(snapshot_indices):
            centroid = np.mean(state_history[step, :, 0:2], axis=0)
            ax_traj.plot(centroid[0], centroid[1], 'ko', markersize=8)
            for i in range(self.num_agents):
                marker = '*' if i in self.leader_indices else 'D'
                size = 12 if i in self.leader_indices else 6
                ax_traj.plot(state_history[step, i, 0], state_history[step, i, 1], 
                             marker=marker, color=snapshot_colors[idx], markeredgecolor='black', markersize=size)

        # --- Subplots 2-5: States vs Time ---
        titles = ['X Position vs Time', 'Y Position vs Time', 'X Velocity vs Time', 'Y Velocity vs Time']
        ylabels = ['X (m)', 'Y (m)', 'Vx (m/s)', 'Vy (m/s)']
        state_indices = [0, 1, 2, 3]
        plot_axes = [axs[0, 1], axs[0, 2], axs[1, 0], axs[1, 1]]
        
        for ax, title, ylabel, state_idx in zip(plot_axes, titles, ylabels, state_indices):
            ax.set_title(title)
            ax.set_xlabel('Time (s)')
            ax.set_ylabel(ylabel)
            ax.grid(True)
            for i in range(self.num_agents):
                line_style = '-' if i in self.leader_indices else '--'
                line_width = 2.0 if i in self.leader_indices else 1.0
                ax.plot(t_data, state_history[:, i, state_idx], color=self.agent_colors[i], linestyle=line_style, linewidth=line_width)

        # --- Subplot 6: Distance from Target ---
        ax_dist = axs[1, 2]
        ax_dist.set_title("Distance from Target")
        ax_dist.set_xlabel('Time (s)')
        ax_dist.set_ylabel('Distance (m)')
        ax_dist.grid(True)
        
        for i in range(self.num_agents):
            target = target_points[i] if target_points.ndim > 1 else target_points
            dist = np.linalg.norm(state_history[:, i, 0:2] - target, axis=1)
            line_style = '-' if i in self.leader_indices else '--'
            line_width = 2.0 if i in self.leader_indices else 1.0
            ax_dist.plot(t_data, dist, color=self.agent_colors[i], linestyle=line_style, linewidth=line_width)

        # --- Master Figure Legend ---
        legend_elements = [
            patches.Patch(color='red', alpha=0.5, label='Obstacle'),
            mlines.Line2D([], [], color='black', marker='o', linestyle='None', markersize=8, label='Swarm Centroid'),
            mlines.Line2D([], [], color='orange', marker='D', linestyle='None', markeredgecolor='black', markersize=6, label='Follower Snapshot'),
            mlines.Line2D([], [], color='orange', marker='*', linestyle='None', markeredgecolor='black', markersize=12, label='Leader Snapshot')
        ]
        for i in range(self.num_agents):
            label_text = f'Agent {i} (L)' if i in self.leader_indices else f'Agent {i}'
            legend_elements.append(mlines.Line2D([], [], color=self.agent_colors[i], label=label_text))
            
        fig.legend(handles=legend_elements, loc='center right', bbox_to_anchor=(0.98, 0.5), title="Legend")
            
        plt.tight_layout(rect=[0, 0, 0.85, 1]) 
        plt.show(block=False)

    def plot_performance_metrics(self, t_data, state_history, scenario: str, target_points):
        """Plots one universal metric (Group Dispersion) and one scenario-specific metric."""
        plt.ioff()
        if hasattr(self, 'fig_anim'):
            plt.close(self.fig_anim)
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.subplots_adjust(right=0.85)
        fig.suptitle(f'Performance Metrics: {scenario.capitalize()}', fontweight='bold')
        
        num_steps = state_history.shape[0]
        
        # --- Common Metric: Spatial Dispersion ---
        dispersion = np.zeros(num_steps)
        for t in range(num_steps):
            centroid = np.mean(state_history[t, :, 0:2], axis=0)
            dispersion[t] = np.mean(np.linalg.norm(state_history[t, :, 0:2] - centroid, axis=1)**2)
            
        ax1.plot(t_data, dispersion, 'b-', linewidth=2, label='Dispersion Variance')
        ax1.set_title("Swarm Dispersion vs Time")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Variance ($m^2$)")
        ax1.grid(True)
        
        # --- Dedicated Metric ---
        dedicated_metric = np.zeros(num_steps)
        metric_label = ""
        
        if scenario.lower() == 'consensus':
            for t in range(num_steps):
                velocities = state_history[t, :, 2:4]
                max_diff = 0
                for i in range(self.num_agents):
                    diffs = np.linalg.norm(velocities - velocities[i], axis=1)
                    max_diff = max(max_diff, np.max(diffs))
                dedicated_metric[t] = max_diff
            ax2.set_title("Max Velocity Disagreement")
            ax2.set_ylabel("Disagreement (m/s)")
            metric_label = "Max Velocity Diff"
            
        elif scenario.lower() == 'aggregation':
            for t in range(num_steps):
                positions = state_history[t, :, 0:2]
                total_dist = 0
                for i in range(self.num_agents):
                    total_dist += np.sum(np.linalg.norm(positions - positions[i], axis=1))
                dedicated_metric[t] = total_dist / (self.num_agents * (self.num_agents - 1)) if self.num_agents > 1 else 0
            ax2.set_title("Average Inter-Agent Distance")
            ax2.set_ylabel("Distance (m)")
            metric_label = "Avg Inter-Agent Dist"
            
        elif scenario.lower() == 'formation':
            target_centroid = np.mean(target_points, axis=0)
            relative_targets = target_points - target_centroid
            for t in range(num_steps):
                centroid = np.mean(state_history[t, :, 0:2], axis=0)
                relative_pos = state_history[t, :, 0:2] - centroid
                dedicated_metric[t] = np.mean(np.linalg.norm(relative_pos - relative_targets, axis=1)**2)
            ax2.set_title("Shape Formation Error")
            ax2.set_ylabel("Error ($m^2$)")
            metric_label = "Formation Tracking Error"

        ax2.plot(t_data, dedicated_metric, 'g-', linewidth=2, label=metric_label)
        ax2.set_xlabel("Time (s)")
        ax2.grid(True)
        
        handles, labels = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        fig.legend(handles + h2, labels + l2, loc='center right', bbox_to_anchor=(0.98, 0.5), title="Metrics")
        
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        plt.show(block=True)

    def plot_aggregation_metrics(self, state_history):
        """
        Calculates and plots the swarm's spatial cohesion over time.
        """
        plt.ioff()
        if hasattr(self, 'fig_anim'):
            plt.close(self.fig_anim)
            
        time_steps = state_history.shape[0]
        num_agents = state_history.shape[1]
        
        centroids = np.mean(state_history, axis=1)
        distances_to_centroid = np.linalg.norm(
            state_history - centroids[:, np.newaxis, :], axis=2
        )
        
        mean_swarm_radius = np.mean(distances_to_centroid, axis=1)
        max_swarm_radius = np.max(distances_to_centroid, axis=1)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        time_axis = np.arange(time_steps) * 0.1
        
        ax.plot(time_axis, mean_swarm_radius, 'b-', linewidth=2, label='Mean Distance to Centroid')
        ax.plot(time_axis, max_swarm_radius, 'r--', linewidth=1.5, alpha=0.7, label='Max Distance (Outliers)')
        
        ax.set_title("Aggregation Performance: Swarm Cohesion Over Time")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Distance (m)")
        ax.grid(True)
        ax.legend()
        plt.tight_layout()
        plt.show(block=True)

    def plot_formation_metrics(self, state_history):
        """
        Plots Alignment and Cohesiveness over time.
        """
        import matplotlib.pyplot as plt
        
        plt.ioff()
        if hasattr(self, 'fig_anim'):
            plt.close(self.fig_anim)
            
        time_steps = state_history.shape[0]
        num_agents = state_history.shape[1]
        time_axis = np.arange(time_steps) * 0.1
        
        # 1. Alignment Metric (Psi)
        headings = state_history[:, :, 2]
        u_vecs = np.sin(headings)
        v_vecs = np.cos(headings)
        
        sum_u = np.sum(u_vecs, axis=1)
        sum_v = np.sum(v_vecs, axis=1)
        alignment_psi = (1.0 / num_agents) * np.sqrt(sum_u**2 + sum_v**2)
        
        # 2. Cohesiveness Metric (D)
        positions = state_history[:, :, :2]
        centroids = np.mean(positions, axis=1)
        dist_to_centroid = np.linalg.norm(positions - centroids[:, np.newaxis, :], axis=2)
        
        mu_c = np.mean(dist_to_centroid, axis=1)
        sigma_c = np.std(dist_to_centroid, axis=1)
        cohesiveness_D = np.divide(sigma_c, mu_c, out=np.zeros_like(sigma_c), where=mu_c!=0)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(time_axis, alignment_psi, 'b-', linewidth=2)
        ax1.set_title("Swarm Alignment (\u03c8) Over Time")
        ax1.set_ylim(0, 1.1)
        ax1.grid(True)
        
        ax2.plot(time_axis, cohesiveness_D, 'g-', linewidth=2)
        ax2.set_title("Swarm Cohesiveness (D) Over Time")
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show(block=True)