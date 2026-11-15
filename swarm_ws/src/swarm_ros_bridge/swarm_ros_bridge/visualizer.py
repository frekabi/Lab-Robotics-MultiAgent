#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               visualizer.py
Description:        ROS 2 Agent Node visualizer for simulating average consensus, 
                    aggregation, and leader-follower formation control with a 
                    consistent 2x3 multi-metric student reporting layout.
                    
Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      Multi-Agent Systems
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines

# --- Global Typographic Settings ---
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 11


class EnvironmentVisualizer:
    def __init__(
        self,
        env_size_x: float,
        env_size_y: float,
        occupancy_map: np.ndarray,
        num_agents: int = 1,
        obstacles: list = None,
        leader_indices: list = None
    ):
        """
        Initializes the visualizer with the environment boundaries, occupancy grid,
        and continuous obstacles.
        """
        self.env_size_x = env_size_x
        self.env_size_y = env_size_y
        self.occupancy_map = occupancy_map
        self.num_agents = num_agents
        self.obstacles = obstacles if obstacles is not None else []
        self.agent_colors = plt.cm.turbo(np.linspace(0, 1, max(1, self.num_agents)))
        self.leader_indices = leader_indices if leader_indices is not None else []

        # --- Live Animation Setup ---
        plt.ion()
        self.fig_anim, self.ax_anim = plt.subplots(figsize=(10, 8))
        self.fig_anim.subplots_adjust(right=0.75)  # Reserve space on the right for the legend
        self.ax_anim.set_xlim(0, self.env_size_x)
        self.ax_anim.set_ylim(0, self.env_size_y)
        self.ax_anim.set_title('Live Swarm Kinematic Animation')
        self.ax_anim.set_xlabel('X Position (m)')
        self.ax_anim.set_ylabel('Y Position (m)')
        self.ax_anim.grid(True)

        # Draw discrete occupancy map (walls)
        self.ax_anim.imshow(
            self.occupancy_map,
            extent=(0, self.env_size_x, 0, self.env_size_y),
            origin='lower',
            cmap='Greys',
            alpha=0.3
        )

        # Draw continuous geometric obstacles
        obs_added = False
        for obs in self.obstacles:
            if obs.get('shape') == 'circular':
                patch = patches.Circle(
                    obs['center'],
                    radius=obs['radius'],
                    color='red',
                    alpha=0.5,
                    label='Obstacle' if not obs_added else ""
                )
                self.ax_anim.add_patch(patch)
                obs_added = True

        # Initialize dynamic lists for trails and robot markers
        self.trajectory_lines = []
        self.robot_dots = []
        for i in range(self.num_agents):
            line, = self.ax_anim.plot([], [], '-', color=self.agent_colors[i], alpha=0.5)
            marker_style = '*' if i in self.leader_indices else 'o'
            marker_size = 12 if i in self.leader_indices else 8
            label_text = f'Agent {i} (L)' if i in self.leader_indices else f'Agent {i}'

            dot, = self.ax_anim.plot(
                [], [],
                marker_style,
                color=self.agent_colors[i],
                markersize=marker_size,
                markeredgecolor='black',
                label=label_text
            )
            self.trajectory_lines.append(line)
            self.robot_dots.append(dot)

        # Place single-column legend outside the plot
        self.ax_anim.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0.)

    def _close_live_animation(self):
        """Safely closes the live animation figure without killing the GUI event loop."""
        if hasattr(self, 'fig_anim') and self.fig_anim is not None:
            plt.close(self.fig_anim)
            self.fig_anim = None

    def _prompt_save_figure(self, fig, default_filename: str = 'simulation_performance.png'):
        """Renders the figure canvas completely, then prompts the user to save."""
        plt.ion()
        fig.show()
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.5)

        if not sys.stdin.isatty():
            try:
                with open('/dev/tty', 'r') as tty_in, open('/dev/tty', 'w') as tty_out:
                    tty_out.write(
                        "\nAre you happy with the final performance figure "
                        "and would you like to save it? [y/N]: "
                    )
                    tty_out.flush()
                    answer = tty_in.readline().strip().lower()
                    if answer in ['y', 'yes']:
                        tty_out.write(f"Enter filename [{default_filename}]: ")
                        tty_out.flush()
                        filename = tty_in.readline().strip() or default_filename
                        if not filename.lower().endswith('.png'):
                            filename += '.png'
                        fig.savefig(filename, dpi=300, bbox_inches='tight')
                        tty_out.write(f"Figure saved successfully as: {filename}\n")
                    else:
                        tty_out.write("Figure was not saved.\n")
                return
            except OSError:
                fig.savefig(default_filename, dpi=300, bbox_inches='tight')
                print(f"[Non-interactive terminal] Auto-saved figure as: {default_filename}")
                return

        try:
            answer = input(
                "\nAre you happy with the final performance figure "
                "and would you like to save it? [y/N]: "
            ).strip().lower()
        except EOFError:
            answer = 'n'

        if answer in ['y', 'yes']:
            try:
                filename = input(f"Enter filename [{default_filename}]: ").strip()
            except EOFError:
                filename = default_filename

            if filename == '':
                filename = default_filename

            if not filename.lower().endswith('.png'):
                filename = filename + '.png'

            fig.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Figure saved successfully as: {filename}")
        else:
            print("Figure was not saved.")

    def update_animation_step(self, current_states: np.ndarray, state_history: np.ndarray):
        """Updates the live 2D animation with the current simulation step data."""
        for i in range(self.num_agents):
            self.trajectory_lines[i].set_data(state_history[:, i, 0], state_history[:, i, 1])
            self.robot_dots[i].set_data([current_states[i, 0]], [current_states[i, 1]])

        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()

    def update_quiver_animation(self, current_states: np.ndarray, velocity_magnitudes: np.ndarray):
        """Visualizes the 3-DoF swarm dynamically using a quiver plot for headings."""
        positions = current_states[:, :2]
        headings = current_states[:, 2]

        capped_vel = np.clip(np.asarray(velocity_magnitudes), None, 0.1)

        u = capped_vel * np.sin(headings)
        v = capped_vel * np.cos(headings)

        if not hasattr(self, 'quiver_plot'):
            self.ax_anim.set_title("Live Swarm Orientation")
            self.quiver_plot = self.ax_anim.quiver(
                positions[:, 0], positions[:, 1], u, v,
                color='blue', scale=5, headwidth=4, alpha=0.8
            )
        else:
            self.quiver_plot.set_offsets(positions)
            self.quiver_plot.set_UVC(u, v)

        for i in range(self.num_agents):
            self.robot_dots[i].set_data([positions[i, 0]], [positions[i, 1]])

        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()

    def _draw_common_subplots(self, axs, t_data, state_history):
        """Draws Subplots 1-4 (Trajectories, X, Y, Speed) common to all scenarios."""
        num_steps = state_history.shape[0]

        # --- Subplot 1: Swarm Trajectories ---
        ax = axs[0, 0]
        ax.set_title("Swarm Trajectories")
        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.set_xlim(0, self.env_size_x)
        ax.set_ylim(0, self.env_size_y)
        ax.grid(True)

        ax.imshow(
            self.occupancy_map,
            extent=(0, self.env_size_x, 0, self.env_size_y),
            origin='lower',
            cmap='Greys',
            alpha=0.3
        )

        for obs in self.obstacles:
            if obs.get('shape') == 'circular':
                circle = patches.Circle(
                    obs['center'],
                    radius=obs['radius'],
                    color='red',
                    alpha=0.5
                )
                ax.add_patch(circle)

        for i in range(self.num_agents):
            ax.plot(
                state_history[:, i, 0],
                state_history[:, i, 1],
                color=self.agent_colors[i],
                linewidth=1.5,
                label=f'Agent {i}'
            )
            ax.plot(
                state_history[0, i, 0],
                state_history[0, i, 1],
                marker='o',
                color=self.agent_colors[i],
                markeredgecolor='black',
                markersize=6
            )
            ax.plot(
                state_history[-1, i, 0],
                state_history[-1, i, 1],
                marker='*',
                color=self.agent_colors[i],
                markeredgecolor='black',
                markersize=11
            )

        # --- Subplot 2: X Position ---
        ax = axs[0, 1]
        ax.set_title("X Position vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("X Position (m)")
        ax.grid(True)
        for i in range(self.num_agents):
            ax.plot(t_data, state_history[:, i, 0], color=self.agent_colors[i], linewidth=1.5)

        # --- Subplot 3: Y Position ---
        ax = axs[0, 2]
        ax.set_title("Y Position vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Y Position (m)")
        ax.grid(True)
        for i in range(self.num_agents):
            ax.plot(t_data, state_history[:, i, 1], color=self.agent_colors[i], linewidth=1.5)

        # --- Subplot 4: Velocity Magnitude / Speed ---
        ax = axs[1, 0]
        ax.set_title("Agent Speed vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax.grid(True)
        for i in range(self.num_agents):
            # Supports both 4D states [x, y, vx, vy] and 3D states [x, y, theta]
            vel_dim = 2 if state_history.shape[2] >= 4 else 1
            if vel_dim == 2:
                speed = np.linalg.norm(state_history[:, i, 2:4], axis=1)
            else:
                speed = np.abs(state_history[:, i, 2])  # Heading rate or placeholder
            ax.plot(t_data, speed, color=self.agent_colors[i], linewidth=1.5)

        # --- Subplot 5: Swarm Spatial Dispersion (Universal Cohesion) ---
        dispersion = np.zeros(num_steps)
        for step in range(num_steps):
            positions = state_history[step, :, 0:2]
            centroid = np.mean(positions, axis=0)
            distances = np.linalg.norm(positions - centroid, axis=1)
            dispersion[step] = np.mean(distances ** 2)

        ax = axs[1, 1]
        ax.plot(t_data, dispersion, color='blue', linewidth=2)
        ax.set_title("Swarm Spatial Dispersion")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Dispersion ($m^2$)")
        ax.grid(True)

    def plot_consensus_metrics(
        self,
        t_data: np.ndarray = None,
        state_history: np.ndarray = None,
        target_points: np.ndarray = None,
        dt: float = 0.1,
        save_prompt: bool = True,
        ask_to_save: bool = None,
        **kwargs
    ):
        """Generates 2x3 grid for Consensus Control."""
        if state_history is None and t_data is not None:
            state_history = np.asarray(t_data, dtype=np.float64)
            num_steps = state_history.shape[0]
            t_data = np.arange(num_steps) * dt
        else:
            state_history = np.asarray(state_history, dtype=np.float64)
            num_steps = state_history.shape[0]
            if t_data is None:
                t_data = np.arange(num_steps) * dt
            else:
                t_data = np.asarray(t_data, dtype=np.float64)

        min_len = min(len(t_data), state_history.shape[0])
        t_data = t_data[:min_len]
        state_history = state_history[:min_len]
        num_steps = min_len

        self._close_live_animation()

        fig, axs = plt.subplots(2, 3, figsize=(18, 10))
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3)
        fig.suptitle('Consensus Control: Swarm States and Performance', fontweight='bold')

        self._draw_common_subplots(axs, t_data, state_history)

        # Subplot 6: Maximum Velocity Disagreement
        velocity_disagreement = np.zeros(num_steps)
        for step in range(num_steps):
            if state_history.shape[2] >= 4:
                velocities = state_history[step, :, 2:4]
            else:
                velocities = state_history[step, :, :2]
            max_difference = 0.0
            for i in range(self.num_agents):
                differences = np.linalg.norm(velocities - velocities[i], axis=1)
                agent_max = np.max(differences)
                if agent_max > max_difference:
                    max_difference = agent_max
            velocity_disagreement[step] = max_difference

        ax = axs[1, 2]
        ax.plot(t_data, velocity_disagreement, color='green', linewidth=2)
        ax.set_title("Maximum Velocity Disagreement")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Velocity Difference (m/s)")
        ax.grid(True)

        self._finalize_and_legend(fig, save_prompt, ask_to_save, 'consensus_performance.png')

    def plot_aggregation_metrics(
        self,
        t_data: np.ndarray = None,
        state_history: np.ndarray = None,
        dt: float = 0.1,
        save_prompt: bool = True,
        ask_to_save: bool = None,
        **kwargs
    ):
        """Generates 2x3 grid for Aggregation Control (consistent with consensus style)."""
        if state_history is None and t_data is not None:
            state_history = np.asarray(t_data, dtype=np.float64)
            num_steps = state_history.shape[0]
            t_data = np.arange(num_steps) * dt
        else:
            state_history = np.asarray(state_history, dtype=np.float64)
            num_steps = state_history.shape[0]
            if t_data is None:
                t_data = np.arange(num_steps) * dt
            else:
                t_data = np.asarray(t_data, dtype=np.float64)

        min_len = min(len(t_data), state_history.shape[0])
        t_data = t_data[:min_len]
        state_history = state_history[:min_len]
        num_steps = min_len

        self._close_live_animation()

        fig, axs = plt.subplots(2, 3, figsize=(18, 10))
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3)
        fig.suptitle('Aggregation Control: Swarm States and Cohesion', fontweight='bold')

        self._draw_common_subplots(axs, t_data, state_history)

        # Subplot 6: Average Inter-Agent Distance
        avg_inter_agent_dist = np.zeros(num_steps)
        for step in range(num_steps):
            positions = state_history[step, :, 0:2]
            total_dist = 0.0
            for i in range(self.num_agents):
                total_dist += np.sum(np.linalg.norm(positions - positions[i], axis=1))
            avg_inter_agent_dist[step] = (
                total_dist / (self.num_agents * (self.num_agents - 1))
                if self.num_agents > 1 else 0.0
            )

        ax = axs[1, 2]
        ax.plot(t_data, avg_inter_agent_dist, color='purple', linewidth=2)
        ax.set_title("Average Inter-Agent Distance")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Distance (m)")
        ax.grid(True)

        self._finalize_and_legend(fig, save_prompt, ask_to_save, 'aggregation_performance.png')

    def plot_formation_metrics(
        self,
        t_data: np.ndarray = None,
        state_history: np.ndarray = None,
        target_points: np.ndarray = None,
        dt: float = 0.1,
        save_prompt: bool = True,
        ask_to_save: bool = None,
        **kwargs
    ):
        """Generates 2x3 grid for Formation Control (consistent with consensus style)."""
        if state_history is None and t_data is not None:
            state_history = np.asarray(t_data, dtype=np.float64)
            num_steps = state_history.shape[0]
            t_data = np.arange(num_steps) * dt
        else:
            state_history = np.asarray(state_history, dtype=np.float64)
            num_steps = state_history.shape[0]
            if t_data is None:
                t_data = np.arange(num_steps) * dt
            else:
                t_data = np.asarray(t_data, dtype=np.float64)

        min_len = min(len(t_data), state_history.shape[0])
        t_data = t_data[:min_len]
        state_history = state_history[:min_len]
        num_steps = min_len

        self._close_live_animation()

        fig, axs = plt.subplots(2, 3, figsize=(18, 10))
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3)
        fig.suptitle('Formation Control: Swarm States and Tracking Error', fontweight='bold')

        self._draw_common_subplots(axs, t_data, state_history)

        # Subplot 6: Formation Tracking Error (or Alignment Psi if target points not given)
        ax = axs[1, 2]
        if target_points is not None:
            target_points = np.asarray(target_points, dtype=np.float64)
            target_centroid = np.mean(target_points, axis=0)
            relative_targets = target_points - target_centroid
            formation_error = np.zeros(num_steps)
            for step in range(num_steps):
                centroid = np.mean(state_history[step, :, 0:2], axis=0)
                relative_pos = state_history[step, :, 0:2] - centroid
                formation_error[step] = np.mean(np.linalg.norm(relative_pos - relative_targets, axis=1) ** 2)
            ax.plot(t_data, formation_error, color='darkorange', linewidth=2)
            ax.set_title("Shape Formation Error")
            ax.set_ylabel("Error ($m^2$)")
        else:
            # Fallback to Alignment Metric (Psi) if targets not provided
            headings = state_history[:, :, 2] if state_history.shape[2] > 2 else np.zeros((num_steps, self.num_agents))
            u_vecs = np.sin(headings)
            v_vecs = np.cos(headings)
            sum_u = np.sum(u_vecs, axis=1)
            sum_v = np.sum(v_vecs, axis=1)
            alignment_psi = (1.0 / self.num_agents) * np.sqrt(sum_u ** 2 + sum_v ** 2)
            ax.plot(t_data, alignment_psi, color='teal', linewidth=2)
            ax.set_title("Swarm Alignment (\u03c8)")
            ax.set_ylabel("Alignment (\u03c8)")
            ax.set_ylim(0, 1.1)

        ax.set_xlabel("Time (s)")
        ax.grid(True)

        self._finalize_and_legend(fig, save_prompt, ask_to_save, 'formation_performance.png')

    def _finalize_and_legend(self, fig, save_prompt, ask_to_save, default_filename):
        """Adds the master legend and handles rendering/saving."""
        legend_elements = [
            mlines.Line2D([], [], color=self.agent_colors[i], label=f'Agent {i}')
            for i in range(self.num_agents)
        ]
        legend_elements.append(
            mlines.Line2D(
                [], [], color='black', marker='o', linestyle='None',
                markersize=6, label='Initial Position'
            )
        )
        legend_elements.append(
            mlines.Line2D(
                [], [], color='black', marker='*', linestyle='None',
                markersize=10, label='Final Position'
            )
        )

        fig.legend(
            handles=legend_elements,
            loc='center right',
            bbox_to_anchor=(0.98, 0.5),
            title="Legend"
        )

        fig.tight_layout(rect=[0, 0, 0.85, 0.96])
        fig.canvas.draw()
        fig.canvas.flush_events()

        should_prompt = ask_to_save if ask_to_save is not None else save_prompt
        if should_prompt:
            self._prompt_save_figure(fig, default_filename=default_filename)

        plt.ioff()
        plt.show(block=True)

    # Aliases for compatibility across different node calls
    plot_consensus_6_subplots = plot_consensus_metrics
    plot_states_6_subplots = plot_consensus_metrics
    plot_performance_metrics = plot_consensus_metrics