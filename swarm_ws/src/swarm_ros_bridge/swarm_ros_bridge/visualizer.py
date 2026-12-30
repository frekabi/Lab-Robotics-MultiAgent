#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               visualizer.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/visualizer.py
Description:        ROS 2 Agent Node visualizer for simulating average consensus,
                    aggregation, flocking, and leader-follower formation control
                    with consistent multi-metric student reporting layouts.

                    Backward Compatibility:
                      Preserves all original coursework, Lab 1, and Lab 2
                      methods and signatures verbatim (`update_animation_step`,
                      `update_quiver_animation`, `plot_consensus_metrics`,
                      `plot_aggregation_metrics`, `plot_formation_metrics`,
                      Lab 2 consensus methods, and compatibility aliases).

                    Extended for Lab 2 (Consensus Algorithms):
                      - Graph-aware live 2-panel animation & offline GIF export
                      - 2x3 Lab 2 Consensus Report (with spectral rate rho^k)
                      - Multi-run Topology Comparison & Step-Size Sensitivity

                    Extended for Lab 3 (Swarm Flocking & Formation Control):
                      - 3-DoF unicycle live 2-panel animation (`configure_lab3_formation`,
                        `update_lab3_animation_step`) with graph edges, headings,
                        target slots, and online Lecture 4 metrics
                      - Offline Animated GIF exporter (`export_lab3_gif`)
                      - 2x3 Lab 3 Formation/Flocking Performance Report
                        (`plot_lab3_formation_metrics`): Trajectories & Graph,
                        Alignment (psi), Cohesiveness (D), Total Control Effort
                        (F_T), Tracking/Heading Error, and Safety Separation
                      - Multi-run Topology Comparison (`plot_lab3_topology_comparison`)
                      - Multi-run Gain & Controller Sensitivity Analysis
                        (`plot_lab3_sensitivity_analysis`, including Lecture 4
                        stiffness stability bound k_max = (1 - gamma) / (2 * d_max))

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       September 2026 (Updated December 2026 for Lab 2 & Lab 3)

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import os
import sys
import numpy as np
import matplotlib

# Automatically switch to non-interactive backend in headless Docker shells
_HAS_DISPLAY = bool(os.environ.get('DISPLAY') or sys.platform in ('darwin', 'win32'))
if not _HAS_DISPLAY:
    matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
from matplotlib.patches import Circle, FancyArrowPatch

try:
    from PIL import Image
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

# --- Global Typographic Settings (Laptop-Friendly Interactive & Clean Export) ---
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10.5
plt.rcParams['axes.titlesize'] = 12.0
plt.rcParams['legend.fontsize'] = 9.5

# --- High-Contrast Dark Palette for Lab 2 & Lab 3 Visuals ---
DARK_BLACK  = '#000000'
DARK_NAVY   = '#0B1F3A'
DARK_SLATE  = '#1E293B'
DARK_GRAY   = '#334155'
DARK_BLUE   = '#0C4A6E'
DARK_TEAL   = '#0F766E'
DARK_GREEN  = '#064E3B'
DARK_BROWN  = '#78350F'
DARK_RED    = '#7F1D1D'
DARK_PURPLE = '#3B0764'

LAB2_AGENT_COLORS = [
    '#0C4A6E',  # A0 (L0 uses DARK_RED in leader_follower)
    '#064E3B',  # A1
    '#78350F',  # A2
    '#3B0764',  # A3
    '#1E293B',  # A4
    '#7F1D1D',  # A5
    '#1E3A5F',  # A6
    '#4C1D95',  # A7
]

LAB2_GRAPH_STYLES = {
    'path':     (DARK_BROWN,  ':',  'o', 'Path (Chain)'),
    'ring':     (DARK_BLUE,   '--', 's', 'Ring (Cycle)'),
    'star':     (DARK_PURPLE, '-.', '^', 'Star (Hub)'),
    'complete': (DARK_GREEN,  '-',  'D', 'Complete (All-to-All)'),
}

LAB3_TOPOLOGY_STYLES = {
    'fully_connected':       (DARK_GREEN,  '-',  'D', 'Fully Connected'),
    'proximity_conditioned': (DARK_BLUE,   '--', 's', 'Proximity Conditioned'),
    'sparse_proximity':      (DARK_BROWN,  ':',  'o', 'Sparse Proximity'),
    'disconnected':          (DARK_RED,    '-.', 'X', 'Disconnected'),
}

LAB3_SWEEP_STYLES = [
    (DARK_BLUE,   '-',  'o'),
    (DARK_GREEN,  '--', 's'),
    (DARK_PURPLE, '-.', '^'),
    (DARK_BROWN,  ':',  'D'),
    (DARK_RED,    '-',  'X'),
    (DARK_TEAL,   '--', 'v'),
]


class EnvironmentVisualizer:
    def __init__(
        self,
        env_size_x: float,
        env_size_y: float,
        occupancy_map: np.ndarray = None,
        num_agents: int = 1,
        obstacles: list = None,
        leader_indices: list = None,
        lab2_mode: bool = False,
        lab3_mode: bool = False,
        enable_live: bool = True,
    ):
        """
        Initializes the visualizer with environment boundaries, optional
        occupancy grid, and obstacles.

        - Standard coursework / Lab 1: leave `lab2_mode=False, lab3_mode=False`.
        - Lab 2 (Consensus): set `lab2_mode=True` or call `configure_lab2_consensus(...)`.
        - Lab 3 (Flocking & Formation): set `lab3_mode=True` or call `configure_lab3_formation(...)`.
        """
        self.env_size_x = float(env_size_x)
        self.env_size_y = float(env_size_y)
        self.occupancy_map = occupancy_map
        self.num_agents = int(num_agents)
        self.obstacles = obstacles if obstacles is not None else []
        self.agent_colors = plt.cm.turbo(np.linspace(0, 1, max(1, self.num_agents)))
        self.leader_indices = list(leader_indices) if leader_indices is not None else []

        self.has_display = _HAS_DISPLAY
        self.enable_live = bool(enable_live and self.has_display)
        self.lab2_mode = bool(lab2_mode)
        self.lab3_mode = bool(lab3_mode)

        # Lab 2 & Lab 3 dedicated dashboard state attributes
        self.lab2_cfg = {}
        self.lab3_cfg = {}
        self.fig_anim = None
        self.ax_anim = None
        self.ax_lab2_metrics = None
        self.ax_lab3_metrics_top = None
        self.ax_lab3_metrics_bot = None
        self.trajectory_lines = []
        self.robot_dots = []

        if not self.lab2_mode and not self.lab3_mode:
            self._init_standard_live_animation()

    def _init_standard_live_animation(self):
        """Original single-panel live animation setup (backward compatible with coursework)."""
        if self.enable_live:
            plt.ion()
        win_title = 'Live Swarm Kinematic Animation'
        if plt.fignum_exists(win_title):
            plt.close(win_title)
        self.fig_anim, self.ax_anim = plt.subplots(
            figsize=(9.5, 7.2), dpi=100, num=win_title
        )
        self.fig_anim.subplots_adjust(right=0.75)
        self.ax_anim.set_xlim(0, self.env_size_x)
        self.ax_anim.set_ylim(0, self.env_size_y)
        self.ax_anim.set_title('Live Swarm Kinematic Animation')
        self.ax_anim.set_xlabel('X Position (m)')
        self.ax_anim.set_ylabel('Y Position (m)')
        self.ax_anim.grid(True)

        if self.occupancy_map is not None:
            self.ax_anim.imshow(
                self.occupancy_map,
                extent=(0, self.env_size_x, 0, self.env_size_y),
                origin='lower',
                cmap='Greys',
                alpha=0.3
            )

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

        self.ax_anim.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), borderaxespad=0.)

    # ==========================================================================
    # LAB 2 DEDICATED VISUALISATION METHODS (Consensus Algorithms)
    # ==========================================================================
    def configure_lab2_consensus(
        self,
        adjacency: np.ndarray,
        scenario: str,
        graph_type: str,
        epsilon: float,
        max_steps: int,
        convergence_tol: float,
        initial_positions: np.ndarray,
        expected_eq: np.ndarray,
        spectral_info: dict = None,
        enable_live: bool = True,
    ):
        """
        Configure the visualizer for Lab 2 discrete-time consensus runs.
        """
        self._close_live_animation()
        self.lab2_mode = True
        self.lab3_mode = False
        self.enable_live = bool(enable_live and self.has_display)
        self.lab2_cfg = {
            'adjacency': np.asarray(adjacency, dtype=float),
            'scenario': str(scenario),
            'graph_type': str(graph_type),
            'epsilon': float(epsilon),
            'max_steps': int(max_steps),
            'convergence_tol': float(convergence_tol),
            'initial_positions': np.asarray(initial_positions, dtype=float),
            'expected_eq': np.asarray(expected_eq, dtype=float),
            'spectral_info': dict(spectral_info) if spectral_info else {},
        }

        if self.enable_live:
            plt.ion()
            win_title = 'Lab 2 Live Consensus Animation'
            if plt.fignum_exists(win_title):
                plt.close(win_title)
            self.fig_anim = plt.figure(num=win_title, figsize=(11.4, 5.4), dpi=100)
            self.fig_anim.clf()
            self.fig_anim.patch.set_facecolor('white')
            self.ax_anim = self.fig_anim.add_axes([0.065, 0.135, 0.420, 0.700])
            self.ax_lab2_metrics = self.fig_anim.add_axes([0.570, 0.135, 0.400, 0.700])

    @staticmethod
    def compute_theoretical_spectral_radius(adjacency: np.ndarray, epsilon: float, scenario: str = 'leaderless') -> float:
        """
        Compute the exact Lecture 3 discrete-time contraction factor rho:
          - leaderless      : rho = max_{i >= 2} |1 - eps * lam_i(L)|
          - leader_follower : rho = max_i |1 - eps * lam_i(L_FF)|
        """
        adj = np.asarray(adjacency, dtype=float)
        in_deg = np.sum(adj, axis=1)
        lap = np.diag(in_deg) - adj
        if scenario == 'leaderless':
            eigs = np.sort(np.linalg.eigvalsh(lap))
            nonzero = eigs[1:]
            return float(np.max(np.abs(1.0 - epsilon * nonzero))) if len(nonzero) > 0 else 0.0
        l_ff = lap[1:, 1:]
        eigs_ff = np.linalg.eigvals(l_ff)
        return float(np.max(np.abs(1.0 - epsilon * eigs_ff))) if len(eigs_ff) > 0 else 0.0

    def _draw_lab2_graph_edges(self, ax, positions: np.ndarray, adjacency: np.ndarray,
                               scenario: str, alpha: float = 0.72, lw: float = 1.6):
        """Draw undirected peer links and directed leader-to-follower arrows."""
        n = positions.shape[0]
        if scenario == 'leaderless':
            for i in range(n):
                for j in range(i + 1, n):
                    if adjacency[i, j] > 0:
                        ax.plot(
                            [positions[i, 0], positions[j, 0]],
                            [positions[i, 1], positions[j, 1]],
                            color=DARK_SLATE, linestyle='--', linewidth=lw,
                            alpha=alpha, zorder=2,
                        )
        else:
            for i in range(n):
                for j in range(n):
                    if adjacency[i, j] > 0:
                        if j in self.leader_indices:
                            p_src, p_dst = positions[j], positions[i]
                            vec = p_dst - p_src
                            dist = float(np.linalg.norm(vec))
                            if dist > 0.85:
                                u = vec / dist
                                ax.add_patch(FancyArrowPatch(
                                    p_src + 0.48 * u, p_dst - 0.45 * u,
                                    arrowstyle='-|>', mutation_scale=12,
                                    color=DARK_RED, linewidth=lw + 0.3,
                                    alpha=alpha, zorder=3,
                                ))
                        elif i < j and adjacency[j, i] > 0:
                            ax.plot(
                                [positions[i, 0], positions[j, 0]],
                                [positions[i, 1], positions[j, 1]],
                                color=DARK_SLATE, linestyle='--', linewidth=max(1.1, lw - 0.2),
                                alpha=alpha * 0.85, zorder=2,
                            )

    def _render_lab2_dashboard_axes(
        self,
        ax_arena,
        ax_metrics,
        step_k: int,
        current_states: np.ndarray,
        state_history: np.ndarray,
        disagreement_hist: np.ndarray,
        max_spread_hist: np.ndarray,
        centroid_drift_hist: np.ndarray,
        status_text: str = 'RUNNING',
    ):
        """Populate both axes of the Lab 2 2-panel dashboard (shared by live view & GIF export)."""
        cfg = self.lab2_cfg
        adj = cfg['adjacency']
        scenario = cfg['scenario']
        graph_type = cfg['graph_type']
        epsilon = cfg['epsilon']
        max_steps = cfg['max_steps']
        tol = cfg['convergence_tol']
        init_pos = cfg['initial_positions']
        eq = cfg['expected_eq']

        ax_arena.cla()
        ax_metrics.cla()

        # --- Left Panel: 2-D Consensus Arena ---
        ax_arena.set_facecolor('white')
        ax_arena.set_xlim(0.0, self.env_size_x)
        ax_arena.set_ylim(0.0, self.env_size_y)
        ax_arena.set_aspect('equal')
        ax_arena.set_xticks(np.arange(0, self.env_size_x + 0.1, 2.0))
        ax_arena.set_yticks(np.arange(0, self.env_size_y + 0.1, 2.0))
        ax_arena.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.8, zorder=0)

        self._draw_lab2_graph_edges(ax_arena, current_states, adj, scenario, alpha=0.68, lw=1.5)

        hist = np.asarray(state_history, dtype=float)
        for i in range(self.num_agents):
            is_leader = i in self.leader_indices
            col = DARK_RED if is_leader else LAB2_AGENT_COLORS[i % len(LAB2_AGENT_COLORS)]
            ax_arena.scatter(
                [init_pos[i, 0]], [init_pos[i, 1]],
                s=55, facecolors='white', edgecolors=col, linewidths=1.5, zorder=3,
            )
            if len(hist) > 1:
                ax_arena.plot(hist[:, i, 0], hist[:, i, 1], color=col, linewidth=1.9, alpha=0.85, zorder=4)

        live_centroid = np.mean(current_states, axis=0)
        eq_lbl = r'Initial avg $\bar{\mathbf{p}}[0]$' if scenario == 'leaderless' else r'Leader $\mathbf{p}_L$'
        ax_arena.scatter(
            [eq[0]], [eq[1]],
            marker='*', s=260, facecolor=DARK_GREEN, edgecolor=DARK_BLACK,
            linewidths=1.3, zorder=6, label=eq_lbl,
        )
        ax_arena.scatter(
            [live_centroid[0]], [live_centroid[1]],
            marker='D', s=65, facecolor='white', edgecolor=DARK_BROWN,
            linewidths=1.8, zorder=7, label=r'Live centroid $\bar{\mathbf{p}}[k]$',
        )

        for i in range(self.num_agents):
            is_leader = i in self.leader_indices
            col = DARK_RED if is_leader else LAB2_AGENT_COLORS[i % len(LAB2_AGENT_COLORS)]
            px, py = current_states[i]
            rad = 0.48 if is_leader else 0.42
            ax_arena.add_patch(Circle((px, py), rad, facecolor=col, edgecolor=DARK_BLACK, linewidth=1.5, zorder=8))
            lbl = f'L{i}' if is_leader else f'A{i}'
            ax_arena.text(px, py, lbl, ha='center', va='center',
                          fontsize=9.2, fontweight='bold', color='white', zorder=9)

        status_col = (
            DARK_RED if 'DIVERG' in status_text
            else (DARK_GREEN if 'CONVERG' in status_text else DARK_NAVY)
        )
        ax_arena.set_title(
            f"Arena ({scenario.replace('_', '-')}, graph={graph_type}, "
            rf"$\epsilon={epsilon:.2f}$)" + f"\nStep k = {step_k}/{max_steps}  |  Status: {status_text}",
            fontsize=11.0, fontweight='bold', color=status_col, pad=7,
        )
        ax_arena.set_xlabel('x (m)', fontsize=10.8, fontweight='bold', color=DARK_BLACK)
        ax_arena.set_ylabel('y (m)', fontsize=10.8, fontweight='bold', color=DARK_BLACK)
        ax_arena.tick_params(labelsize=10.0, colors=DARK_BLACK)
        for lbl in ax_arena.get_xticklabels() + ax_arena.get_yticklabels():
            lbl.set_fontweight('bold')
        for sp in ax_arena.spines.values():
            sp.set_edgecolor(DARK_BLACK)
            sp.set_linewidth(1.5)
        ax_arena.legend(loc='lower left', fontsize=9.5, frameon=True,
                        facecolor='white', edgecolor=DARK_NAVY)

        # --- Right Panel: Online Lecture 3 Consensus Metrics ---
        steps_x = np.arange(len(disagreement_hist))
        ax_metrics.set_facecolor('white')
        ax_metrics.plot(steps_x, disagreement_hist, color=DARK_BLUE, linewidth=2.4,
                        label=r'Disagreement $\Vert\delta[k]\Vert_F$ (m)')
        ax_metrics.plot(steps_x, max_spread_hist, color=DARK_BROWN, linestyle='--', linewidth=2.2,
                        label=r'Max spread $\max_i \Vert\mathbf{p}_i[k]-\mathbf{p}^*\Vert$')
        ax_metrics.plot(steps_x, centroid_drift_hist, color=DARK_GREEN, linestyle=':', linewidth=2.2,
                        label=r'Centroid drift $\Vert\bar{\mathbf{p}}[k]-\bar{\mathbf{p}}[0]\Vert$')
        ax_metrics.axhline(tol, color=DARK_RED, linestyle='-.', linewidth=1.4,
                           label=f'Tolerance ({tol:.2f} m)')

        y_top = max(
            1.2,
            float(np.max(disagreement_hist)) * 1.18 if len(disagreement_hist) > 0 else 1.2,
            float(np.max(centroid_drift_hist)) * 1.18 if len(centroid_drift_hist) > 0 else 1.2,
        )
        ax_metrics.set_xlim(0, max_steps)
        ax_metrics.set_ylim(-0.04 * y_top, min(y_top, 35.0))
        ax_metrics.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.8)
        cur_d = float(disagreement_hist[-1]) if len(disagreement_hist) > 0 else 0.0
        cur_s = float(max_spread_hist[-1]) if len(max_spread_hist) > 0 else 0.0
        ax_metrics.set_title(
            rf"Online Metrics: $\Vert\delta[k]\Vert_F = {cur_d:.2f}$ m  |  Max Spread $= {cur_s:.2f}$ m",
            fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=9,
        )
        ax_metrics.set_xlabel('Discrete iteration k', fontsize=10.8, fontweight='bold', color=DARK_BLACK)
        ax_metrics.set_ylabel('Distance / Error (m)', fontsize=10.8, fontweight='bold', color=DARK_BLACK)
        ax_metrics.tick_params(labelsize=10.0, colors=DARK_BLACK)
        for lbl in ax_metrics.get_xticklabels() + ax_metrics.get_yticklabels():
            lbl.set_fontweight('bold')
        for sp in ax_metrics.spines.values():
            sp.set_edgecolor(DARK_BLACK)
            sp.set_linewidth(1.5)
        ax_metrics.legend(loc='upper right', fontsize=9.5, frameon=True,
                          facecolor='white', edgecolor=DARK_NAVY)

    def update_lab2_animation_step(
        self,
        step_k: int,
        current_states: np.ndarray,
        state_history,
        disagreement_hist,
        max_spread_hist,
        centroid_drift_hist,
        status_text: str = 'RUNNING',
    ):
        """Update the live 2-panel Lab 2 consensus dashboard."""
        if not self.enable_live or self.fig_anim is None or self.ax_lab2_metrics is None:
            return
        if not plt.fignum_exists(self.fig_anim.number):
            self.fig_anim = None
            self.ax_anim = None
            self.ax_lab2_metrics = None
            return

        self._render_lab2_dashboard_axes(
            ax_arena=self.ax_anim,
            ax_metrics=self.ax_lab2_metrics,
            step_k=step_k,
            current_states=np.asarray(current_states, dtype=float),
            state_history=np.asarray(state_history, dtype=float),
            disagreement_hist=np.asarray(disagreement_hist, dtype=float),
            max_spread_hist=np.asarray(max_spread_hist, dtype=float),
            centroid_drift_hist=np.asarray(centroid_drift_hist, dtype=float),
            status_text=status_text,
        )
        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()
        plt.pause(0.005)

    def plot_lab2_consensus_metrics(
        self,
        state_history: np.ndarray,
        disagreement_hist: np.ndarray,
        max_spread_hist: np.ndarray,
        centroid_drift_hist: np.ndarray,
        converged_step: int = -1,
        diverged: bool = False,
        save_path: str = None,
        save_prompt: bool = False,
        show_plot: bool = True,
    ):
        """Generate the Lab 2 2x3 Consensus Performance Report."""
        self._close_live_animation()
        plt.ioff()

        win_title = 'Lab 2 Consensus Report'
        if plt.fignum_exists(win_title):
            plt.close(win_title)

        cfg = self.lab2_cfg
        adj = cfg['adjacency']
        scenario = cfg['scenario']
        graph_type = cfg['graph_type']
        epsilon = cfg['epsilon']
        tol = cfg['convergence_tol']
        init_pos = cfg['initial_positions']
        eq = cfg['expected_eq']
        spec = cfg.get('spectral_info', {})

        hist = np.asarray(state_history, dtype=float)
        dis = np.asarray(disagreement_hist, dtype=float)
        spr = np.asarray(max_spread_hist, dtype=float)
        drift = np.asarray(centroid_drift_hist, dtype=float)
        steps_x = np.arange(len(hist))

        rho = self.compute_theoretical_spectral_radius(adj, epsilon, scenario)
        eps_max = float(spec.get('epsilon_max_theory', 0.0))

        fig, axs = plt.subplots(2, 3, figsize=(12.8, 7.6), dpi=100, num=win_title)
        fig.patch.set_facecolor('white')

        conv_txt = (
            r'DIVERGED ($\epsilon > 2/\lambda_{\max}$)' if diverged
            else (f'Converged at k = {converged_step}' if converged_step >= 0 else 'Not yet converged')
        )
        fig.suptitle(
            f"Lab 2 Consensus Report — {scenario.replace('_', ' ').title()}  |  "
            f"Graph: {graph_type.upper()}  |  "
            rf"$\epsilon = {epsilon:.3f}\;(\epsilon_{{\max}} = {eps_max:.3f})$  |  {conv_txt}",
            fontsize=13.2, fontweight='bold', color=DARK_RED if diverged else DARK_BLACK, y=0.972,
        )

        # --- (0, 0): 2-D Trajectories & Initial Graph Topology ---
        ax = axs[0, 0]
        ax.set_facecolor('white')
        ax.set_xlim(0.0, self.env_size_x)
        ax.set_ylim(0.0, self.env_size_y)
        ax.set_aspect('equal')
        ax.set_xticks(np.arange(0, self.env_size_x + 0.1, 2.0))
        ax.set_yticks(np.arange(0, self.env_size_y + 0.1, 2.0))
        ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)
        self._draw_lab2_graph_edges(ax, init_pos, adj, scenario, alpha=0.38, lw=1.3)

        for i in range(self.num_agents):
            is_leader = i in self.leader_indices
            col = DARK_RED if is_leader else LAB2_AGENT_COLORS[i % len(LAB2_AGENT_COLORS)]
            ax.plot(hist[:, i, 0], hist[:, i, 1], color=col, linewidth=1.9, zorder=4)
            ax.scatter([init_pos[i, 0]], [init_pos[i, 1]], s=55, facecolors='white',
                       edgecolors=col, linewidths=1.5, zorder=5)
            ax.scatter([hist[-1, i, 0]], [hist[-1, i, 1]], s=55, color=col,
                       edgecolor=DARK_BLACK, zorder=6)
            lbl = f'L{i}' if is_leader else f'A{i}'
            ax.text(init_pos[i, 0], init_pos[i, 1] + 0.42, lbl, ha='center', va='bottom',
                    fontsize=9.5, fontweight='bold', color=col, zorder=7)

        ax.scatter([eq[0]], [eq[1]], marker='*', s=240, facecolor=DARK_GREEN,
                   edgecolor=DARK_BLACK, linewidths=1.2, zorder=8)
        ax.set_title('(a) 2-D Trajectories & Graph', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('x (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel('y (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)

        for col_idx, dim_idx, title_str, ylabel_str in [
            (1, 0, '(b) X-Coordinate Convergence', 'x (m)'),
            (2, 1, '(c) Y-Coordinate Convergence', 'y (m)'),
        ]:
            ax = axs[0, col_idx]
            ax.set_facecolor('white')
            for i in range(self.num_agents):
                is_leader = i in self.leader_indices
                col = DARK_RED if is_leader else LAB2_AGENT_COLORS[i % len(LAB2_AGENT_COLORS)]
                ax.plot(steps_x, hist[:, i, dim_idx], color=col,
                        linewidth=2.2 if is_leader else 1.7,
                        linestyle='--' if is_leader else '-')
            ax.axhline(eq[dim_idx], color=DARK_GREEN, linestyle=':', linewidth=1.8,
                       label=rf'Target ${ylabel_str[0]}^* = {eq[dim_idx]:.2f}$ m')
            ax.set_xlim(0, max(1, len(hist) - 1))
            ax.set_title(title_str, fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax.set_xlabel('Discrete iteration k', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
            ax.set_ylabel(ylabel_str, fontsize=10.2, fontweight='bold', color=DARK_BLACK)
            ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)
            ax.legend(loc='best', fontsize=9.2, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        ax = axs[1, 0]
        ax.set_facecolor('white')
        eps_floor = 1e-4
        ax.semilogy(steps_x, np.maximum(dis, eps_floor), color=DARK_BLUE, linewidth=2.3,
                    label=r'Measured $\Vert\delta[k]\Vert_F$')
        if len(dis) > 0 and dis[0] > eps_floor and rho > 0.0:
            env = np.clip(dis[0] * (rho ** steps_x), eps_floor, 1e4)
            ax.semilogy(steps_x, env, color=DARK_RED, linestyle='-.', linewidth=2.0,
                        label=rf'Theory $\Vert\delta[0]\Vert\,\rho^k$ ($\rho={rho:.3f}$)')
        ax.axhline(tol, color=DARK_GRAY, linestyle=':', linewidth=1.4, label=f'Tol ({tol:.2f} m)')
        ax.set_xlim(0, max(1, len(hist) - 1))
        ax.set_ylim(1e-3, max(30.0, float(np.max(dis)) * 2.0))
        ax.set_title('(d) Disagreement Decay (Log Scale)', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Discrete iteration k', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel(r'$\Vert\delta[k]\Vert_F$ (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.grid(True, which='both', linestyle=':', color=DARK_GRAY, alpha=0.32, linewidth=0.75)
        ax.legend(loc='best', fontsize=9.0, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        ax = axs[1, 1]
        ax.set_facecolor('white')
        ax.plot(steps_x, spr, color=DARK_BROWN, linewidth=2.3,
                label=r'Max spread $\max_i \Vert\mathbf{p}_i[k]-\mathbf{p}^*\Vert$')
        ax.axhline(tol, color=DARK_RED, linestyle='--', linewidth=1.6,
                   label=f'Convergence tol ({tol:.2f} m)')
        if converged_step >= 0 and converged_step < len(spr):
            ax.axvline(converged_step, color=DARK_GREEN, linestyle=':', linewidth=1.6)
            ax.scatter([converged_step], [spr[converged_step]], s=80,
                       facecolor=DARK_GREEN, edgecolor=DARK_BLACK, zorder=6,
                       label=f'Converged (k = {converged_step})')
        ax.set_xlim(0, max(1, len(hist) - 1))
        ax.set_ylim(-0.05 * max(1.0, float(np.max(spr))), min(max(1.0, float(np.max(spr)) * 1.15), 40.0))
        ax.set_title('(e) Maximum Team Spread', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Discrete iteration k', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel('Max distance to eq. (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)
        ax.legend(loc='best', fontsize=9.0, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        ax = axs[1, 2]
        ax.set_facecolor('white')
        ax.plot(steps_x, drift, color=DARK_GREEN, linewidth=2.3,
                label=r'$\Vert\bar{\mathbf{p}}[k] - \bar{\mathbf{p}}[0]\Vert$')
        drift_note = (
            'Undirected graph:\ncentroid stays invariant (near 0)'
            if scenario == 'leaderless'
            else 'Directed leader pull:\ncentroid steers toward L0'
        )
        y_dr_max = max(0.25, float(np.max(drift)) * 1.25)
        ax.set_xlim(0, max(1, len(hist) - 1))
        ax.set_ylim(-0.05 * y_dr_max, y_dr_max)
        ax.text(
            0.96, 0.50, drift_note, transform=ax.transAxes,
            ha='right', va='center', fontsize=9.2, fontweight='bold', color=DARK_GREEN,
            bbox=dict(boxstyle='round,pad=0.20', facecolor='white', edgecolor=DARK_GREEN, lw=1.2),
        )
        ax.set_title('(f) Team Centroid Shift', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Discrete iteration k', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel('Centroid shift (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)
        ax.legend(loc='upper left', fontsize=9.2, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        for ax in axs.flat:
            ax.tick_params(labelsize=9.5, colors=DARK_BLACK)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight('bold')
            for sp in ax.spines.values():
                sp.set_edgecolor(DARK_BLACK)
                sp.set_linewidth(1.5)

        agent_handles = []
        for i in range(self.num_agents):
            is_leader = i in self.leader_indices
            col = DARK_RED if is_leader else LAB2_AGENT_COLORS[i % len(LAB2_AGENT_COLORS)]
            lbl = f'Leader L{i}' if is_leader else f'Agent A{i}'
            agent_handles.append(mlines.Line2D([], [], color=col, linewidth=2.2, label=lbl))
        agent_handles.append(
            mlines.Line2D([], [], color=DARK_GREEN, marker='*', linestyle='None',
                          markersize=10, markeredgecolor=DARK_BLACK,
                          label=r'Equilibrium $\bar{\mathbf{p}}[0]$' if scenario == 'leaderless' else r'Leader $\mathbf{p}_L$')
        )
        fig.legend(
            handles=agent_handles, loc='lower center', bbox_to_anchor=(0.50, 0.012),
            ncol=min(len(agent_handles), 7), frameon=True, facecolor='white',
            edgecolor=DARK_NAVY, fontsize=9.8, columnspacing=1.2,
        )

        fig.subplots_adjust(left=0.062, right=0.975, bottom=0.125, top=0.895, wspace=0.28, hspace=0.38)

        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            fig.savefig(save_path, dpi=240, facecolor='white')

        if save_prompt and self.has_display:
            self._prompt_save_figure(fig, default_filename=save_path or 'lab2_consensus_report.png')

        if show_plot and self.has_display:
            fig.canvas.draw()
            plt.show(block=True)
        plt.close(fig)

    @staticmethod
    def plot_lab2_topology_comparison(
        runs: list,
        save_path: str = 'results/lab2_topology_comparison.png',
        show_plot: bool = False,
    ):
        """Multi-run comparison figure for Lab 2 Part 3 & Part 5."""
        if not runs:
            raise ValueError("`runs` list cannot be empty.")

        plt.ioff()
        win_title = 'Lab 2 Topology Comparison'
        if plt.fignum_exists(win_title):
            plt.close(win_title)

        scenario = str(runs[0]['scenario'])
        epsilon = float(runs[0]['epsilon'])
        tol = float(runs[0].get('convergence_tol', 0.05))
        order = ['path', 'ring', 'star', 'complete']
        runs_sorted = sorted(
            runs,
            key=lambda r: order.index(str(r['graph_type'])) if str(r['graph_type']) in order else 99,
        )

        fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.7), dpi=100, num=win_title)
        fig.patch.set_facecolor('white')
        fig.suptitle(
            f"Lab 2 Topology Performance Comparison — {scenario.replace('_', ' ').title()}  "
            rf"($\epsilon = {epsilon:.2f}$, identical initial positions)",
            fontsize=13.0, fontweight='bold', color=DARK_BLACK, y=0.960,
        )

        ax_dis, ax_spr, ax_bar = axs
        eps_floor = 1e-4
        max_k = max(len(r['disagreement_hist']) - 1 for r in runs_sorted)

        bar_labels, bar_steps, bar_colors = [], [], []

        for r in runs_sorted:
            g = str(r['graph_type'])
            col, ls, mk, nice = LAB2_GRAPH_STYLES.get(g, (DARK_NAVY, '-', 'o', g.title()))
            dis = np.asarray(r['disagreement_hist'], dtype=float)
            spr = np.asarray(r['max_spread_hist'], dtype=float)
            kx = np.arange(len(dis))
            lam = float(r['lambda_2']) if scenario == 'leaderless' else float(r['lambda_min_ff'])
            lam_sym = r'\lambda_2' if scenario == 'leaderless' else r'\lambda_{\min}'
            lbl = f"{nice} (" + rf"${lam_sym}={lam:.2f}$)"

            ax_dis.semilogy(kx, np.maximum(dis, eps_floor), color=col, linestyle=ls,
                            linewidth=2.3, marker=mk, markevery=max(1, len(kx) // 8),
                            markersize=5.5, label=lbl)
            ax_spr.plot(kx, spr, color=col, linestyle=ls, linewidth=2.2,
                        marker=mk, markevery=max(1, len(kx) // 8), markersize=5.5, label=lbl)

            c_step = int(r['converged_step'])
            bar_labels.append(g.upper())
            bar_steps.append(c_step if c_step >= 0 else len(dis) - 1)
            bar_colors.append(col)

        ax_dis.axhline(tol, color=DARK_RED, linestyle=':', linewidth=1.4)
        ax_dis.set_xlim(0, max_k)
        ax_dis.set_ylim(1e-3, 30.0)
        ax_dis.set_title('(a) Disagreement Decay (Log Scale)', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_dis.set_xlabel('Discrete iteration k', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_dis.set_ylabel(r'$\Vert\delta[k]\Vert_F$ (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_dis.grid(True, which='both', linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)

        ax_spr.axhline(tol, color=DARK_RED, linestyle=':', linewidth=1.4, label=f'Tol ({tol:.2f} m)')
        ax_spr.set_xlim(0, max_k)
        ax_spr.set_ylim(bottom=-0.2)
        ax_spr.set_title('(b) Maximum Team Spread', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_spr.set_xlabel('Discrete iteration k', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_spr.set_ylabel('Max distance to eq. (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_spr.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)

        x_pos = np.arange(len(bar_labels))
        bars = ax_bar.bar(x_pos, bar_steps, width=0.55, color=bar_colors, edgecolor=DARK_BLACK, linewidth=1.4, zorder=3)
        for bar, r, stp in zip(bars, runs_sorted, bar_steps):
            c_step = int(r['converged_step'])
            txt = f"k={stp}" if c_step >= 0 else f">{stp}"
            ax_bar.text(bar.get_x() + bar.get_width() / 2.0, stp + max(2.0, 0.03 * max_k),
                        txt, ha='center', va='bottom', fontsize=9.8, fontweight='bold', color=DARK_BLACK)

        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(bar_labels)
        ax_bar.set_ylim(0, max(bar_steps) * 1.24 + 5)
        ax_bar.set_title('(c) Iterations to Converge', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_bar.set_xlabel('Communication Graph', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_bar.set_ylabel(f'Steps k (spread <= {tol:.2f} m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_bar.grid(True, axis='y', linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75, zorder=0)

        for ax in axs:
            ax.set_facecolor('white')
            ax.tick_params(labelsize=9.5, colors=DARK_BLACK)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight('bold')
            for sp in ax.spines.values():
                sp.set_edgecolor(DARK_BLACK)
                sp.set_linewidth(1.5)

        handles, labels = ax_dis.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc='lower center', bbox_to_anchor=(0.50, 0.015),
            ncol=min(4, len(handles)), frameon=True, facecolor='white',
            edgecolor=DARK_NAVY, fontsize=9.5, columnspacing=1.2,
        )

        fig.subplots_adjust(left=0.065, right=0.975, bottom=0.225, top=0.840, wspace=0.28)
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=240, facecolor='white')
        if show_plot and _HAS_DISPLAY:
            plt.show(block=True)
        plt.close(fig)

    @staticmethod
    def plot_lab2_epsilon_sensitivity(
        runs: list,
        save_path: str = 'results/lab2_epsilon_sensitivity.png',
        show_plot: bool = False,
    ):
        """Multi-run sensitivity analysis figure for Lab 2 Part 4 (Step-Size Sweep)."""
        if not runs:
            raise ValueError("`runs` list cannot be empty.")

        plt.ioff()
        win_title = 'Lab 2 Step-Size Sensitivity'
        if plt.fignum_exists(win_title):
            plt.close(win_title)

        runs_sorted = sorted(runs, key=lambda r: float(r['epsilon']))
        scenario = str(runs_sorted[0]['scenario'])
        graph_type = str(runs_sorted[0]['graph_type'])
        adj = np.asarray(runs_sorted[0]['adjacency'], dtype=float)
        tol = float(runs_sorted[0].get('convergence_tol', 0.05))
        eps_safe = float(runs_sorted[0].get('epsilon_safe_bound', 0.0))
        eps_max = float(runs_sorted[0].get('epsilon_max_theory', 0.0))

        curve_styles = [
            (DARK_BROWN,  ':',  'o'),
            (DARK_BLUE,   '-',  's'),
            (DARK_GREEN,  '--', '^'),
            (DARK_PURPLE, '-.', 'D'),
            (DARK_RED,    '-',  'X'),
        ]

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=100, num=win_title)
        fig.patch.set_facecolor('white')
        fig.suptitle(
            f"Lab 2 Step-Size Sensitivity — {scenario.replace('_', ' ').title()} | "
            f"Graph: {graph_type.upper()}  "
            rf"($1/d_{{\max}}={eps_safe:.2f},\; 2/\lambda_{{\max}}={eps_max:.3f}$)",
            fontsize=12.8, fontweight='bold', color=DARK_BLACK, y=0.960,
        )

        eps_floor = 1e-4
        max_k = max(len(r['disagreement_hist']) - 1 for r in runs_sorted)

        ax_l.set_facecolor('white')
        for idx, r in enumerate(runs_sorted):
            ep = float(r['epsilon'])
            dis = np.asarray(r['disagreement_hist'], dtype=float)
            div = bool(r['diverged'])
            c_step = int(r['converged_step'])
            col, ls, mk = curve_styles[idx % len(curve_styles)]
            if div:
                col = DARK_RED
            tag = 'DIVERGED' if div else (f'k={c_step}' if c_step >= 0 else 'slow')
            ax_l.semilogy(
                np.arange(len(dis)), np.maximum(dis, eps_floor),
                color=col, linestyle=ls, linewidth=2.3, marker=mk,
                markevery=max(2, len(dis) // 6), markersize=5.8,
                label=rf"$\epsilon = {ep:.2f}$ ({tag})",
            )

        ax_l.axhline(tol, color=DARK_GRAY, linestyle=':', linewidth=1.4, label=f'Tol ({tol:.2f} m)')
        ax_l.set_xlim(0, max_k)
        ax_l.set_ylim(1e-3, 120.0)
        ax_l.set_title(r'(a) Disagreement Norm $\Vert\delta[k]\Vert_F$ Across $\epsilon$',
                       fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_l.set_xlabel('Discrete iteration k', fontsize=10.4, fontweight='bold', color=DARK_BLACK)
        ax_l.set_ylabel(r'$\Vert\delta[k]\Vert_F$ (m, log scale)', fontsize=10.4, fontweight='bold', color=DARK_BLACK)
        ax_l.grid(True, which='both', linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)
        ax_l.legend(loc='best', fontsize=9.2, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        ax_r.set_facecolor('white')
        eps_hi = max(eps_max * 1.35, max(float(r['epsilon']) for r in runs_sorted) * 1.12)
        eps_grid = np.linspace(0.005, eps_hi, 300)
        rho_grid = np.array([
            EnvironmentVisualizer.compute_theoretical_spectral_radius(adj, float(e), scenario)
            for e in eps_grid
        ])

        ax_r.plot(eps_grid, rho_grid, color=DARK_NAVY, linewidth=2.4, label=r'Theory spectral radius $\rho(\epsilon)$')
        ax_r.axhline(1.0, color=DARK_RED, linestyle='--', linewidth=1.8, label=r'Stability limit ($\rho = 1$)')

        if eps_max > 0.0 and eps_max < eps_hi:
            ax_r.axvline(eps_max, color=DARK_RED, linestyle=':', linewidth=1.8)
            ax_r.axvspan(eps_max, eps_hi, facecolor='none', edgecolor=DARK_RED, hatch='///', alpha=0.22, zorder=0)
            ax_r.text(
                eps_max + 0.015, 0.25,
                'Unstable\n' + rf'$\epsilon > 2/\lambda_{{\max}}$',
                ha='left', va='center', fontsize=9.5, fontweight='bold', color=DARK_RED,
                bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor=DARK_RED, lw=1.2),
            )
        if eps_safe > 0.0:
            ax_r.axvline(eps_safe, color=DARK_GREEN, linestyle='-.', linewidth=1.6,
                         label=rf'Conservative $1/d_{{\max}}={eps_safe:.2f}$')

        for r in runs_sorted:
            ep = float(r['epsilon'])
            div = bool(r['diverged'])
            rho_pt = EnvironmentVisualizer.compute_theoretical_spectral_radius(adj, ep, scenario)
            col = DARK_RED if div else DARK_BLUE
            mk = 'X' if div else 'o'
            ax_r.scatter([ep], [rho_pt], s=100, facecolor=col, edgecolor=DARK_BLACK,
                         marker=mk, linewidths=1.3, zorder=6)
            ax_r.text(ep, rho_pt + 0.06, f"{ep:.2f}", ha='center', va='bottom',
                      fontsize=9.5, fontweight='bold', color=col, zorder=7)

        ax_r.set_xlim(0.0, eps_hi)
        ax_r.set_ylim(0.0, max(1.45, float(np.max(rho_grid)) * 1.08))
        ax_r.set_title(r'(b) Spectral Contraction $\rho(\epsilon)$ & Stability Bound',
                       fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_r.set_xlabel(r'Consensus step size $\epsilon$', fontsize=10.4, fontweight='bold', color=DARK_BLACK)
        ax_r.set_ylabel(r'Contraction factor $\rho(\epsilon)$', fontsize=10.4, fontweight='bold', color=DARK_BLACK)
        ax_r.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75)
        ax_r.legend(loc='upper left', fontsize=9.2, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        for ax in (ax_l, ax_r):
            ax.tick_params(labelsize=9.5, colors=DARK_BLACK)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight('bold')
            for sp in ax.spines.values():
                sp.set_edgecolor(DARK_BLACK)
                sp.set_linewidth(1.5)

        fig.subplots_adjust(left=0.072, right=0.975, bottom=0.145, top=0.840, wspace=0.24)
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=240, facecolor='white')
        if show_plot and _HAS_DISPLAY:
            plt.show(block=True)
        plt.close(fig)

    def export_lab2_gif(
        self,
        state_history: np.ndarray,
        disagreement_hist: np.ndarray,
        max_spread_hist: np.ndarray,
        centroid_drift_hist: np.ndarray,
        converged_step: int = -1,
        diverged: bool = False,
        gif_path: str = 'results/lab2_consensus.gif',
        stride: int = 2,
        fps: float = 8.0,
        dpi: int = 110,
    ):
        """Render an offline 2-panel animated GIF of a Lab 2 consensus run."""
        if not _HAS_PIL:
            raise ImportError("Pillow (PIL) is required to export GIFs. Install with `pip3 install pillow`.")

        hist = np.asarray(state_history, dtype=float)
        dis = np.asarray(disagreement_hist, dtype=float)
        spr = np.asarray(max_spread_hist, dtype=float)
        drift = np.asarray(centroid_drift_hist, dtype=float)
        total_frames = len(hist)
        sample_ks = sorted(set(list(range(0, total_frames, max(1, stride))) + [total_frames - 1]))

        fig = plt.figure(figsize=(11.4, 5.4), dpi=dpi)
        fig.patch.set_facecolor('white')
        ax_arena = fig.add_axes([0.065, 0.135, 0.420, 0.700])
        ax_met = fig.add_axes([0.570, 0.135, 0.400, 0.700])

        frames = []
        durations = []
        frame_ms = int(round(1000.0 / max(1.0, fps)))

        for k in sample_ks:
            if diverged and k == total_frames - 1:
                status = 'DIVERGED'
            elif converged_step >= 0 and k >= converged_step:
                status = f'CONVERGED (k={converged_step})'
            else:
                status = 'RUNNING'

            self._render_lab2_dashboard_axes(
                ax_arena=ax_arena,
                ax_metrics=ax_met,
                step_k=k,
                current_states=hist[k],
                state_history=hist[:k + 1],
                disagreement_hist=dis[:k + 1],
                max_spread_hist=spr[:k + 1],
                centroid_drift_hist=drift[:k + 1],
                status_text=status,
            )
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            im = Image.fromarray(buf[:, :, :3].copy()).convert('P', palette=Image.ADAPTIVE, colors=256)
            frames.append(im)
            durations.append(1200 if k in (0, total_frames - 1) else frame_ms)

        plt.close(fig)
        os.makedirs(os.path.dirname(gif_path) or '.', exist_ok=True)
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=False,
        )
        return gif_path

    # ==========================================================================
    # LAB 3 DEDICATED VISUALISATION METHODS (Flocking & Formation Control)
    # ==========================================================================
    def configure_lab3_formation(
        self,
        adjacency: np.ndarray,
        scenario: str,
        network_type: str,
        controller_name: str,
        target_positions: np.ndarray = None,
        leader_indices: list = None,
        safe_dist: float = 2.0,
        target_angle_deg: float = 30.0,
        max_time: float = 40.0,
        control_params: dict = None,
        enable_live: bool = True,
    ):
        """
        Configure the visualizer for Lab 3 3-DoF unicycle flocking & formation runs:
          - Left panel: 2-D warehouse/arena with communication links, 3-DoF unicycle
            heading arrows (x_dot = v*sin(theta), y_dot = v*cos(theta)), trails,
            and target formation slots (for `leader_follower`).
          - Right panels (stacked): Online Alignment (psi) & Cohesiveness (D),
            plus Formation Error / Control Effort (F_T).
        """
        self._close_live_animation()
        self.lab2_mode = False
        self.lab3_mode = True
        self.enable_live = bool(enable_live and self.has_display)
        if leader_indices is not None:
            self.leader_indices = list(leader_indices)

        tgt_arr = None
        if target_positions is not None and len(target_positions) > 0:
            tgt_arr = np.asarray(target_positions, dtype=float)

        self.lab3_cfg = {
            'adjacency': np.asarray(adjacency, dtype=float),
            'scenario': str(scenario),
            'network_type': str(network_type),
            'controller_name': str(controller_name),
            'target_positions': tgt_arr,
            'safe_dist': float(safe_dist),
            'target_angle_deg': float(target_angle_deg) if target_angle_deg is not None else 30.0,
            'max_time': float(max_time),
            'control_params': dict(control_params) if control_params else {},
        }

        if self.enable_live:
            plt.ion()
            win_title = 'Lab 3 Live Formation & Flocking Animation'
            if plt.fignum_exists(win_title):
                plt.close(win_title)
            self.fig_anim = plt.figure(num=win_title, figsize=(11.8, 5.8), dpi=96)
            self.fig_anim.clf()
            self.fig_anim.patch.set_facecolor('white')
            self.ax_anim = self.fig_anim.add_axes([0.058, 0.120, 0.435, 0.745])
            self.ax_lab3_metrics_top = self.fig_anim.add_axes([0.568, 0.535, 0.405, 0.330])
            self.ax_lab3_metrics_bot = self.fig_anim.add_axes([0.568, 0.120, 0.405, 0.320])

    @staticmethod
    def _style_lab3_ax(ax):
        """Apply crisp light-mode styling to Lab 3 axes."""
        ax.set_facecolor('white')
        ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.8)
        ax.tick_params(labelsize=9.4, colors=DARK_BLACK)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')
        for sp in ax.spines.values():
            sp.set_edgecolor(DARK_BLACK)
            sp.set_linewidth(1.45)

    def _draw_lab3_arena_frame(
        self,
        ax,
        current_states: np.ndarray,
        state_history: np.ndarray,
        adjacency: np.ndarray,
        target_positions: np.ndarray = None,
        scenario: str = 'flocking',
        target_angle_deg: float = 30.0,
        trail_len: int = 80,
        show_agent_ids: bool = True,
        title_text: str = '',
    ):
        """Render a single 3-DoF unicycle formation/flocking frame onto `ax`."""
        ax.cla()
        ax.set_facecolor('#F8FAFC')
        ax.set_xlim(0.0, self.env_size_x)
        ax.set_ylim(0.0, self.env_size_y)
        ax.set_aspect('equal')
        step_tick = 4.0 if self.env_size_x >= 16.0 else 2.0
        ax.set_xticks(np.arange(0.0, self.env_size_x + 0.1, step_tick))
        ax.set_yticks(np.arange(0.0, self.env_size_y + 0.1, step_tick))
        ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.75, zorder=0)

        pos = np.asarray(current_states[:, :2], dtype=float)
        headings = (
            np.asarray(current_states[:, 2], dtype=float)
            if current_states.shape[1] >= 3
            else np.zeros(len(pos), dtype=float)
        )
        n = len(pos)
        leader_set = set(self.leader_indices)

        # 1. Undirected communication graph edges
        if adjacency is not None and adjacency.shape[0] == n:
            is_dense = (np.sum(adjacency > 0) > n * 5)
            edge_alpha = 0.12 if is_dense else 0.45
            edge_lw = 0.75 if is_dense else 1.25
            for i in range(n):
                for j in range(i + 1, n):
                    if adjacency[i, j] > 0 or adjacency[j, i] > 0:
                        ax.plot(
                            [pos[i, 0], pos[j, 0]],
                            [pos[i, 1], pos[j, 1]],
                            color=DARK_TEAL if scenario == 'leader_follower' else DARK_SLATE,
                            linestyle='--', linewidth=edge_lw, alpha=edge_alpha, zorder=1,
                        )

        # 2. Target geometric formation slots (leader_follower)
        if scenario == 'leader_follower' and target_positions is not None and len(target_positions) == n:
            rot_tri = (3, 0, 90.0 - float(target_angle_deg))
            l_drawn, f_drawn = False, False
            for i, tp in enumerate(target_positions):
                if i in leader_set:
                    ax.scatter(
                        tp[0], tp[1], s=125, c='#BBF7D0', edgecolors=DARK_GREEN,
                        linewidths=1.2, marker=rot_tri, zorder=2,
                        label='Target (Leader)' if not l_drawn else '',
                    )
                    l_drawn = True
                else:
                    ax.scatter(
                        tp[0], tp[1], s=85, c='#DBEAFE', edgecolors=DARK_BLUE,
                        linewidths=0.9, marker=rot_tri, zorder=2,
                        label='Target (Follower)' if not f_drawn else '',
                    )
                    f_drawn = True

        # 3. Recent trajectory trails
        hist = np.asarray(state_history, dtype=float)
        if hist.ndim == 3 and len(hist) > 1:
            tail = hist[-trail_len:] if trail_len is not None else hist
            for i in range(n):
                col = DARK_RED if i in leader_set else self.agent_colors[i % len(self.agent_colors)]
                ax.plot(tail[:, i, 0], tail[:, i, 1], color=col, linewidth=1.35, alpha=0.55, zorder=3)

        # 4. 3-DoF unicycle heading arrows (x_dot = v*sin(theta), y_dot = v*cos(theta))
        arrow_len = 0.85
        dx = arrow_len * np.sin(headings)
        dy = arrow_len * np.cos(headings)
        l_dot, f_dot = False, False
        for i in range(n):
            is_l = i in leader_set
            fc = DARK_RED if is_l else DARK_BLUE
            ax.scatter(
                pos[i, 0], pos[i, 1],
                s=95 if is_l else 58,
                marker='*' if is_l else 'o',
                facecolor=fc, edgecolor=DARK_BLACK, linewidths=0.9, zorder=5,
                label=('Leader' if not l_dot else '') if is_l else ('Follower / Agent' if not f_dot else ''),
            )
            if is_l:
                l_dot = True
            else:
                f_dot = True
            ax.arrow(
                pos[i, 0], pos[i, 1], dx[i], dy[i],
                head_width=0.28, head_length=0.26, fc=fc, ec=DARK_BLACK,
                linewidth=0.7, length_includes_head=True, zorder=6,
            )
            if show_agent_ids and n <= 20:
                ax.text(pos[i, 0] + 0.25, pos[i, 1] + 0.22, f'L{i}' if is_l else f'{i}',
                        fontsize=7.8, fontweight='bold', color=DARK_BLACK, zorder=7)

        # 5. Live swarm centroid
        centroid = np.mean(pos, axis=0)
        ax.scatter(
            [centroid[0]], [centroid[1]],
            marker='D', s=52, facecolor='white', edgecolor=DARK_BROWN,
            linewidths=1.6, zorder=7, label='Swarm Centroid',
        )

        ax.set_title(title_text, fontsize=10.6, fontweight='bold', color=DARK_NAVY, pad=6)
        ax.set_xlabel('x (m)', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel('y (m)', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        ax.tick_params(labelsize=9.2, colors=DARK_BLACK)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')
        for sp in ax.spines.values():
            sp.set_edgecolor(DARK_BLACK)
            sp.set_linewidth(1.5)
        ax.legend(loc='lower left', fontsize=7.4, frameon=True, facecolor='white', framealpha=0.92,
                  edgecolor=DARK_NAVY, ncol=2, columnspacing=0.65, handletextpad=0.35, borderpad=0.3)

    def _render_lab3_dashboard_axes(
        self,
        ax_arena,
        ax_top,
        ax_bot,
        t_hist: np.ndarray,
        state_history: np.ndarray,
        alignment_hist: np.ndarray,
        cohesiveness_hist: np.ndarray,
        force_hist: np.ndarray,
        pos_err_hist: np.ndarray = None,
        status_text: str = 'RUNNING',
    ):
        """Render the 3-axis Lab 3 live/GIF dashboard (Arena + Alignment/Cohesion + Error/Force)."""
        cfg = self.lab3_cfg
        t_now = float(t_hist[-1]) if len(t_hist) > 0 else 0.0
        t_max = max(float(cfg.get('max_time', 40.0)), t_now, 1.0)
        scenario = cfg.get('scenario', 'flocking')
        net = cfg.get('network_type', 'proximity_conditioned')
        ctrl = cfg.get('controller_name', 'flocking')

        title_arena = (
            f"Lab 3: {scenario.replace('_', ' ').title()} [{ctrl}] | {net.replace('_', ' ')}\n"
            f"t = {t_now:5.1f} / {t_max:.0f} s  |  Status: {status_text}"
        )
        self._draw_lab3_arena_frame(
            ax=ax_arena,
            current_states=state_history[-1],
            state_history=state_history,
            adjacency=cfg.get('adjacency'),
            target_positions=cfg.get('target_positions'),
            scenario=scenario,
            target_angle_deg=cfg.get('target_angle_deg', 30.0),
            trail_len=70,
            show_agent_ids=True,
            title_text=title_arena,
        )

        # Top-right: Alignment (psi) and Cohesiveness (D)
        ax_top.cla()
        ax_top.plot(t_hist, alignment_hist, color=DARK_GREEN, linewidth=2.2, label=r'Alignment $\psi(t)$')
        ax_top.plot(t_hist, cohesiveness_hist, color=DARK_BLUE, linestyle='--', linewidth=2.0, label=r'Cohesiveness $D(t)$')
        ax_top.axhline(0.95, color=DARK_TEAL, linestyle=':', linewidth=1.2)
        ax_top.set_xlim(0.0, t_max)
        y_top_max = max(1.15, float(np.max(cohesiveness_hist)) * 1.15 if len(cohesiveness_hist) else 1.15)
        ax_top.set_ylim(-0.04, min(2.5, y_top_max))
        cur_psi = float(alignment_hist[-1]) if len(alignment_hist) else 0.0
        cur_d = float(cohesiveness_hist[-1]) if len(cohesiveness_hist) else 0.0
        ax_top.set_title(rf"Alignment $\psi={cur_psi:.2f}$  |  Cohesiveness $D={cur_d:.2f}$",
                         fontsize=10.4, fontweight='bold', color=DARK_BLACK, pad=5)
        ax_top.set_ylabel('Index', fontsize=9.8, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax_top)
        ax_top.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        # Bottom-right: Formation Error (leader-follower) or Total Control Force F_T
        ax_bot.cla()
        if scenario == 'leader_follower' and pos_err_hist is not None and len(pos_err_hist) == len(t_hist):
            ax_bot.plot(t_hist, pos_err_hist, color=DARK_RED, linewidth=2.2, label='Mean Pos Error (m)')
            cur_e = float(pos_err_hist[-1])
            ax_bot.set_title(f"Formation Tracking Error = {cur_e:.2f} m",
                             fontsize=10.4, fontweight='bold', color=DARK_BLACK, pad=5)
            ax_bot.set_ylabel('Error (m)', fontsize=9.8, fontweight='bold', color=DARK_BLACK)
            ax_bot.set_ylim(0.0, max(1.0, float(np.max(pos_err_hist)) * 1.15))
        else:
            ax_bot.plot(t_hist, force_hist, color=DARK_PURPLE, linewidth=2.2, label=r'Total Force $F_T(t)$')
            cur_f = float(force_hist[-1]) if len(force_hist) else 0.0
            ax_bot.set_title(rf"Control Effort $F_T = {cur_f:.2f}$",
                             fontsize=10.4, fontweight='bold', color=DARK_BLACK, pad=5)
            ax_bot.set_ylabel(r'Total Force $F_T$', fontsize=9.8, fontweight='bold', color=DARK_BLACK)
            ax_bot.set_ylim(0.0, max(1.0, float(np.max(force_hist)) * 1.15 if len(force_hist) else 1.0))

        ax_bot.set_xlim(0.0, t_max)
        ax_bot.set_xlabel('Time t (s)', fontsize=9.8, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax_bot)
        ax_bot.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

    def update_lab3_animation_step(
        self,
        t_hist,
        state_history,
        alignment_hist,
        cohesiveness_hist,
        force_hist,
        pos_err_hist=None,
        status_text: str = 'RUNNING',
    ):
        """Update the live Lab 3 2-panel dashboard during simulation."""
        if not self.enable_live or self.fig_anim is None or self.ax_lab3_metrics_top is None:
            return
        if not plt.fignum_exists(self.fig_anim.number):
            self.fig_anim = None
            self.ax_anim = None
            self.ax_lab3_metrics_top = None
            self.ax_lab3_metrics_bot = None
            return

        self._render_lab3_dashboard_axes(
            ax_arena=self.ax_anim,
            ax_top=self.ax_lab3_metrics_top,
            ax_bot=self.ax_lab3_metrics_bot,
            t_hist=np.asarray(t_hist, dtype=float),
            state_history=np.asarray(state_history, dtype=float),
            alignment_hist=np.asarray(alignment_hist, dtype=float),
            cohesiveness_hist=np.asarray(cohesiveness_hist, dtype=float),
            force_hist=np.asarray(force_hist, dtype=float),
            pos_err_hist=np.asarray(pos_err_hist, dtype=float) if pos_err_hist is not None else None,
            status_text=status_text,
        )
        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()
        plt.pause(0.004)

    def export_lab3_gif(
        self,
        t_data: np.ndarray,
        state_history: np.ndarray,
        alignment_hist: np.ndarray,
        cohesiveness_hist: np.ndarray,
        force_hist: np.ndarray,
        pos_err_hist: np.ndarray = None,
        gif_path: str = 'lab3_reports/lab3_formation_replay.gif',
        stride: int = 5,
        fps: float = 10.0,
        dpi: int = 100,
    ) -> str:
        """
        Render an offline animated GIF of a Lab 3 Flocking/Formation run
        (3-DoF arena with headings & graph links + live Lecture 4 metrics).
        """
        if not _HAS_PIL:
            raise ImportError("Pillow (PIL) is required to export GIFs. Install with `pip3 install pillow`.")

        t_arr = np.asarray(t_data, dtype=float)
        hist = np.asarray(state_history, dtype=float)
        psi = np.asarray(alignment_hist, dtype=float)
        coh = np.asarray(cohesiveness_hist, dtype=float)
        ft = np.asarray(force_hist, dtype=float)
        perr = np.asarray(pos_err_hist, dtype=float) if (pos_err_hist is not None and len(pos_err_hist) == len(t_arr)) else None

        total_frames = len(hist)
        sample_ks = sorted(set(list(range(0, total_frames, max(1, int(stride)))) + [total_frames - 1]))

        fig = plt.figure(figsize=(11.8, 5.8), dpi=dpi)
        fig.patch.set_facecolor('white')
        ax_arena = fig.add_axes([0.058, 0.120, 0.435, 0.745])
        ax_top   = fig.add_axes([0.568, 0.535, 0.405, 0.330])
        ax_bot   = fig.add_axes([0.568, 0.120, 0.405, 0.320])

        frames = []
        durations = []
        frame_ms = int(round(1000.0 / max(1.0, float(fps))))

        for k in sample_ks:
            status = 'COMPLETE' if k == total_frames - 1 else 'RUNNING'
            self._render_lab3_dashboard_axes(
                ax_arena=ax_arena,
                ax_top=ax_top,
                ax_bot=ax_bot,
                t_hist=t_arr[:k + 1],
                state_history=hist[:k + 1],
                alignment_hist=psi[:k + 1],
                cohesiveness_hist=coh[:k + 1],
                force_hist=ft[:k + 1],
                pos_err_hist=perr[:k + 1] if perr is not None else None,
                status_text=status,
            )
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            im = Image.fromarray(buf[:, :, :3].copy()).convert('P', palette=Image.ADAPTIVE, colors=128)
            frames.append(im)
            durations.append(900 if k == 0 else (1800 if k == total_frames - 1 else frame_ms))

        plt.close(fig)
        os.makedirs(os.path.dirname(gif_path) or '.', exist_ok=True)
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        return gif_path

    def plot_lab3_formation_metrics(
        self,
        t_data: np.ndarray,
        state_history: np.ndarray,
        alignment_hist: np.ndarray,
        cohesiveness_hist: np.ndarray,
        force_hist: np.ndarray,
        min_dist_hist: np.ndarray,
        pos_err_hist: np.ndarray = None,
        shape_err_hist: np.ndarray = None,
        save_path: str = 'lab3_reports/lab3_performance_report.png',
        show_plot: bool = False,
    ) -> str:
        """
        Generate the dedicated Lab 3 2x3 Performance Analysis Report (saved headlessly
        at 240 DPI by default so students on any OS get crisp, non-overlapping plots):
          (a) 2-D Trajectories, Final 3-DoF Poses, Target Slots & Graph
          (b) Degree of Alignment psi(t) (Lecture 4)
          (c) Swarm Cohesiveness D(t) = sigma_c / mu_c (Lecture 4)
          (d) Total Control Effort F_T(t) = sum(||F_i||) (Lecture 4)
          (e) Formation Tracking & Shape Error (leader-follower) OR Heading Evolution (flocking)
          (f) Minimum Inter-Agent Distance & Collision Safety Margin
        """
        self._close_live_animation()
        plt.ioff()

        cfg = self.lab3_cfg
        scenario = cfg.get('scenario', 'flocking')
        net = cfg.get('network_type', 'proximity_conditioned')
        ctrl = cfg.get('controller_name', 'flocking')
        safe_dist = float(cfg.get('safe_dist', 2.0))
        tgt = cfg.get('target_positions')
        adj = cfg.get('adjacency')
        cparams = cfg.get('control_params', {})

        t_arr = np.asarray(t_data, dtype=float)
        hist = np.asarray(state_history, dtype=float)
        psi = np.asarray(alignment_hist, dtype=float)
        coh = np.asarray(cohesiveness_hist, dtype=float)
        ft = np.asarray(force_hist, dtype=float)
        dmin = np.asarray(min_dist_hist, dtype=float)
        t_end = max(float(t_arr[-1]), 1.0) if len(t_arr) else 1.0

        param_str = ", ".join(f"{k}={v}" for k, v in cparams.items() if isinstance(v, (int, float, str)))
        fig, axs = plt.subplots(2, 3, figsize=(14.2, 8.2), dpi=100)
        fig.patch.set_facecolor('white')
        fig.suptitle(
            f"Lab 3 Performance Report — {scenario.replace('_', ' ').title()} ({ctrl})  |  "
            f"Graph: {net.replace('_', ' ').title()}  |  N={self.num_agents}"
            + (f"\nParameters: {param_str}" if param_str else ""),
            fontsize=12.6, fontweight='bold', color=DARK_BLACK, y=0.975,
        )

        # (a) 2-D Trajectories & Final 3-DoF Poses
        self._draw_lab3_arena_frame(
            ax=axs[0, 0],
            current_states=hist[-1],
            state_history=hist,
            adjacency=adj,
            target_positions=tgt,
            scenario=scenario,
            target_angle_deg=cfg.get('target_angle_deg', 30.0),
            trail_len=None,
            show_agent_ids=False,
            title_text='(a) 2-D Trajectories & Final 3-DoF Poses',
        )

        # (b) Degree of Alignment psi(t)
        ax = axs[0, 1]
        ax.plot(t_arr, psi, color=DARK_GREEN, linewidth=2.4, label=r'Alignment $\psi(t)$')
        ax.axhline(0.95, color=DARK_TEAL, linestyle='--', linewidth=1.5, label=r'High alignment ($\psi=0.95$)')
        ax.set_xlim(0.0, t_end)
        ax.set_ylim(-0.04, 1.08)
        ax.set_title(rf'(b) Degree of Alignment (Final $\psi = {psi[-1]:.3f}$)',
                     fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel(r'Alignment $\psi$', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax)
        ax.legend(loc='lower right', fontsize=9.0, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        # (c) Swarm Cohesiveness D(t) = sigma_c / mu_c
        ax = axs[0, 2]
        ax.plot(t_arr, coh, color=DARK_BLUE, linewidth=2.4, label=r'Cohesiveness $D(t)=\sigma_c/\mu_c$')
        if tgt is not None and len(tgt) == self.num_agents:
            tc = np.mean(tgt, axis=0)
            tr = np.linalg.norm(tgt - tc, axis=1)
            d_target = float(np.std(tr, ddof=1) / np.mean(tr)) if (len(tr) > 1 and np.mean(tr) > 1e-9) else 0.0
            ax.axhline(d_target, color=DARK_GREEN, linestyle=':', linewidth=1.7,
                       label=rf'Target shape $D^* = {d_target:.2f}$')
        ax.set_xlim(0.0, t_end)
        ax.set_ylim(-0.03, max(0.8, float(np.max(coh)) * 1.15))
        ax.set_title(rf'(c) Swarm Cohesiveness (Final $D = {coh[-1]:.3f}$)',
                     fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel(r'Cohesiveness $D$', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax)
        ax.legend(loc='upper right', fontsize=9.0, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        # (d) Total Control Effort F_T(t)
        ax = axs[1, 0]
        ax.plot(t_arr, ft, color=DARK_PURPLE, linewidth=2.3, label=r'Total Force $F_T(t)=\sum \Vert F_i\Vert$')
        ax.set_xlim(0.0, t_end)
        ax.set_ylim(0.0, max(0.5, float(np.max(ft)) * 1.15))
        ax.set_title(rf'(d) Total Control Effort (Mean $F_T = {float(np.mean(ft)):.2f}$)',
                     fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel(r'Total Force $F_T$', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax)
        ax.legend(loc='upper right', fontsize=9.0, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        # (e) Formation Tracking & Shape Errors (leader_follower) OR Headings theta_i(t) (flocking)
        ax = axs[1, 1]
        if scenario == 'leader_follower' and pos_err_hist is not None and len(pos_err_hist) == len(t_arr):
            perr = np.asarray(pos_err_hist, dtype=float)
            ax.plot(t_arr, perr, color=DARK_RED, linewidth=2.4, label='Global Pos Error (m)')
            if shape_err_hist is not None and len(shape_err_hist) == len(t_arr):
                serr = np.asarray(shape_err_hist, dtype=float)
                ax.plot(t_arr, serr, color=DARK_BROWN, linestyle='--', linewidth=2.1, label='Edge Shape Error (m)')
            ax.set_ylim(0.0, max(0.5, float(np.max(perr)) * 1.15))
            ax.set_title(f'(e) Formation Error (Final = {perr[-1]:.2f} m)',
                         fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax.set_ylabel('Error (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
            ax.legend(loc='upper right', fontsize=9.0, frameon=True, facecolor='white', edgecolor=DARK_NAVY)
        else:
            headings_deg = np.degrees(np.arctan2(np.sin(hist[:, :, 2]), np.cos(hist[:, :, 2])))
            for i in range(self.num_agents):
                ax.plot(t_arr, headings_deg[:, i], color=self.agent_colors[i % len(self.agent_colors)],
                        linewidth=1.35, alpha=0.82)
            ax.set_ylim(-185.0, 185.0)
            ax.set_title('(e) Agent Headings $\\theta_i(t)$ (Consensus Direction)',
                         fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax.set_ylabel('Heading (deg)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_xlim(0.0, t_end)
        ax.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax)

        # (f) Minimum Inter-Agent Separation & Mean Pairwise Spacing
        ax = axs[1, 2]
        mean_dist = np.zeros(len(t_arr), dtype=float)
        for s_idx in range(len(t_arr)):
            p = hist[s_idx, :, :2]
            if self.num_agents > 1:
                dm = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)
                mean_dist[s_idx] = float(np.sum(dm) / (self.num_agents * (self.num_agents - 1)))
        ax.plot(t_arr, dmin, color=DARK_RED, linewidth=2.3, label='Min Inter-Agent Dist (m)')
        ax.plot(t_arr, mean_dist, color=DARK_TEAL, linestyle='--', linewidth=2.0, label='Mean Pairwise Dist (m)')
        ax.axhline(safe_dist, color=DARK_BROWN, linestyle=':', linewidth=1.6, label=f'Nominal Spacing ({safe_dist:.1f} m)')
        ax.set_xlim(0.0, t_end)
        ax.set_ylim(0.0, max(safe_dist * 1.4, float(np.max(mean_dist)) * 1.15))
        ax.set_title(f'(f) Collision Safety (Min Sep = {float(np.min(dmin)):.2f} m)',
                     fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax.set_ylabel('Distance (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        self._style_lab3_ax(ax)
        ax.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

        fig.subplots_adjust(left=0.055, right=0.980, bottom=0.085, top=0.875, wspace=0.25, hspace=0.35)
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=240, facecolor='white')
        if show_plot and self.has_display:
            plt.show(block=True)
        plt.close(fig)
        return save_path

    @staticmethod
    def plot_lab3_topology_comparison(
        runs: list,
        save_path: str = 'lab3_reports/lab3_topology_comparison.png',
        show_plot: bool = False,
    ) -> str:
        """
        Multi-run topology comparison for Lab 3 (e.g., Fully Connected vs.
        Proximity-Conditioned vs. Sparse Proximity graphs on identical initial states):
          (a) Degree of Alignment psi(t)
          (b) Formation Position Error (leader_follower) OR Cohesiveness D(t) (flocking)
          (c) Total Control Effort F_T(t)
        """
        if not runs:
            raise ValueError("`runs` list cannot be empty.")

        plt.ioff()
        scenario = str(runs[0].get('scenario', 'flocking'))
        ctrl = str(runs[0].get('controller_name', ''))

        fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.9), dpi=100)
        fig.patch.set_facecolor('white')
        fig.suptitle(
            f"Lab 3 Network Topology Comparison — {scenario.replace('_', ' ').title()}"
            + (f" ({ctrl})" if ctrl else ""),
            fontsize=12.8, fontweight='bold', color=DARK_BLACK, y=0.960,
        )

        ax_psi, ax_mid, ax_ft = axs
        t_max = max(float(r['t_data'][-1]) for r in runs if len(r['t_data']) > 0)

        for idx, r in enumerate(runs):
            net = str(r.get('network_type', f'run_{idx}'))
            col, ls, mk, nice = LAB3_TOPOLOGY_STYLES.get(
                net, (*LAB3_SWEEP_STYLES[idx % len(LAB3_SWEEP_STYLES)], net.replace('_', ' ').title())
            )
            label_override = r.get('label')
            lam2 = r.get('fiedler_lambda2')
            edges = r.get('num_edges')
            if label_override:
                lbl = str(label_override)
            elif lam2 is not None and edges is not None:
                lbl = rf"{nice} ($E={edges},\;\lambda_2={float(lam2):.2f}$)"
            else:
                lbl = nice

            t = np.asarray(r['t_data'], dtype=float)
            psi = np.asarray(r['alignment_hist'], dtype=float)
            coh = np.asarray(r['cohesiveness_hist'], dtype=float)
            ft = np.asarray(r['force_hist'], dtype=float)
            me = max(1, len(t) // 8)

            ax_psi.plot(t, psi, color=col, linestyle=ls, linewidth=2.3, marker=mk, markevery=me, markersize=5.2, label=lbl)
            if scenario == 'leader_follower' and r.get('pos_err_hist') is not None:
                perr = np.asarray(r['pos_err_hist'], dtype=float)
                ax_mid.plot(t, perr, color=col, linestyle=ls, linewidth=2.3, marker=mk, markevery=me, markersize=5.2, label=lbl)
            else:
                ax_mid.plot(t, coh, color=col, linestyle=ls, linewidth=2.3, marker=mk, markevery=me, markersize=5.2, label=lbl)
            ax_ft.plot(t, ft, color=col, linestyle=ls, linewidth=2.2, marker=mk, markevery=me, markersize=5.2, label=lbl)

        ax_psi.axhline(0.95, color=DARK_GRAY, linestyle=':', linewidth=1.3)
        ax_psi.set_xlim(0.0, t_max)
        ax_psi.set_ylim(-0.04, 1.08)
        ax_psi.set_title(r'(a) Degree of Alignment $\psi(t)$', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_psi.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_psi.set_ylabel(r'Alignment $\psi$', fontsize=10.2, fontweight='bold', color=DARK_BLACK)

        ax_mid.set_xlim(0.0, t_max)
        ax_mid.set_ylim(bottom=0.0)
        if scenario == 'leader_follower' and runs[0].get('pos_err_hist') is not None:
            ax_mid.set_title('(b) Formation Position Error', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax_mid.set_ylabel('Mean Error (m)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        else:
            ax_mid.set_title(r'(b) Swarm Cohesiveness $D(t)$', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax_mid.set_ylabel(r'Cohesiveness $D$', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_mid.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)

        ax_ft.set_xlim(0.0, t_max)
        ax_ft.set_ylim(bottom=0.0)
        ax_ft.set_title(r'(c) Total Control Effort $F_T(t)$', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_ft.set_xlabel('Time t (s)', fontsize=10.2, fontweight='bold', color=DARK_BLACK)
        ax_ft.set_ylabel(r'Total Force $F_T$', fontsize=10.2, fontweight='bold', color=DARK_BLACK)

        for ax in axs:
            EnvironmentVisualizer._style_lab3_ax(ax)

        handles, labels = ax_psi.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc='lower center', bbox_to_anchor=(0.50, 0.015),
            ncol=min(3, len(handles)), frameon=True, facecolor='white',
            edgecolor=DARK_NAVY, fontsize=9.4, columnspacing=1.2,
        )

        fig.subplots_adjust(left=0.058, right=0.978, bottom=0.220, top=0.840, wspace=0.25)
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=240, facecolor='white')
        if show_plot and _HAS_DISPLAY:
            plt.show(block=True)
        plt.close(fig)
        return save_path

    @staticmethod
    def plot_lab3_sensitivity_analysis(
        runs: list,
        param_name: str,
        save_path: str = 'lab3_reports/lab3_sensitivity_analysis.png',
        stability_bound: float = None,
        show_plot: bool = False,
    ) -> str:
        """
        Multi-run 2x2 parameter / gain sensitivity analysis figure for Lab 3:
          Works for any swept parameter:
            - Flocking: `k_cohesion`, `k_alignment`, `k_nav`, `neighbor_radius`
            - Leader-Follower: `k` (with optional Lecture 4 `stability_bound` k_max),
              `c` (damping: Undamped c=0 vs Viscoelastic c>0), `gamma`, `controller`
          Panels:
            (a) Alignment psi(t) across swept values
            (b) Formation Error (leader-follower) OR Cohesiveness D(t) (flocking)
            (c) Total Control Effort F_T(t) (exposes oscillations & effort spikes)
            (d) Summary Trade-off Curve (final metric + mean F_T vs. swept parameter)
        """
        if not runs:
            raise ValueError("`runs` list cannot be empty.")

        plt.ioff()
        scenario = str(runs[0].get('scenario', 'flocking'))
        net = str(runs[0].get('network_type', ''))

        # Sort numerically if param values are numeric, otherwise preserve input order
        raw_vals = [r.get('param_value', r.get('label', idx)) for idx, r in enumerate(runs)]
        is_numeric = all(isinstance(v, (int, float, np.number)) for v in raw_vals)
        runs_ordered = sorted(runs, key=lambda r: float(r['param_value'])) if is_numeric else list(runs)

        fig, axs = plt.subplots(2, 2, figsize=(13.2, 8.0), dpi=100)
        fig.patch.set_facecolor('white')
        fig.suptitle(
            f"Lab 3 Sensitivity Analysis: {param_name} — {scenario.replace('_', ' ').title()}"
            + (f"  |  Graph: {net.replace('_', ' ').title()}" if net else ""),
            fontsize=13.0, fontweight='bold', color=DARK_BLACK, y=0.968,
        )

        ax_psi, ax_err = axs[0, 0], axs[0, 1]
        ax_ft, ax_sum  = axs[1, 0], axs[1, 1]
        t_max = max(float(r['t_data'][-1]) for r in runs_ordered if len(r['t_data']) > 0)

        x_summary = []
        x_tick_labels = []
        final_primary = []
        mean_forces = []
        use_pos_err = (scenario == 'leader_follower' and runs_ordered[0].get('pos_err_hist') is not None)

        for idx, r in enumerate(runs_ordered):
            col, ls, mk = LAB3_SWEEP_STYLES[idx % len(LAB3_SWEEP_STYLES)]
            pval = r.get('param_value', idx)
            lbl = str(r.get('label', f"{param_name} = {pval}"))

            t = np.asarray(r['t_data'], dtype=float)
            psi = np.asarray(r['alignment_hist'], dtype=float)
            coh = np.asarray(r['cohesiveness_hist'], dtype=float)
            ft = np.asarray(r['force_hist'], dtype=float)
            me = max(1, len(t) // 8)

            ax_psi.plot(t, psi, color=col, linestyle=ls, linewidth=2.2, marker=mk, markevery=me, markersize=5.2, label=lbl)
            if use_pos_err:
                perr = np.asarray(r['pos_err_hist'], dtype=float)
                ax_err.plot(t, perr, color=col, linestyle=ls, linewidth=2.2, marker=mk, markevery=me, markersize=5.2, label=lbl)
                final_primary.append(float(perr[-1]))
            else:
                ax_err.plot(t, coh, color=col, linestyle=ls, linewidth=2.2, marker=mk, markevery=me, markersize=5.2, label=lbl)
                final_primary.append(float(psi[-1]))
            ax_ft.plot(t, ft, color=col, linestyle=ls, linewidth=2.1, marker=mk, markevery=me, markersize=5.2, label=lbl)

            x_summary.append(float(pval) if is_numeric else float(idx))
            x_tick_labels.append(f"{pval:g}" if is_numeric else str(pval))
            mean_forces.append(float(np.mean(ft)))

        # (a) Alignment
        ax_psi.axhline(0.95, color=DARK_GRAY, linestyle=':', linewidth=1.3)
        ax_psi.set_xlim(0.0, t_max)
        ax_psi.set_ylim(-0.04, 1.08)
        ax_psi.set_title(r'(a) Degree of Alignment $\psi(t)$', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_psi.set_xlabel('Time t (s)', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        ax_psi.set_ylabel(r'Alignment $\psi$', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        EnvironmentVisualizer._style_lab3_ax(ax_psi)

        # (b) Tracking Error or Cohesiveness
        ax_err.set_xlim(0.0, t_max)
        ax_err.set_ylim(bottom=0.0)
        if use_pos_err:
            ax_err.set_title('(b) Formation Position Error vs Time', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax_err.set_ylabel('Mean Error (m)', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        else:
            ax_err.set_title(r'(b) Swarm Cohesiveness $D(t)$ vs Time', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
            ax_err.set_ylabel(r'Cohesiveness $D$', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        ax_err.set_xlabel('Time t (s)', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        EnvironmentVisualizer._style_lab3_ax(ax_err)

        # (c) Total Force / Control Effort
        ax_ft.set_xlim(0.0, t_max)
        ax_ft.set_ylim(bottom=0.0)
        ax_ft.set_title(r'(c) Total Control Effort $F_T(t)$', fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_ft.set_xlabel('Time t (s)', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        ax_ft.set_ylabel(r'Total Force $F_T$', fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        EnvironmentVisualizer._style_lab3_ax(ax_ft)

        # (d) Summary Sensitivity Curve (dual-axis: Primary Outcome + Mean Effort)
        ax_sum_r = ax_sum.twinx()
        l1 = ax_sum.plot(
            x_summary, final_primary, color=DARK_BLUE, linewidth=2.4, marker='o', markersize=7.0,
            label='Final Pos Error (m)' if use_pos_err else r'Final Alignment $\psi$',
        )
        l2 = ax_sum_r.plot(
            x_summary, mean_forces, color=DARK_PURPLE, linestyle='--', linewidth=2.2, marker='s', markersize=6.5,
            label=r'Mean Effort $\bar{F}_T$',
        )
        if stability_bound is not None and is_numeric:
            ax_sum.axvline(float(stability_bound), color=DARK_RED, linestyle='-.', linewidth=1.8)
            ax_sum.text(
                float(stability_bound), max(final_primary) * 0.92 if final_primary else 0.9,
                rf" $k_{{\max}}={float(stability_bound):.3f}$",
                ha='left', va='top', fontsize=9.2, fontweight='bold', color=DARK_RED,
                bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor=DARK_RED, lw=1.0),
            )
        if not is_numeric:
            ax_sum.set_xticks(x_summary)
            ax_sum.set_xticklabels(x_tick_labels)
        ax_sum.set_title(f'(d) Sensitivity Summary Across {param_name}',
                         fontsize=11.0, fontweight='bold', color=DARK_BLACK, pad=6)
        ax_sum.set_xlabel(param_name, fontsize=10.0, fontweight='bold', color=DARK_BLACK)
        ax_sum.set_ylabel(
            'Final Pos Error (m)' if use_pos_err else r'Final Alignment $\psi$',
            fontsize=10.0, fontweight='bold', color=DARK_BLUE,
        )
        ax_sum_r.set_ylabel(r'Mean Force $\bar{F}_T$', fontsize=10.0, fontweight='bold', color=DARK_PURPLE)
        EnvironmentVisualizer._style_lab3_ax(ax_sum)
        ax_sum_r.tick_params(labelsize=9.4, colors=DARK_PURPLE)
        for lbl in ax_sum_r.get_yticklabels():
            lbl.set_fontweight('bold')
        lines_d = l1 + l2
        ax_sum.legend(lines_d, [ln.get_label() for ln in lines_d], loc='upper center', fontsize=8.5,
                      frameon=True, facecolor='white', framealpha=0.92, edgecolor=DARK_NAVY)

        handles, labels = ax_psi.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc='lower center', bbox_to_anchor=(0.50, 0.012),
            ncol=min(5, len(handles)), frameon=True, facecolor='white',
            edgecolor=DARK_NAVY, fontsize=9.4, columnspacing=1.1,
        )

        fig.subplots_adjust(left=0.068, right=0.928, bottom=0.130, top=0.895, wspace=0.28, hspace=0.35)
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path, dpi=240, facecolor='white')
        if show_plot and _HAS_DISPLAY:
            plt.show(block=True)
        plt.close(fig)
        return save_path

    # ==========================================================================
    # EXISTING SHARED METHODS (Fully Preserved for Coursework & Other Labs)
    # ==========================================================================
    def _close_live_animation(self):
        """Safely clears, closes, and flushes the live animation window before opening report plots."""
        if hasattr(self, 'fig_anim') and self.fig_anim is not None:
            try:
                self.fig_anim.clf()
                plt.close(self.fig_anim)
                if self.has_display:
                    plt.pause(0.05)
            except Exception:
                pass
            self.fig_anim = None
        self.ax_anim = None
        self.ax_lab2_metrics = None
        self.ax_lab3_metrics_top = None
        self.ax_lab3_metrics_bot = None

    def _prompt_save_figure(self, fig, default_filename: str = 'simulation_performance.png'):
        """Renders the figure canvas completely, then prompts the user to save."""
        if not self.has_display:
            fig.savefig(default_filename, dpi=300, bbox_inches='tight')
            print(f"[Headless terminal] Auto-saved figure as: {default_filename}")
            return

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
        if not self.enable_live or self.fig_anim is None:
            return
        for i in range(self.num_agents):
            self.trajectory_lines[i].set_data(state_history[:, i, 0], state_history[:, i, 1])
            self.robot_dots[i].set_data([current_states[i, 0]], [current_states[i, 1]])

        self.fig_anim.canvas.draw()
        self.fig_anim.canvas.flush_events()

    def update_quiver_animation(self, current_states: np.ndarray, velocity_magnitudes: np.ndarray):
        """Visualizes the 3-DoF swarm dynamically using a quiver plot for headings."""
        if not self.enable_live or self.fig_anim is None:
            return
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
        """Draws Subplots 1-5 (Trajectories, X, Y, Speed, Dispersion) common to all scenarios."""
        num_steps = state_history.shape[0]

        ax = axs[0, 0]
        ax.set_title("Swarm Trajectories")
        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.set_xlim(0, self.env_size_x)
        ax.set_ylim(0, self.env_size_y)
        ax.grid(True)

        if self.occupancy_map is not None:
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

        ax = axs[0, 1]
        ax.set_title("X Position vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("X Position (m)")
        ax.grid(True)
        for i in range(self.num_agents):
            ax.plot(t_data, state_history[:, i, 0], color=self.agent_colors[i], linewidth=1.5)

        ax = axs[0, 2]
        ax.set_title("Y Position vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Y Position (m)")
        ax.grid(True)
        for i in range(self.num_agents):
            ax.plot(t_data, state_history[:, i, 1], color=self.agent_colors[i], linewidth=1.5)

        ax = axs[1, 0]
        ax.set_title("Agent Speed vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Speed (m/s)")
        ax.grid(True)
        for i in range(self.num_agents):
            vel_dim = 2 if state_history.shape[2] >= 4 else 1
            if vel_dim == 2:
                speed = np.linalg.norm(state_history[:, i, 2:4], axis=1)
            else:
                speed = np.abs(state_history[:, i, 2]) if state_history.shape[2] > 2 else np.zeros(num_steps)
            ax.plot(t_data, speed, color=self.agent_colors[i], linewidth=1.5)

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
        plt.ioff()

        fig, axs = plt.subplots(2, 3, figsize=(13.0, 7.6), dpi=100, num='Consensus Performance')
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3)
        fig.suptitle('Consensus Control: Swarm States and Performance', fontweight='bold')

        self._draw_common_subplots(axs, t_data, state_history)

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
        plt.ioff()

        fig, axs = plt.subplots(2, 3, figsize=(13.0, 7.6), dpi=100, num='Aggregation Performance')
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3)
        fig.suptitle('Aggregation Control: Swarm States and Cohesion', fontweight='bold')

        self._draw_common_subplots(axs, t_data, state_history)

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
        """Generates 2x3 grid for Formation Control (consistent with coursework style)."""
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
        plt.ioff()

        fig, axs = plt.subplots(2, 3, figsize=(13.0, 7.6), dpi=100, num='Formation Performance')
        fig.subplots_adjust(right=0.85, wspace=0.3, hspace=0.3)
        fig.suptitle('Formation Control: Swarm States and Tracking Error', fontweight='bold')

        self._draw_common_subplots(axs, t_data, state_history)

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

        if self.has_display:
            plt.ioff()
            plt.show(block=True)
        plt.close(fig)

    # Aliases for compatibility across different node calls
    plot_consensus_6_subplots = plot_consensus_metrics
    plot_states_6_subplots = plot_consensus_metrics
    plot_performance_metrics = plot_consensus_metrics
