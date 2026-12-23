#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab1_init.py
Description:        Environment Initialisation Script for Lab 1 (ROS 2
                    fundamentals and reciprocal area sweeping). Generates
                    'sim_lab1_params.yml' in the current working directory,
                    prints a strip-allocation summary, and displays a preview
                    of the assigned strips and lawnmower waypoints.

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       December 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import math
import os
import sys
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import yaml


COLORS = ['#0072B2', '#047857', '#D97706', '#B91C1C', '#6D28D9', '#0E7490', '#BE185D']
SHADES = ['#DBEAFE', '#D1FAE5', '#FEF3C7', '#FEE2E2', '#EDE9FE', '#CFFAFE', '#FCE7F3']


def compute_strip_and_waypoints(
    strip_index: int,
    num_agents: int,
    env_size_x: float,
    env_size_y: float,
    lane_spacing: float,
    margin_x: float,
    margin_y: float,
):
    """Partition [0, env_size_x] into equal vertical strips and build centered lawnmower paths."""
    strip_width = env_size_x / float(num_agents)
    x_min = strip_index * strip_width
    x_max = (strip_index + 1) * strip_width
    y_lo = margin_y
    y_hi = env_size_y - margin_y
    if y_lo >= y_hi:
        y_lo = y_hi = 0.5 * env_size_y

    usable_width = (x_max - x_min) - 2.0 * margin_x
    if usable_width <= 0.0:
        lane_xs = [0.5 * (x_min + x_max)]
    else:
        spacing = max(lane_spacing, 0.05)
        n_lanes = max(1, int(math.floor((usable_width + 1e-9) / spacing)) + 1)
        span = (n_lanes - 1) * spacing
        first_x = 0.5 * (x_min + x_max) - 0.5 * span
        lane_xs = [float(first_x + k * spacing) for k in range(n_lanes)]

    waypoints = []
    for idx, x_val in enumerate(lane_xs):
        if idx % 2 == 0:
            waypoints.append([round(x_val, 4), round(float(y_lo), 4)])
            waypoints.append([round(x_val, 4), round(float(y_hi), 4)])
        else:
            waypoints.append([round(x_val, 4), round(float(y_hi), 4)])
            waypoints.append([round(x_val, 4), round(float(y_lo), 4)])

    return (x_min, x_max, 0.0, env_size_y), [round(x, 4) for x in lane_xs], waypoints


def estimate_sweep_path_and_time(waypoints, sweep_speed: float, kp_pos: float, wp_tol: float, dt: float):
    """Estimate single-pass path length (m) and completion time (s) using agent_node_lab1 dynamics."""
    pts = np.asarray(waypoints, dtype=np.float64)
    if len(pts) < 2:
        return 0.0, 0.0
    pos = pts[0].copy()
    wp_idx = 1
    path_len = 0.0
    max_steps = 5000
    for step in range(1, max_steps + 1):
        target = pts[wp_idx]
        err = target - pos
        dist = float(np.linalg.norm(err))
        if dist <= wp_tol:
            if wp_idx < len(pts) - 1:
                wp_idx += 1
                continue
            return path_len, step * dt
        speed = min(sweep_speed, kp_pos * dist)
        disp = (err / max(dist, 1e-9)) * speed * dt
        pos = pos + disp
        path_len += float(np.linalg.norm(disp))
    return path_len, max_steps * dt


def preview_lab1_environment(
    env_size_x: float,
    env_size_y: float,
    grid_resolution: float,
    num_agents: int,
    strip_allocations: list,
    coverage_mode: str,
    sensor_radius: float,
    sweep_speed: float,
    est_time_s: float,
):
    """Display a clean preview of the workspace, strip allocations, and lawnmower waypoints."""
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    fig.subplots_adjust(left=0.075, right=0.76, bottom=0.115, top=0.865)

    # 1. Draw all workspace strip partitions (S0 .. S{N-1})
    strip_width = env_size_x / float(num_agents)
    for s in range(num_agents):
        x_min = s * strip_width
        ax.add_patch(Rectangle(
            (x_min, 0.0),
            strip_width,
            env_size_y,
            facecolor=SHADES[s % len(SHADES)],
            edgecolor='#334155',
            linewidth=1.2,
            linestyle='--',
            alpha=0.30,
            zorder=0,
        ))
        ax.text(
            x_min + 0.5 * strip_width,
            env_size_y + 0.14,
            f'S{s}',
            ha='center',
            va='bottom',
            fontsize=10.5,
            fontweight='bold',
            color='#0F172A',
            zorder=4,
        )

    # 2. Coverage grid lines
    ax.set_xticks(np.arange(0.0, env_size_x + 0.01, 2.0))
    ax.set_yticks(np.arange(0.0, env_size_y + 0.01, 2.0))
    ax.set_xticks(np.arange(0.0, env_size_x + 0.01, grid_resolution), minor=True)
    ax.set_yticks(np.arange(0.0, env_size_y + 0.01, grid_resolution), minor=True)
    ax.grid(which='minor', color='#CBD5E1', linestyle=':', linewidth=0.5, zorder=1)
    ax.grid(which='major', color='#94A3B8', linestyle=':', linewidth=0.75, zorder=1)

    # 3. Draw each agent's planned lawnmower path, start/end markers, and sensor footprint
    for alloc in strip_allocations:
        aid = int(alloc['agent_id'])
        s_idx = int(alloc['strip_index'])
        wps = np.asarray(alloc['waypoints'], dtype=np.float64)
        col = COLORS[aid % len(COLORS)]

        # Tiny lateral offset only if multiple agents share the same strip (e.g., [0,0,2,3])
        shared_ids = [a['agent_id'] for a in strip_allocations if a['strip_index'] == s_idx]
        x_off = 0.0
        if len(shared_ids) > 1:
            rank = shared_ids.index(aid)
            x_off = (rank - 0.5 * (len(shared_ids) - 1)) * 0.12

        ax.plot(
            wps[:, 0] + x_off, wps[:, 1],
            color=col, linestyle='--', linewidth=1.8, alpha=0.88,
            label=f'agent_{aid} (S{s_idx})', zorder=3,
        )
        ax.scatter(
            wps[0, 0] + x_off, wps[0, 1],
            s=62, facecolor='white', edgecolor=col, linewidths=2.0, zorder=5,
        )
        ax.scatter(
            wps[-1, 0] + x_off, wps[-1, 1],
            marker='*', s=135, facecolor=col, edgecolor='#000000', linewidths=0.8, zorder=6,
        )

        if coverage_mode == 'footprint_radius':
            ax.add_patch(Circle(
                (wps[0, 0] + x_off, wps[0, 1]),
                radius=sensor_radius,
                facecolor=col,
                edgecolor=col,
                linewidth=1.1,
                linestyle=':',
                alpha=0.14,
                zorder=2,
            ))

    # Add start/end key markers to legend
    ax.scatter([], [], s=55, facecolor='white', edgecolor='#000000', linewidths=1.8, label='Start waypoint')
    ax.scatter([], [], marker='*', s=120, facecolor='#475569', edgecolor='#000000', linewidths=0.8, label='End waypoint')

    ax.set_xlim(0.0, env_size_x)
    ax.set_ylim(0.0, env_size_y)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)', fontsize=12, fontweight='bold', color='#000000')
    ax.set_ylabel('y (m)', fontsize=12, fontweight='bold', color='#000000')
    ax.set_title(
        f'Lab 1 Environment Preview  |  {num_agents} Agents  |  '
        f'v = {sweep_speed:.2f} m/s  |  Est. Sweep: ~{est_time_s:.1f} s\n'
        '(Close window to continue)',
        fontsize=12.0,
        fontweight='bold',
        color='#000000',
        pad=22,
    )
    ax.legend(
        loc='center left',
        bbox_to_anchor=(1.02, 0.5),
        frameon=True,
        facecolor='white',
        edgecolor='#000000',
        fontsize=9.8,
    )

    backend = matplotlib.get_backend().lower()
    if not os.environ.get('DISPLAY', '').strip() or 'agg' in backend:
        preview_file = 'sim_lab1_preview.png'
        fig.savefig(preview_file, dpi=150, facecolor='white')
        plt.close(fig)
        print(f'[INFO] Headless environment detected. Saved preview image to: {preview_file}')
    else:
        plt.show()


def generate_lab1_params(
    num_agents: int = 4,
    env_size_x: float = 12.0,
    env_size_y: float = 8.0,
    grid_resolution: float = 0.5,
    lane_spacing: float = 1.0,
    margin_x: float = 0.25,
    margin_y: float = 0.75,
    sweep_speed: float = 0.65,
    kp_pos: float = 2.0,
    waypoint_tolerance: float = 0.08,
    dt: float = 0.1,
    loop_sweep: bool = False,
    coverage_mode: str = 'footprint_radius',
    sensor_radius: float = 0.55,
    strip_assignment=None,
    frame_id: str = 'map',
    enable_visualization: bool = True,
    bag_output_dir: str = 'bags',
    auto_shutdown: bool = False,
    output_file: str = 'sim_lab1_params.yml',
):
    """Validate Lab 1 parameters, write sim_lab1_params.yml, print summary, and show preview."""
    # ---------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------
    if num_agents < 1:
        print(f'\n[ERROR] num_agents must be >= 1. You requested {num_agents}.')
        sys.exit(1)
    if num_agents > 15:
        print(f'\n[WARNING] num_agents={num_agents} is large for Lab 1 strips; continuing anyway.')

    if env_size_x < 4.0 or env_size_y < 4.0:
        print('\n[ERROR] env_size_x and env_size_y must each be >= 4.0 m.')
        sys.exit(1)

    if grid_resolution <= 0.0 or grid_resolution > min(env_size_x, env_size_y) / 2.0:
        print(f'\n[ERROR] Invalid grid_resolution={grid_resolution}. Try values between 0.25 and 1.0 m.')
        sys.exit(1)

    if lane_spacing < 0.1:
        print(f'\n[WARNING] lane_spacing={lane_spacing} is very small; overriding to 0.25 m.')
        lane_spacing = 0.25

    margin_x = max(0.0, float(margin_x))
    margin_y = max(0.0, float(margin_y))
    if 2.0 * margin_y >= env_size_y:
        print(f'\n[WARNING] 2 * margin_y ({2*margin_y:.2f} m) >= env_size_y ({env_size_y:.2f} m). Overriding margin_y to 0.5 m.')
        margin_y = 0.5

    if sweep_speed <= 0.0:
        print(f'\n[ERROR] sweep_speed must be > 0, got {sweep_speed}.')
        sys.exit(1)
    if sweep_speed > 2.0:
        print(f'\n[WARNING] sweep_speed={sweep_speed:.2f} m/s is high for dt={dt} s; consider <= 1.5 m/s.')

    valid_modes = ('footprint_radius', 'center_cell')
    coverage_mode = str(coverage_mode).strip().lower()
    if coverage_mode not in valid_modes:
        print(f"\n[WARNING] Invalid coverage_mode '{coverage_mode}'. Overriding to 'footprint_radius'.")
        coverage_mode = 'footprint_radius'

    if sensor_radius <= 0.0:
        print(f'\n[WARNING] sensor_radius={sensor_radius} must be > 0. Overriding to 0.55 m.')
        sensor_radius = 0.55

    if strip_assignment is None:
        strip_assignment = list(range(num_agents))
    else:
        strip_assignment = [int(s) for s in strip_assignment]
        if len(strip_assignment) != num_agents:
            print(
                f'\n[ERROR] strip_assignment length ({len(strip_assignment)}) '
                f'must equal num_agents ({num_agents}).'
            )
            sys.exit(1)
        if any(s < 0 or s >= num_agents for s in strip_assignment):
            print(
                f'\n[ERROR] Every entry in strip_assignment must be in [0, {num_agents - 1}]. '
                f'Got {strip_assignment}.'
            )
            sys.exit(1)

    # ---------------------------------------------------------
    # BUILD PER-AGENT STRIP ALLOCATIONS & WAYPOINTS
    # ---------------------------------------------------------
    strip_allocations = []
    initial_positions = []
    est_times = []
    for agent_id in range(num_agents):
        s_idx = strip_assignment[agent_id]
        bounds, lane_xs, waypoints = compute_strip_and_waypoints(
            s_idx, num_agents, env_size_x, env_size_y, lane_spacing, margin_x, margin_y
        )
        est_len, est_t = estimate_sweep_path_and_time(
            waypoints, sweep_speed, kp_pos, waypoint_tolerance, dt
        )
        est_times.append(est_t)
        initial_positions.append(waypoints[0])
        strip_allocations.append({
            'agent_id': int(agent_id),
            'strip_index': int(s_idx),
            'x_min': round(float(bounds[0]), 4),
            'x_max': round(float(bounds[1]), 4),
            'y_min': round(float(bounds[2]), 4),
            'y_max': round(float(bounds[3]), 4),
            'lane_xs': lane_xs,
            'waypoints': waypoints,
            'estimated_path_m': round(float(est_len), 2),
            'estimated_time_s': round(float(est_t), 2),
        })

    # ---------------------------------------------------------
    # ASSEMBLE AND SAVE YAML (matches sim_cs / sim_aggr / sim_form schema)
    # ---------------------------------------------------------
    params = {
        'scenario_type': 'reciprocal_area_sweeping',
        'arena_params': {
            'num_agents': int(num_agents),
            'env_size_x': float(env_size_x),
            'env_size_y': float(env_size_y),
            'grid_resolution': float(grid_resolution),
            'num_obstacles': 0,
            'obstacle_pos': [round(env_size_x / 2.0, 2), round(env_size_y / 2.0, 2)],
            'obstacle_radius': 0.0,
            'obstacle_shape': 'none',
            'wall_type': 'none',
        },
        'agents': {
            'strip_assignment': strip_assignment,
            'frame_id': str(frame_id),
        },
        'sweep_params': {
            'lane_spacing': float(lane_spacing),
            'margin_x': float(margin_x),
            'margin_y': float(margin_y),
            'sweep_speed': float(sweep_speed),
            'kp_pos': float(kp_pos),
            'waypoint_tolerance': float(waypoint_tolerance),
            'dt': float(dt),
            'loop_sweep': bool(loop_sweep),
        },
        'coverage_params': {
            'coverage_mode': coverage_mode,
            'sensor_radius': float(sensor_radius),
        },
        'simulation_params': {
            'enable_visualization': bool(enable_visualization),
            'bag_output_dir': str(bag_output_dir),
            'auto_shutdown': bool(auto_shutdown),
        },
        'initial_conditions': {
            'positions': initial_positions,
            'strip_allocations': strip_allocations,
        },
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        yaml.dump(params, f, default_flow_style=False, sort_keys=False)

    # ---------------------------------------------------------
    # CONSOLE SUMMARY
    # ---------------------------------------------------------
    nx = int(math.ceil(env_size_x / grid_resolution))
    ny = int(math.ceil(env_size_y / grid_resolution))
    max_est_t = max(est_times) if est_times else 0.0
    rec_dur = int(math.ceil((max_est_t + 5.0) / 5.0) * 5)

    print('\n=================================================================')
    print(' GENERATED LAB 1 SWEEPING PARAMETERS')
    print(f' Saved to: {os.path.abspath(output_file)}')
    print('=================================================================')
    print(f' Arena Size     : {env_size_x:.1f} m x {env_size_y:.1f} m')
    print(f' Coverage Grid  : {nx} x {ny} = {nx * ny} cells (res = {grid_resolution:.2f} m)')
    print(f' Coverage Mode  : {coverage_mode}' + (f' (sensor_radius = {sensor_radius:.2f} m)' if coverage_mode == 'footprint_radius' else ''))
    print(f' Agents         : {num_agents} (strip_assignment = {strip_assignment})')
    print(f' Sweep Speed    : {sweep_speed:.2f} m/s | lane_spacing = {lane_spacing:.2f} m | margins = ({margin_x:.2f}, {margin_y:.2f}) m')
    print(f' Est. Duration  : ~{max_est_t:.1f} s (suggested record_duration_sec >= {rec_dur})')
    print('-----------------------------------------------------------------')
    for alloc in strip_allocations:
        print(
            f"  agent_{alloc['agent_id']} -> S{alloc['strip_index']} "
            f"x=[{alloc['x_min']:5.2f}, {alloc['x_max']:5.2f}] m | "
            f"lanes={len(alloc['lane_xs'])} {alloc['lane_xs']} | "
            f"path~{alloc['estimated_path_m']:5.2f} m (~{alloc['estimated_time_s']:4.1f} s)"
        )
    print('=================================================================\n')

    preview_lab1_environment(
        env_size_x=env_size_x,
        env_size_y=env_size_y,
        grid_resolution=grid_resolution,
        num_agents=num_agents,
        strip_allocations=strip_allocations,
        coverage_mode=coverage_mode,
        sensor_radius=sensor_radius,
        sweep_speed=sweep_speed,
        est_time_s=max_est_t,
    )


if __name__ == '__main__':
    # =====================================================================
    # MAIN TASK PARAMETER
    # ---------------------------------------------------------------------
    # Keep num_agents_setting = 4 for Tasks 1-2.
    # Change num_agents_setting = 7 ONLY when completing the Final Task
    # (together with adding agents 4-6 in sim_node_lab1.py and launch file).
    # =====================================================================
    num_agents_setting = 4

    # =====================================================================
    # OPTIONAL STUDENT TASK: Experiment with Sweep & Environment Parameters
    # ---------------------------------------------------------------------
    # (Do NOT change num_agents_setting above for this optional task.)
    #
    # After completing your baseline 4-agent run, try changing 1-2 values
    # below, re-run `python3 src/swarm_ros_bridge/sim_lab1_init.py`, and
    # compare how path length, sweep time, coverage %, and overlap % change:
    #   - env_size_x / env_size_y : try 16.0 x 10.0 or 10.0 x 6.0 (m)
    #   - sweep_speed_setting     : try 0.40 or 1.00 (m/s)
    #                               (if slower, raise record_duration_sec
    #                                in sim_node_lab1.py to match the printout!)
    #   - lane_spacing_setting    : try 0.75 (more lanes) or 1.50 (wider gaps)
    #   - margin_y_setting        : try 0.50 (closer to walls -> fewer gaps)
    #   - coverage_mode_setting   : compare 'footprint_radius' vs 'center_cell'
    #   - sensor_radius_setting   : try 0.35 (gaps) vs 0.80 (overlap)
    #   - strip_assignment_setting: keep None for automatic [0, 1, ..., N-1],
    #                               OR for 4 agents try [0, 0, 2, 3] to observe
    #                               intentional overlap on S0 and a gap on S1!
    # =====================================================================
    env_size_x_setting = 12.0
    env_size_y_setting = 8.0
    grid_resolution_setting = 0.5

    lane_spacing_setting = 1.0
    margin_x_setting = 0.25
    margin_y_setting = 0.75
    sweep_speed_setting = 0.65
    kp_pos_setting = 2.0
    waypoint_tolerance_setting = 0.08
    dt_setting = 0.1
    loop_sweep_setting = False

    coverage_mode_setting = 'footprint_radius'   # 'footprint_radius' or 'center_cell'
    sensor_radius_setting = 0.55

    # None automatically assigns strip i -> agent i (safe for both 4 and 7 agents)
    strip_assignment_setting = None

    generate_lab1_params(
        num_agents=num_agents_setting,
        env_size_x=env_size_x_setting,
        env_size_y=env_size_y_setting,
        grid_resolution=grid_resolution_setting,
        lane_spacing=lane_spacing_setting,
        margin_x=margin_x_setting,
        margin_y=margin_y_setting,
        sweep_speed=sweep_speed_setting,
        kp_pos=kp_pos_setting,
        waypoint_tolerance=waypoint_tolerance_setting,
        dt=dt_setting,
        loop_sweep=loop_sweep_setting,
        coverage_mode=coverage_mode_setting,
        sensor_radius=sensor_radius_setting,
        strip_assignment=strip_assignment_setting,
    )
