#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab1_replay.py
Description:        Self-contained rosbag2 replay and team performance analysis
                    script for Lab 1 (ROS 2 fundamentals and reciprocal area
                    sweeping). Reads a saved sqlite3 rosbag2 directory
                    containing /agent_<i>/pose (PoseStamped) and /agent_<i>/vel
                    (Twist) topics, replays the simulation into a 16:9 animated
                    GIF, generates Coverage % & Overlap % performance plots,
                    x(t)/y(t)/speed(t) trajectory plots, a metrics CSV, and an
                    optional 4-agent vs 7-agent comparison figure.

                    Uses `rosbag2_py.SequentialReader` inside ROS 2 Humble and
                    falls back automatically to a pure-Python sqlite3 + CDR_LE
                    reader when run outside Docker.

Usage (from /workspace/swarm_ws):
    # 1. Replay and analyze a single bag (4 agents or 7 agents):
    python3 src/swarm_ros_bridge/sim_lab1_replay.py \
        --bag bags/lab1_sweep_4agents_<timestamp> \
        --out-prefix results/run4

    # 2. Compare 4-agent and 7-agent bags side by side:
    python3 src/swarm_ros_bridge/sim_lab1_replay.py \
        --bag bags/lab1_sweep_4agents_<timestamp> \
        --compare bags/lab1_sweep_7agents_<timestamp> \
        --out-prefix results/lab1_4vs7

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       December 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import argparse
import csv
import math
import os
import re
import sqlite3
import struct
from typing import Dict, List, Optional, Tuple

import matplotlib
if not os.environ.get('DISPLAY', '').strip():
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np
import yaml


# ==============================================================================
# Visual Palette (Pure White BG, Black Titles/Axes, High-Contrast Colorblind-Safe)
# ==============================================================================
BLACK = '#000000'
NAVY = '#0F172A'
SLATE = '#475569'
GRID_GRAY = '#CBD5E1'
EMERALD = '#047857'
EMERALD_DARK = '#064E3B'
AMBER = '#D97706'
AMBER_DARK = '#92400E'
BLUE = '#0072B2'

AGENT_COLORS = ['#0072B2', '#047857', '#D97706', '#B91C1C', '#6D28D9', '#0E7490', '#BE185D']
STRIP_SHADES = ['#DBEAFE', '#D1FAE5', '#FEF3C7', '#FEE2E2', '#EDE9FE', '#CFFAFE', '#FCE7F3']


# ==============================================================================
# 1. Configuration & Geometry Helpers (Matches sim_lab1_init.py)
# ==============================================================================
def load_lab1_config(config_path: str = 'sim_lab1_params.yml') -> Dict:
    """Load sim_lab1_params.yml if available; otherwise return standard Lab 1 defaults."""
    defaults = {
        'arena_params': {
            'num_agents': 4,
            'env_size_x': 12.0,
            'env_size_y': 8.0,
            'grid_resolution': 0.5,
        },
        'agents': {'strip_assignment': [0, 1, 2, 3], 'frame_id': 'map'},
        'sweep_params': {
            'lane_spacing': 1.0,
            'margin_x': 0.25,
            'margin_y': 0.75,
            'sweep_speed': 0.65,
            'dt': 0.1,
        },
        'coverage_params': {
            'coverage_mode': 'footprint_radius',
            'sensor_radius': 0.55,
        },
        'initial_conditions': {'strip_allocations': []},
    }
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            loaded = yaml.safe_load(f) or {}
        for section, sec_defaults in defaults.items():
            if section in loaded and isinstance(loaded[section], dict):
                merged = dict(sec_defaults)
                merged.update(loaded[section])
                defaults[section] = merged
        return defaults

    print(f"[info] Config '{config_path}' not found; using default Lab 1 arena/coverage parameters.")
    return defaults


def compute_strip_and_waypoints(
    strip_index: int,
    num_agents: int,
    env_size_x: float,
    env_size_y: float,
    lane_spacing: float,
    margin_x: float,
    margin_y: float,
) -> Tuple[Tuple[float, float], np.ndarray]:
    """Compute equal vertical strip bounds and centered lawnmower reference waypoints."""
    strip_width = env_size_x / float(num_agents)
    x_min = strip_index * strip_width
    x_max = (strip_index + 1) * strip_width
    y_lo = margin_y
    y_hi = env_size_y - margin_y
    if y_lo >= y_hi:
        y_lo = y_hi = 0.5 * env_size_y

    usable_w = (x_max - x_min) - 2.0 * margin_x
    if usable_w <= 0.0:
        lane_xs = [0.5 * (x_min + x_max)]
    else:
        spacing = max(lane_spacing, 0.05)
        n_lanes = max(1, int(math.floor((usable_w + 1e-9) / spacing)) + 1)
        span = (n_lanes - 1) * spacing
        first_x = 0.5 * (x_min + x_max) - 0.5 * span
        lane_xs = [float(first_x + k * spacing) for k in range(n_lanes)]

    wps = []
    for idx, x_val in enumerate(lane_xs):
        if idx % 2 == 0:
            wps.append([x_val, y_lo])
            wps.append([x_val, y_hi])
        else:
            wps.append([x_val, y_hi])
            wps.append([x_val, y_lo])
    return (x_min, x_max), np.asarray(wps, dtype=np.float64)


def get_strip_map_for_run(cfg: Dict, num_agents: int) -> Tuple[List[int], List[np.ndarray]]:
    """Return strip_assignment and reference waypoints matching the bag's agent count."""
    arena = cfg['arena_params']
    sweep = cfg['sweep_params']
    env_x = float(arena['env_size_x'])
    env_y = float(arena['env_size_y'])
    lane_sp = float(sweep['lane_spacing'])
    mx = float(sweep['margin_x'])
    my = float(sweep['margin_y'])

    yaml_n = int(arena['num_agents'])
    yaml_assign = cfg.get('agents', {}).get('strip_assignment', [])
    yaml_allocs = cfg.get('initial_conditions', {}).get('strip_allocations', [])

    if yaml_n == num_agents and len(yaml_assign) == num_agents:
        assignment = [int(s) for s in yaml_assign]
        alloc_by_id = {int(a['agent_id']): a for a in yaml_allocs}
        wps_list = []
        for i in range(num_agents):
            if i in alloc_by_id and len(alloc_by_id[i].get('waypoints', [])) > 0:
                wps_list.append(np.asarray(alloc_by_id[i]['waypoints'], dtype=np.float64))
            else:
                _, wps = compute_strip_and_waypoints(assignment[i], num_agents, env_x, env_y, lane_sp, mx, my)
                wps_list.append(wps)
        return assignment, wps_list

    assignment = list(range(num_agents))
    wps_list = [
        compute_strip_and_waypoints(i, num_agents, env_x, env_y, lane_sp, mx, my)[1]
        for i in range(num_agents)
    ]
    return assignment, wps_list


# ==============================================================================
# 2. Pure-Python CDR_LE Decoders (Fallback when rosbag2_py is Unavailable)
# ==============================================================================
def _read_align(offset: int, align: int) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def _decode_pose_stamped_cdr(data: bytes) -> Dict:
    if len(data) < 4 or data[0:2] != b'\x00\x01':
        raise ValueError('Unsupported CDR encapsulation (expected CDR_LE).')
    payload = data[4:]
    off = 0
    sec, nanosec = struct.unpack_from('<iI', payload, off)
    off += 8
    off = _read_align(off, 4)
    (str_len,) = struct.unpack_from('<I', payload, off)
    off += 4
    frame_id = payload[off:off + max(0, str_len - 1)].decode('utf-8', errors='replace')
    off += str_len
    off = _read_align(off, 8)
    x, y, z, qx, qy, qz, qw = struct.unpack_from('<7d', payload, off)
    return {
        'stamp_sec': sec + nanosec * 1e-9,
        'frame_id': frame_id,
        'x': x,
        'y': y,
        'z': z,
        'qx': qx,
        'qy': qy,
        'qz': qz,
        'qw': qw,
    }


def _decode_twist_cdr(data: bytes) -> Dict:
    if len(data) < 4 or data[0:2] != b'\x00\x01':
        raise ValueError('Unsupported CDR encapsulation (expected CDR_LE).')
    lx, ly, lz, ax, ay, az = struct.unpack_from('<6d', data[4:], 0)
    return {'lx': lx, 'ly': ly, 'lz': lz, 'ax': ax, 'ay': ay, 'az': az}


# ==============================================================================
# 3. Rosbag2 Readers (ROS 2 Humble Primary + SQLite3 Fallback)
# ==============================================================================
def inspect_bag_metadata(bag_dir: str) -> Dict:
    """Print rosbag2 metadata.yaml summary if present."""
    meta_path = os.path.join(bag_dir, 'metadata.yaml')
    if not os.path.exists(meta_path):
        print(f"[warn] metadata.yaml not found in '{bag_dir}'.")
        return {}
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = yaml.safe_load(f) or {}
    info = meta.get('rosbag2_bagfile_information', {})
    dur_s = int(info.get('duration', {}).get('nanoseconds', 0)) * 1e-9
    print(f"\n=== Bag Metadata: {bag_dir} ===")
    print(
        f"Storage : {info.get('storage_identifier', 'unknown')} | "
        f"Duration: {dur_s:.2f} s | Total msgs: {info.get('message_count', 0)}"
    )
    for item in sorted(
        info.get('topics_with_message_count', []),
        key=lambda e: e['topic_metadata']['name'],
    ):
        tm = item['topic_metadata']
        print(f"  {tm['name']:<18s} | {tm['type']:<30s} | {int(item['message_count']):4d} msgs")
    return info


def read_bag_rosbag2(bag_dir: str, storage_id: str = 'sqlite3'):
    """Primary reader using native ROS 2 Humble `rosbag2_py.SequentialReader`."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=bag_dir, storage_id=storage_id),
        rosbag2_py.ConverterOptions(
            input_serialization_format='cdr',
            output_serialization_format='cdr',
        ),
    )
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    msg_classes = {name: get_message(tt) for name, tt in topic_types.items()}
    pose_re = re.compile(r'^/agent_(\d+)/pose$')
    vel_re = re.compile(r'^/agent_(\d+)/vel$')

    poses: Dict[int, List[Tuple[float, float, float]]] = {}
    vels: Dict[int, List[Tuple[float, float, float]]] = {}

    while reader.has_next():
        topic, raw_bytes, bag_ts_ns = reader.read_next()
        bag_t = bag_ts_ns * 1e-9
        cls = msg_classes.get(topic)
        if cls is None:
            continue
        msg = deserialize_message(raw_bytes, cls)
        mp = pose_re.match(topic)
        mv = vel_re.match(topic)
        if mp:
            aid = int(mp.group(1))
            hdr_t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            t_use = hdr_t if hdr_t > 0.0 else bag_t
            poses.setdefault(aid, []).append(
                (t_use, float(msg.pose.position.x), float(msg.pose.position.y))
            )
        elif mv:
            aid = int(mv.group(1))
            vels.setdefault(aid, []).append((bag_t, float(msg.linear.x), float(msg.linear.y)))

    return poses, vels


def read_bag_sqlite_fallback(bag_dir: str):
    """Pure-Python sqlite3 + CDR_LE fallback reader (no ROS 2 runtime needed)."""
    db_files = sorted(f for f in os.listdir(bag_dir) if f.endswith('.db3'))
    if not db_files:
        raise FileNotFoundError(f"No .db3 file found inside '{bag_dir}'.")
    pose_re = re.compile(r'^/agent_(\d+)/pose$')
    vel_re = re.compile(r'^/agent_(\d+)/vel$')

    poses: Dict[int, List[Tuple[float, float, float]]] = {}
    vels: Dict[int, List[Tuple[float, float, float]]] = {}

    for db_name in db_files:
        conn = sqlite3.connect(os.path.join(bag_dir, db_name))
        try:
            cur = conn.cursor()
            topic_map = {
                tid: (name, tt)
                for tid, name, tt in cur.execute('SELECT id, name, type FROM topics')
            }
            for tid, ts_ns, blob in cur.execute(
                'SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp ASC'
            ):
                if tid not in topic_map:
                    continue
                topic, t_type = topic_map[tid]
                bag_t = ts_ns * 1e-9
                mp = pose_re.match(topic)
                mv = vel_re.match(topic)
                if mp and t_type == 'geometry_msgs/msg/PoseStamped':
                    aid = int(mp.group(1))
                    d = _decode_pose_stamped_cdr(blob)
                    t_use = d['stamp_sec'] if d['stamp_sec'] > 0.0 else bag_t
                    poses.setdefault(aid, []).append((t_use, d['x'], d['y']))
                elif mv and t_type == 'geometry_msgs/msg/Twist':
                    aid = int(mv.group(1))
                    d = _decode_twist_cdr(blob)
                    vels.setdefault(aid, []).append((bag_t, d['lx'], d['ly']))
        finally:
            conn.close()

    return poses, vels


def load_and_evaluate_bag(
    bag_dir: str,
    cfg: Dict,
    backend: str = 'auto',
    storage_id: str = 'sqlite3',
) -> Dict:
    """Read rosbag2, align timestamps, and compute synchronized coverage/overlap history."""
    if not os.path.isdir(bag_dir):
        raise FileNotFoundError(f"Bag directory '{bag_dir}' does not exist.")

    info = inspect_bag_metadata(bag_dir)
    if info.get('storage_identifier'):
        storage_id = str(info['storage_identifier'])

    if backend in ('auto', 'rosbag2'):
        try:
            poses_raw, vels_raw = read_bag_rosbag2(bag_dir, storage_id=storage_id)
            used_backend = 'rosbag2_py'
        except Exception as exc:
            if backend == 'rosbag2':
                raise
            print(f"[info] rosbag2_py unavailable ({type(exc).__name__}); using sqlite3 CDR fallback.")
            poses_raw, vels_raw = read_bag_sqlite_fallback(bag_dir)
            used_backend = 'sqlite3_fallback'
    else:
        poses_raw, vels_raw = read_bag_sqlite_fallback(bag_dir)
        used_backend = 'sqlite3_fallback'

    if not poses_raw:
        raise RuntimeError(
            f"No '/agent_<i>/pose' (PoseStamped) messages found in '{bag_dir}'. "
            "Check that STUDENT TASK 1 & 2 in sim_node_lab1.py were completed before recording."
        )

    agent_ids = sorted(poses_raw.keys())
    num_agents = max(agent_ids) + 1

    # Align timestamps relative to earliest pose sample
    t0 = min(min(r[0] for r in poses_raw[aid]) for aid in agent_ids)
    t0_vel = None
    if vels_raw:
        non_empty = [vels_raw[aid] for aid in vels_raw if vels_raw[aid]]
        if non_empty:
            t0_vel = min(min(r[0] for r in rows) for rows in non_empty)

    poses: Dict[int, np.ndarray] = {}
    vels: Dict[int, np.ndarray] = {}
    all_events: List[Tuple[float, int, float, float]] = []

    for aid in agent_ids:
        arr = np.asarray(poses_raw[aid], dtype=np.float64)
        arr = arr[np.argsort(arr[:, 0])]
        arr[:, 0] -= t0
        poses[aid] = arr
        for tk, xk, yk in arr:
            all_events.append((tk, aid, xk, yk))

        if aid in vels_raw and len(vels_raw[aid]) > 0:
            varr = np.asarray(vels_raw[aid], dtype=np.float64)
            varr = varr[np.argsort(varr[:, 0])]
            ref_t0 = t0 if abs(varr[0, 0] - t0) < 120.0 else (t0_vel if t0_vel is not None else t0)
            varr[:, 0] -= ref_t0
            vels[aid] = varr
        else:
            # Finite-difference velocity fallback if /agent_i/vel was not recorded
            if len(arr) >= 2:
                dt_arr = np.maximum(np.diff(arr[:, 0]), 1e-3)
                vx = np.append(np.diff(arr[:, 1]) / dt_arr, 0.0)
                vy = np.append(np.diff(arr[:, 2]) / dt_arr, 0.0)
                vels[aid] = np.column_stack([arr[:, 0], vx, vy])
            else:
                vels[aid] = np.zeros((len(arr), 3), dtype=np.float64)

    has_recorded_vel = any(len(vels_raw.get(aid, [])) > 0 for aid in agent_ids)
    all_events.sort(key=lambda e: e[0])

    # Build uniform playback grid (dt from YAML, default 0.1 s)
    arena = cfg['arena_params']
    cov_cfg = cfg['coverage_params']
    dt_sim = float(cfg['sweep_params'].get('dt', 0.1))
    env_x = float(arena['env_size_x'])
    env_y = float(arena['env_size_y'])
    res = float(arena['grid_resolution'])
    cov_mode = str(cov_cfg.get('coverage_mode', 'footprint_radius')).strip().lower()
    sensor_r = float(cov_cfg.get('sensor_radius', 0.55))

    nx = int(math.ceil(env_x / res))
    ny = int(math.ceil(env_y / res))
    total_cells = nx * ny
    xc = (np.arange(nx) + 0.5) * res
    yc = (np.arange(ny) + 0.5) * res
    gx, gy = np.meshgrid(xc, yc)

    t_end = max(float(arr[-1, 0]) for arr in poses.values())
    t_grid = np.arange(0.0, max(t_end, dt_sim) + 1e-9, dt_sim)
    grid_pos = np.full((len(t_grid), num_agents, 2), np.nan)
    grid_vel = np.zeros((len(t_grid), num_agents, 2))

    for aid in agent_ids:
        arr = poses[aid]
        varr = vels[aid]
        grid_pos[:, aid, 0] = np.interp(t_grid, arr[:, 0], arr[:, 1])
        grid_pos[:, aid, 1] = np.interp(t_grid, arr[:, 0], arr[:, 2])
        if len(varr) >= 2:
            grid_vel[:, aid, 0] = np.interp(t_grid, varr[:, 0], varr[:, 1])
            grid_vel[:, aid, 1] = np.interp(t_grid, varr[:, 0], varr[:, 2])

    # Replay all pose events chronologically to track visited & overlap cells over time
    visited_by_agent = np.zeros((num_agents, ny, nx), dtype=bool)
    count_grids = np.zeros((len(t_grid), ny, nx), dtype=np.int8)
    cov_pct = np.zeros(len(t_grid), dtype=np.float64)
    ov_pct = np.zeros(len(t_grid), dtype=np.float64)

    ev_idx = 0
    n_ev = len(all_events)
    for k, tk in enumerate(t_grid):
        while ev_idx < n_ev and all_events[ev_idx][0] <= tk + 1e-6:
            _, aid, xk, yk = all_events[ev_idx]
            if 0.0 <= xk <= env_x and 0.0 <= yk <= env_y:
                if cov_mode == 'footprint_radius':
                    visited_by_agent[aid] |= ((gx - xk) ** 2 + (gy - yk) ** 2 <= sensor_r ** 2)
                else:
                    ix = min(nx - 1, max(0, int(math.floor(xk / res))))
                    iy = min(ny - 1, max(0, int(math.floor(yk / res))))
                    visited_by_agent[aid, iy, ix] = True
            ev_idx += 1

        counts = np.sum(visited_by_agent, axis=0)
        count_grids[k] = np.clip(counts, 0, 2).astype(np.int8)
        cov_pct[k] = 100.0 * float(np.sum(counts >= 1)) / float(total_cells)
        ov_pct[k] = 100.0 * float(np.sum(counts >= 2)) / float(total_cells)

    final_counts = np.sum(visited_by_agent, axis=0)
    visited_cells = int(np.sum(final_counts >= 1))
    overlap_cells = int(np.sum(final_counts >= 2))
    gap_cells = total_cells - visited_cells

    # Per-agent path length and sweep completion time (last instant speed > 0.05 m/s)
    path_lengths: Dict[int, float] = {}
    completion_times: Dict[int, float] = {}
    for aid in agent_ids:
        arr = poses[aid]
        if len(arr) >= 2:
            diffs = np.diff(arr[:, 1:3], axis=0)
            path_lengths[aid] = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
            spd = np.hypot(grid_vel[:, aid, 0], grid_vel[:, aid, 1])
            moving = np.where(spd > 0.05)[0]
            completion_times[aid] = float(t_grid[moving[-1]]) if len(moving) > 0 else 0.0
        else:
            path_lengths[aid] = 0.0
            completion_times[aid] = 0.0

    strip_assignment, ref_waypoints = get_strip_map_for_run(cfg, num_agents)

    return {
        'bag_dir': bag_dir,
        'backend': used_backend,
        'agent_ids': agent_ids,
        'num_agents': num_agents,
        'has_recorded_vel': has_recorded_vel,
        'env_x': env_x,
        'env_y': env_y,
        'res': res,
        'nx': nx,
        'ny': ny,
        'total_cells': total_cells,
        'cov_mode': cov_mode,
        'sensor_r': sensor_r,
        'poses': poses,
        'vels': vels,
        't_grid': t_grid,
        'grid_pos': grid_pos,
        'grid_vel': grid_vel,
        'count_grids': count_grids,
        'cov_pct': cov_pct,
        'ov_pct': ov_pct,
        'visited_cells': visited_cells,
        'overlap_cells': overlap_cells,
        'gap_cells': gap_cells,
        'final_cov_pct': float(cov_pct[-1]),
        'final_ov_pct': float(ov_pct[-1]),
        'path_lengths': path_lengths,
        'total_path': float(sum(path_lengths.values())),
        'completion_times': completion_times,
        'team_completion_s': float(max(completion_times.values())) if completion_times else 0.0,
        'strip_assignment': strip_assignment,
        'ref_waypoints': ref_waypoints,
    }


def save_metrics_csv(data: Dict, csv_path: str) -> None:
    """Export time series and team summary statistics to CSV."""
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['time_s', 'coverage_pct', 'overlap_pct', 'gap_pct'])
        for t, c, o in zip(data['t_grid'], data['cov_pct'], data['ov_pct']):
            writer.writerow([f'{t:.2f}', f'{c:.2f}', f'{o:.2f}', f'{100.0 - c:.2f}'])
        writer.writerow([])
        writer.writerow(['summary_metric', 'value'])
        writer.writerow(['active_agents', len(data['agent_ids'])])
        writer.writerow(['total_cells', data['total_cells']])
        writer.writerow(['visited_cells', data['visited_cells']])
        writer.writerow(['overlap_cells', data['overlap_cells']])
        writer.writerow(['gap_cells', data['gap_cells']])
        writer.writerow(['final_coverage_pct', f"{data['final_cov_pct']:.2f}"])
        writer.writerow(['final_overlap_pct', f"{data['final_ov_pct']:.2f}"])
        writer.writerow(['team_completion_s', f"{data['team_completion_s']:.2f}"])
        writer.writerow(['total_path_length_m', f"{data['total_path']:.2f}"])
    print(f"Saved metrics CSV     : {csv_path}")


# ==============================================================================
# 4. Exact 16:9 Lecture-Style Animated Replay GIF
# ==============================================================================
def build_replay_gif(data: Dict, gif_path: str, fps: int = 12, dpi: int = 150) -> None:
    """Create a 16:9 white-background animated replay GIF matching Lecture 1/5 style."""
    env_x, env_y, res = data['env_x'], data['env_y'], data['res']
    n_ag = data['num_agents']
    aids = data['agent_ids']
    t_grid = data['t_grid']
    grid_pos = data['grid_pos']
    grid_vel = data['grid_vel']
    count_grids = data['count_grids']
    strip_assign = data['strip_assignment']
    ref_wps = data['ref_waypoints']

    # Subsample cleanly (~100 motion frames + brief start & end holds)
    stride = max(1, int(round(len(t_grid) / 100.0)))
    frame_indices = list(range(0, len(t_grid), stride))
    if frame_indices[-1] != len(t_grid) - 1:
        frame_indices.append(len(t_grid) - 1)
    frame_indices = ([0] * 10) + frame_indices + ([len(t_grid) - 1] * 18)

    fig = plt.figure(figsize=(11.2, 6.3), dpi=dpi)   # Exact 16:9 (1680 x 945 px at 150 DPI)
    fig.patch.set_facecolor('white')

    # Arena box geometry preserves exact arena aspect ratio inside [0.065..0.641] x [0.125..0.808]
    ax = fig.add_axes([0.065, 0.125, 0.576, 0.6826667])
    ax_info = fig.add_axes([0.668, 0.125, 0.312, 0.6826667])
    ax.set_facecolor('white')

    # Draw strip partitions and labels above top axis spine
    strip_w = env_x / float(n_ag)
    for s in range(n_ag):
        x_min = s * strip_w
        ax.add_patch(Rectangle(
            (x_min, 0.0), strip_w, env_y,
            facecolor=STRIP_SHADES[s % len(STRIP_SHADES)], edgecolor=SLATE,
            lw=1.1, ls='--', alpha=0.26, zorder=0,
        ))
        ax.text(
            x_min + 0.5 * strip_w, env_y + 0.15, f'S{s}',
            ha='center', va='bottom', fontsize=11.5, fontweight='bold', color=NAVY, zorder=4,
        )

    # Dashed planned lawnmower paths
    for i in range(n_ag):
        col = AGENT_COLORS[i % len(AGENT_COLORS)]
        wps = ref_wps[i]
        ax.plot(wps[:, 0], wps[:, 1], color=col, ls=':', lw=1.2, alpha=0.62, zorder=2)

    cmap_cov = ListedColormap(['#FFFFFF', '#6EE7B7', '#F59E0B'])
    img = ax.imshow(
        count_grids[0], extent=(0.0, env_x, 0.0, env_y), origin='lower',
        cmap=cmap_cov, vmin=0, vmax=2, alpha=0.62, interpolation='nearest', zorder=1,
    )

    ax.set_xticks(np.arange(0.0, env_x + 0.01, 2.0))
    ax.set_yticks(np.arange(0.0, env_y + 0.01, 2.0))
    ax.set_xticks(np.arange(0.0, env_x + 0.01, res), minor=True)
    ax.set_yticks(np.arange(0.0, env_y + 0.01, res), minor=True)
    ax.grid(which='minor', color=GRID_GRAY, ls=':', lw=0.55, zorder=1)
    ax.grid(which='major', color='#94A3B8', ls=':', lw=0.80, zorder=1)

    ax.set_xlim(0.0, env_x)
    ax.set_ylim(0.0, env_y)
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)', fontsize=13.5, fontweight='bold', color=BLACK, labelpad=3)
    ax.set_ylabel('y (m)', fontsize=13.5, fontweight='bold', color=BLACK, labelpad=3)
    ax.tick_params(axis='both', labelsize=12.0, colors=BLACK, pad=3)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight('bold')
    for sp in ax.spines.values():
        sp.set_edgecolor(BLACK)
        sp.set_linewidth(1.8)

    # Top header
    fig.text(
        0.50, 0.942,
        f"Lab 1 Rosbag Replay: Reciprocal Area Sweeping ({len(aids)} Agents)",
        ha='center', va='center', fontsize=15.5, fontweight='bold', color=BLACK,
    )
    vel_lbl = 'recorded /agent_i/vel' if data['has_recorded_vel'] else 'pose finite-diff.'
    mode_lbl = (
        f"{data['cov_mode']} (r={data['sensor_r']:.2f} m)"
        if data['cov_mode'] == 'footprint_radius' else data['cov_mode']
    )
    fig.text(
        0.50, 0.882,
        f"Arena: {env_x:.0f} x {env_y:.0f} m  |  Grid: {res:.2f} m  |  Mode: {mode_lbl}  |  Vel: {vel_lbl}",
        ha='center', va='center', fontsize=11.8, fontweight='bold', color=SLATE,
    )

    # Bottom-right time badge inside arena
    time_badge = ax.text(
        0.980, 0.040, f"t = 0.0 / {t_grid[-1]:.1f} s",
        transform=ax.transAxes, ha='right', va='bottom',
        fontsize=12.0, fontweight='bold', color=BLACK,
        bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor=BLACK, lw=1.4),
        zorder=12,
    )

    # Right sidebar (1 data unit = 1.00 inch)
    ax_info.set_facecolor('white')
    ax_info.set_xlim(0.0, 3.4944)
    ax_info.set_ylim(0.0, 4.3008)
    ax_info.set_aspect('equal')
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    for sp in ax_info.spines.values():
        sp.set_visible(False)

    # Card 1: Grid Key
    ax_info.add_patch(FancyBboxPatch(
        (0.06, 3.06), 3.37, 1.18, boxstyle='round,pad=0.0,rounding_size=0.09',
        facecolor='white', edgecolor=NAVY, lw=1.5, zorder=1,
    ))
    ax_info.text(1.745, 4.00, 'Coverage Grid Key', ha='center', va='center',
                 fontsize=12.5, fontweight='bold', color=BLACK)
    for ky, fc, lbl in (
        (3.66, '#6EE7B7', 'Visited (>= 1 agent)'),
        (3.41, '#F59E0B', 'Overlap (>= 2 agents)'),
        (3.17, '#FFFFFF', 'Unvisited gap'),
    ):
        ax_info.add_patch(Rectangle(
            (0.28, ky - 0.075), 0.30, 0.15,
            facecolor=fc, edgecolor=NAVY, lw=1.2, alpha=0.80, zorder=3,
        ))
        ax_info.text(0.72, ky, lbl, ha='left', va='center',
                     fontsize=11.8, fontweight='bold', color=NAVY)

    # Card 2: Live Team Performance Readout
    ax_info.add_patch(FancyBboxPatch(
        (0.06, 1.54), 3.37, 1.38, boxstyle='round,pad=0.0,rounding_size=0.09',
        facecolor='white', edgecolor=NAVY, lw=1.8, zorder=1,
    ))
    ax_info.text(1.745, 2.70, 'Live Team Performance', ha='center', va='center',
                 fontsize=12.5, fontweight='bold', color=BLACK)
    cov_txt = ax_info.text(1.745, 2.31, 'Coverage:   0.0%', ha='center', va='center',
                           fontsize=13.5, fontweight='bold', color=EMERALD_DARK)
    ov_txt = ax_info.text(1.745, 1.98, 'Overlap:    0.0%', ha='center', va='center',
                          fontsize=13.5, fontweight='bold', color=AMBER_DARK)
    gap_txt = ax_info.text(1.745, 1.69, f"Gaps: {data['total_cells']}/{data['total_cells']} cells",
                           ha='center', va='center', fontsize=11.8, fontweight='bold', color=SLATE)

    # Card 3: Active Agents Legend (supports 4 or 7 agents cleanly in 2 columns)
    ax_info.add_patch(FancyBboxPatch(
        (0.06, 0.04), 3.37, 1.36, boxstyle='round,pad=0.0,rounding_size=0.09',
        facecolor='white', edgecolor='#CBD5E1', lw=1.4, zorder=1,
    ))
    ax_info.text(1.745, 1.22, 'Active Agents (Strip)', ha='center', va='center',
                 fontsize=12.2, fontweight='bold', color=BLACK)
    y_step = 0.24 if len(aids) > 4 else 0.30
    y_top = 0.96 if len(aids) > 4 else 0.88
    f_sz = 10.5 if len(aids) > 4 else 11.8
    for idx_a, aid in enumerate(aids[:8]):
        col_i = idx_a % 2
        row_i = idx_a // 2
        rx = 0.25 + col_i * 1.66
        ry = y_top - row_i * y_step
        c = AGENT_COLORS[aid % len(AGENT_COLORS)]
        s_idx = strip_assign[aid] if aid < len(strip_assign) else aid
        ax_info.scatter([rx], [ry], s=62, facecolor=c, edgecolor=NAVY, lw=1.1, zorder=3)
        ax_info.text(rx + 0.15, ry, f'/agent_{aid} (S{s_idx})', ha='left', va='center',
                     fontsize=f_sz, fontweight='bold', color=NAVY)

    # Dynamic trajectory lines, markers, and velocity arrows
    trail_lines, agent_dots = [], []
    for aid in aids:
        col = AGENT_COLORS[aid % len(AGENT_COLORS)]
        ln, = ax.plot([], [], color=col, lw=2.1, alpha=0.92, zorder=4)
        pt, = ax.plot([], [], 'o', color=col, ms=9.0, mec=BLACK, mew=1.2, zorder=6)
        trail_lines.append(ln)
        agent_dots.append(pt)

    vel_arrows: List[FancyArrowPatch] = []

    def update(frame_no):
        for arr in vel_arrows:
            arr.remove()
        vel_arrows.clear()

        k = frame_indices[frame_no]
        tk = float(t_grid[k])
        img.set_data(count_grids[k])
        time_badge.set_text(f"t = {tk:4.1f} / {t_grid[-1]:.1f} s")

        for idx_a, aid in enumerate(aids):
            xs = grid_pos[: k + 1, aid, 0]
            ys = grid_pos[: k + 1, aid, 1]
            trail_lines[idx_a].set_data(xs, ys)
            px, py = float(grid_pos[k, aid, 0]), float(grid_pos[k, aid, 1])
            agent_dots[idx_a].set_data([px], [py])

            vx, vy = float(grid_vel[k, aid, 0]), float(grid_vel[k, aid, 1])
            spd = math.hypot(vx, vy)
            if spd > 0.08 and np.isfinite(px) and np.isfinite(py):
                scale = 0.72 / max(spd, 0.65)
                arrow = FancyArrowPatch(
                    (px, py), (px + vx * scale, py + vy * scale),
                    arrowstyle='-|>,head_length=5.0,head_width=3.2',
                    color=BLACK, lw=1.8, zorder=7,
                )
                ax.add_patch(arrow)
                vel_arrows.append(arrow)

        cov_v = float(data['cov_pct'][k])
        ov_v = float(data['ov_pct'][k])
        gaps_v = int(np.sum(count_grids[k] == 0))
        cov_txt.set_text(f"Coverage:  {cov_v:5.1f}%")
        ov_txt.set_text(f"Overlap:   {ov_v:5.1f}%")
        gap_txt.set_text(f"Gaps: {gaps_v} / {data['total_cells']} cells")
        return []

    ani = FuncAnimation(fig, update, frames=len(frame_indices), interval=1000 // fps, blit=False)
    ani.save(gif_path, writer=PillowWriter(fps=fps), savefig_kwargs={'facecolor': 'white'})
    plt.close(fig)
    print(f"Saved replay GIF      : {gif_path} ({int(round(11.2 * dpi))} x {int(round(6.3 * dpi))} px, {len(frame_indices)} frames)")


# ==============================================================================
# 5. Team Performance Plot: Coverage % & Overlap % vs Time + Final 2-D Map
# ==============================================================================
def build_performance_plot(data: Dict, png_path: str) -> None:
    """Plot (a) Coverage % & Overlap % through time and (b) final 2-D coverage map."""
    env_x, env_y, res = data['env_x'], data['env_y'], data['res']
    n_ag = data['num_agents']
    aids = data['agent_ids']
    t_grid = data['t_grid']
    cov = data['cov_pct']
    ov = data['ov_pct']

    rc_bold = {'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold'}
    with plt.rc_context(rc_bold):
        fig = plt.figure(figsize=(12.0, 5.1), dpi=300)
        fig.patch.set_facecolor('white')

        # Generous vertical margins so S0..S6 never touch Panel (b) title and legend clears x(m)
        ax1 = fig.add_axes([0.075, 0.205, 0.415, 0.600])
        ax2 = fig.add_axes([0.555, 0.205, 0.415, 0.600])

        # --- Panel (a): Coverage % and Overlap % Through Time ---
        ax1.set_facecolor('white')
        ax1.plot(t_grid, cov, color=EMERALD, ls='-', lw=2.8, label='Coverage (%)', zorder=4)
        ax1.plot(t_grid, ov, color=AMBER, ls='--', lw=2.6, label='Overlap (%)', zorder=4)
        ax1.fill_between(t_grid, cov, 100.0, color='#E2E8F0', alpha=0.45, label='Unvisited gap (%)', zorder=1)
        ax1.axhline(100.0, color=SLATE, ls=':', lw=1.3, zorder=2)

        ax1.text(
            0.97, 0.46,
            f"Final cov.: {data['final_cov_pct']:.1f}%\n"
            f"Final overlap: {data['final_ov_pct']:.1f}%\n"
            f"Finish time: {data['team_completion_s']:.1f} s",
            transform=ax1.transAxes, ha='right', va='center',
            fontsize=11.0, fontweight='bold', color=NAVY,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=NAVY, lw=1.2),
        )

        ax1.set_xlim(0.0, max(1.0, float(t_grid[-1])))
        ax1.set_ylim(0.0, 108.0)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_title('(a) Coverage & Overlap Through Time', fontsize=13.0, color=BLACK, pad=10)
        ax1.set_xlabel('Elapsed time t (s)', fontsize=12.0, color=BLACK, labelpad=4)
        ax1.set_ylabel('Workspace cells (%)', fontsize=12.0, color=BLACK, labelpad=4)
        ax1.tick_params(labelsize=11.5, colors=BLACK)
        ax1.grid(True, ls=':', color=GRID_GRAY)
        for sp in ax1.spines.values():
            sp.set_edgecolor(BLACK)
            sp.set_linewidth(1.7)
        ax1.legend(loc='upper left', fontsize=10.5, frameon=True, facecolor='white', edgecolor=NAVY)

        # --- Panel (b): Final 2-D Coverage & Overlap Map ---
        ax2.set_facecolor('white')
        strip_w = env_x / float(n_ag)
        for s in range(n_ag):
            x_min = s * strip_w
            ax2.add_patch(Rectangle(
                (x_min, 0.0), strip_w, env_y,
                facecolor='none', edgecolor=SLATE, lw=1.15, ls='--', zorder=2,
            ))
            ax2.text(
                x_min + 0.5 * strip_w, env_y + 0.18, f'S{s}',
                ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=NAVY,
            )

        cmap_cov = ListedColormap(['#FFFFFF', '#6EE7B7', '#F59E0B'])
        ax2.imshow(
            data['count_grids'][-1], extent=(0.0, env_x, 0.0, env_y), origin='lower',
            cmap=cmap_cov, vmin=0, vmax=2, alpha=0.65, interpolation='nearest', zorder=1,
        )
        ax2.set_xticks(np.arange(0.0, env_x + 0.01, 2.0))
        ax2.set_yticks(np.arange(0.0, env_y + 0.01, 2.0))
        ax2.set_xticks(np.arange(0.0, env_x + 0.01, res), minor=True)
        ax2.set_yticks(np.arange(0.0, env_y + 0.01, res), minor=True)
        ax2.grid(which='minor', color=GRID_GRAY, ls=':', lw=0.5, zorder=1)

        for aid in aids:
            col = AGENT_COLORS[aid % len(AGENT_COLORS)]
            arr = data['poses'][aid]
            ax2.plot(arr[:, 1], arr[:, 2], color=col, lw=1.9, zorder=3)
            ax2.scatter(arr[0, 1], arr[0, 2], s=42, facecolor='white', edgecolor=col, lw=1.6, zorder=4)
            ax2.scatter(arr[-1, 1], arr[-1, 2], marker='*', s=115, facecolor=col, edgecolor=BLACK, lw=0.8, zorder=5)

        ax2.set_xlim(0.0, env_x)
        ax2.set_ylim(0.0, env_y)
        ax2.set_aspect('equal')
        ax2.set_title('(b) Final Coverage & Overlap Map', fontsize=13.0, color=BLACK, pad=22)
        ax2.set_xlabel('x (m)', fontsize=12.0, color=BLACK, labelpad=4)
        ax2.set_ylabel('y (m)', fontsize=12.0, color=BLACK, labelpad=4)
        ax2.tick_params(labelsize=11.5, colors=BLACK)
        for sp in ax2.spines.values():
            sp.set_edgecolor(BLACK)
            sp.set_linewidth(1.7)

        patches = [
            Patch(facecolor='#6EE7B7', edgecolor=NAVY, alpha=0.8, label=f"Visited ({data['visited_cells']})"),
            Patch(facecolor='#F59E0B', edgecolor=NAVY, alpha=0.8, label=f"Overlap ({data['overlap_cells']})"),
            Patch(facecolor='#FFFFFF', edgecolor=NAVY, label=f"Gap ({data['gap_cells']})"),
        ]
        fig.legend(
            handles=patches, loc='lower center', bbox_to_anchor=(0.763, 0.025),
            ncol=3, frameon=False, fontsize=10.5, handlelength=1.2, columnspacing=1.0,
        )

        mode_str = (
            f"{data['cov_mode']}, r = {data['sensor_r']:.2f} m"
            if data['cov_mode'] == 'footprint_radius' else data['cov_mode']
        )
        fig.suptitle(
            f"Lab 1 Team Performance Summary ({len(aids)} Agents  |  {mode_str}, grid = {res:.2f} m)",
            fontsize=14.0, fontweight='bold', color=BLACK, y=0.955,
        )
        fig.savefig(png_path, dpi=300, facecolor='white')
        plt.close(fig)
    print(f"Saved performance PNG : {png_path}")


# ==============================================================================
# 6. Trajectories Plot: x(t), y(t), speed(t)
# ==============================================================================
def build_trajectories_plot(data: Dict, png_path: str) -> None:
    """Plot x(t), y(t), and linear speed vs time for all recorded agents."""
    env_x, env_y = data['env_x'], data['env_y']
    aids = data['agent_ids']
    t_grid = data['t_grid']
    max_spd = 0.0
    for aid in aids:
        spd = np.hypot(data['grid_vel'][:, aid, 0], data['grid_vel'][:, aid, 1])
        if len(spd):
            max_spd = max(max_spd, float(np.max(spd)))
    spd_ylim = max(0.85, max_spd * 1.25)

    rc_bold = {'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold'}
    with plt.rc_context(rc_bold):
        fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.05), dpi=300)
        fig.patch.set_facecolor('white')

        for idx_a, aid in enumerate(aids):
            col = AGENT_COLORS[aid % len(AGENT_COLORS)]
            ls = ['-', '--', '-.', ':'][idx_a % 4]
            arr = data['poses'][aid]
            axs[0].plot(arr[:, 0], arr[:, 1], color=col, lw=2.0, label=f'/agent_{aid}')
            axs[1].plot(arr[:, 0], arr[:, 2], color=col, ls=ls, lw=1.9, label=f'/agent_{aid}')
            spd = np.hypot(data['grid_vel'][:, aid, 0], data['grid_vel'][:, aid, 1])
            axs[2].plot(t_grid, spd, color=col, ls=ls, lw=1.8, label=f'/agent_{aid}')

        specs = [
            ('x(t) Position', 'x (m)', (-0.3, env_x + 0.4)),
            ('y(t) Position', 'y (m)', (-0.3, env_y + 0.4)),
            ('Speed vs Time', 'Speed (m/s)', (-0.04, spd_ylim)),
        ]
        for ax, (ttl, yl, lim) in zip(axs, specs):
            ax.set_facecolor('white')
            ax.set_xlim(0.0, max(1.0, float(t_grid[-1])))
            ax.set_ylim(*lim)
            ax.set_title(ttl, fontsize=13.0, color=BLACK, pad=6)
            ax.set_xlabel('Elapsed time t (s)', fontsize=12.0, color=BLACK)
            ax.set_ylabel(yl, fontsize=12.0, color=BLACK)
            ax.tick_params(labelsize=11.5, colors=BLACK)
            ax.grid(True, ls=':', color=GRID_GRAY)
            for sp in ax.spines.values():
                sp.set_edgecolor(BLACK)
                sp.set_linewidth(1.6)

        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc='upper center', bbox_to_anchor=(0.50, 0.985),
            ncol=min(7, len(aids)), frameon=True, facecolor='white', edgecolor=BLACK,
            fontsize=10.8, handlelength=1.4, columnspacing=0.9,
        )
        plt.subplots_adjust(left=0.06, right=0.985, bottom=0.18, top=0.77, wspace=0.25)
        fig.savefig(png_path, dpi=300, facecolor='white')
        plt.close(fig)
    print(f"Saved trajectories PNG: {png_path}")


# ==============================================================================
# 7. Side-by-Side Comparison Plot (e.g., 4 Agents vs 7 Agents)
# ==============================================================================
def build_comparison_plot(data_a: Dict, data_b: Dict, png_path: str) -> None:
    """Compare Coverage % and Overlap % through time across two recorded bags."""
    na, nb = len(data_a['agent_ids']), len(data_b['agent_ids'])
    lbl_a = f'{na} agents' if na != nb else f'Run A ({na} agents)'
    lbl_b = f'{nb} agents' if na != nb else f'Run B ({nb} agents)'
    t_max = max(float(data_a['t_grid'][-1]), float(data_b['t_grid'][-1]))

    rc_bold = {'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold'}
    with plt.rc_context(rc_bold):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=300)
        fig.patch.set_facecolor('white')

        ax1.plot(data_a['t_grid'], data_a['cov_pct'], color=BLUE, ls='-', lw=2.6, label=lbl_a)
        ax1.plot(data_b['t_grid'], data_b['cov_pct'], color=EMERALD, ls='--', lw=2.6, label=lbl_b)
        ax1.axhline(100.0, color=SLATE, ls=':', lw=1.2)
        ax1.set_title('(a) Coverage % Comparison', fontsize=13.5, color=BLACK, pad=8)
        ax1.set_ylabel('Visited cells (%)', fontsize=12.5, color=BLACK)
        ax1.set_ylim(0.0, 108.0)

        ax2.plot(data_a['t_grid'], data_a['ov_pct'], color=BLUE, ls='-', lw=2.6, label=lbl_a)
        ax2.plot(data_b['t_grid'], data_b['ov_pct'], color=AMBER, ls='--', lw=2.6, label=lbl_b)
        ax2.set_title('(b) Overlap % Comparison', fontsize=13.5, color=BLACK, pad=8)
        ax2.set_ylabel('Cells visited by >= 2 agents (%)', fontsize=12.5, color=BLACK)
        ov_max = max(float(data_a['ov_pct'].max()), float(data_b['ov_pct'].max()), 5.0)
        ax2.set_ylim(-0.5, ov_max * 1.32)

        for ax in (ax1, ax2):
            ax.set_facecolor('white')
            ax.set_xlim(0.0, t_max)
            ax.set_xlabel('Elapsed time t (s)', fontsize=12.5, color=BLACK)
            ax.tick_params(labelsize=12.0, colors=BLACK)
            ax.grid(True, ls=':', color=GRID_GRAY)
            for sp in ax.spines.values():
                sp.set_edgecolor(BLACK)
                sp.set_linewidth(1.7)
            ax.legend(loc='best', fontsize=11.5, frameon=True, facecolor='white', edgecolor=NAVY)

        fig.suptitle(
            f"Lab 1 Scalability Comparison: {lbl_a} vs {lbl_b}",
            fontsize=14.5, fontweight='bold', color=BLACK, y=0.96,
        )
        plt.subplots_adjust(left=0.075, right=0.975, bottom=0.17, top=0.81, wspace=0.23)
        fig.savefig(png_path, dpi=300, facecolor='white')
        plt.close(fig)

    print(f"\n=== Comparison Summary ({lbl_a} vs {lbl_b}) ===")
    print(f"  {'Metric':<26s} | {lbl_a:>14s} | {lbl_b:>14s}")
    print(f"  {'-' * 60}")
    print(f"  {'Final coverage (%)':<26s} | {data_a['final_cov_pct']:13.1f}% | {data_b['final_cov_pct']:13.1f}%")
    print(f"  {'Final overlap (%)':<26s} | {data_a['final_ov_pct']:13.1f}% | {data_b['final_ov_pct']:13.1f}%")
    print(f"  {'Gap cells (of ' + str(data_a['total_cells']) + ')':<26s} | {data_a['gap_cells']:14d} | {data_b['gap_cells']:14d}")
    print(f"  {'Team completion (s)':<26s} | {data_a['team_completion_s']:13.1f}s | {data_b['team_completion_s']:13.1f}s")
    print(f"  {'Total path length (m)':<26s} | {data_a['total_path']:13.2f}m | {data_b['total_path']:13.2f}m")
    print(f"Saved comparison PNG  : {png_path}")


# ==============================================================================
# 8. CLI Entry Point
# ==============================================================================
def main(args=None):
    parser = argparse.ArgumentParser(
        description='Replay a Lab 1 rosbag2 recording and plot team coverage & overlap performance.'
    )
    parser.add_argument('--bag', required=True, help='Path to primary rosbag2 directory.')
    parser.add_argument('--compare', default=None, help='Optional second rosbag2 directory (e.g., 7-agent run).')
    parser.add_argument('--config', default='sim_lab1_params.yml', help='Path to sim_lab1_params.yml.')
    parser.add_argument('--out-prefix', default='results/lab1_run', help='Prefix for saved PNG/GIF/CSV files.')
    parser.add_argument('--backend', choices=['auto', 'rosbag2', 'sqlite'], default='auto')
    parser.add_argument('--storage', default='sqlite3')
    parser.add_argument('--fps', type=int, default=12, help='Replay GIF frames per second.')
    parser.add_argument('--dpi', type=int, default=150, help='Replay GIF resolution (150 -> 1680x945 px).')
    parser.add_argument('--no-gif', action='store_true', help='Skip GIF export for faster plot-only runs.')
    parsed = parser.parse_args(args)

    out_dir = os.path.dirname(parsed.out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cfg = load_lab1_config(parsed.config)
    data = load_and_evaluate_bag(parsed.bag, cfg, backend=parsed.backend, storage_id=parsed.storage)

    print(
        f"\n=== Replay Summary ({data['backend']}, {len(data['agent_ids'])} agents) ===\n"
        f"  Final coverage  : {data['final_cov_pct']:.2f}% ({data['visited_cells']}/{data['total_cells']} cells)\n"
        f"  Final overlap   : {data['final_ov_pct']:.2f}% ({data['overlap_cells']} cells)\n"
        f"  Gap cells       : {data['gap_cells']} cells\n"
        f"  Finish time     : {data['team_completion_s']:.1f} s | Total path: {data['total_path']:.2f} m"
    )

    save_metrics_csv(data, f"{parsed.out_prefix}_metrics.csv")
    build_performance_plot(data, f"{parsed.out_prefix}_performance.png")
    build_trajectories_plot(data, f"{parsed.out_prefix}_trajectories.png")
    if not parsed.no_gif:
        build_replay_gif(data, f"{parsed.out_prefix}_replay.gif", fps=parsed.fps, dpi=parsed.dpi)

    if parsed.compare:
        data_b = load_and_evaluate_bag(parsed.compare, cfg, backend=parsed.backend, storage_id=parsed.storage)
        build_comparison_plot(data, data_b, f"{parsed.out_prefix}_compare.png")


if __name__ == '__main__':
    main()
