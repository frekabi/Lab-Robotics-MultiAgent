#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab3_init.py
Location:           <swarm_ws>/src/swarm_ros_bridge/sim_lab3_init.py
Description:        Environment Initialisation & Graph Diagnostics Script for
                    Lab 3: Swarm Flocking & Formation Control (COMP4241).

                    Generates `<swarm_ws>/sim_lab3_params.yml` and saves a
                    high-resolution environment & communication-graph preview
                    PNG under `results/` for two scenarios consistent
                    with the Formation Control coursework:
                      1. 'flocking'        : Leaderless Flocking (Olfati-Saber)
                      2. 'leader_follower' : Viscoelastic Leader-Follower
                                             Formation (Lyapunov-stable)

                    Includes Lecture 4 graph-theoretic checks (connectivity,
                    algebraic connectivity lambda_2, maximum degree d_max, and
                    the theoretical spring stiffness bound k_max < (1-gamma)/(2*d_max))
                    to support Lab 3 performance & sensitivity studies.

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

# ANSI green styling for clear student-facing saved-file notices
_ANSI_GREEN_BOLD = "\033[1;32m"
_ANSI_GREEN      = "\033[0;32m"
_ANSI_AMBER_BOLD = "\033[1;33m"
_ANSI_RESET      = "\033[0m"


def _color(text: str, code: str) -> str:
    if "NO_COLOR" in os.environ:
        return text
    return f"{code}{text}{_ANSI_RESET}"


def _default_workspace_root() -> Path:
    """Resolve `<swarm_ws>/` whether run from `swarm_ws/` or another directory."""
    here = Path(__file__).resolve().parent
    # Expected layout: <swarm_ws>/src/swarm_ros_bridge/sim_lab3_init.py
    if here.parent.name == "src":
        return here.parent.parent
    return Path.cwd().resolve()


def analyze_graph_properties(
    adj: np.ndarray,
    leader_ids: List[int],
    gamma_ref: float = 0.16,
) -> Dict[str, Any]:
    """
    Compute undirected graph properties relevant to Lecture 4 formation control:
      - edge count, min/mean/max degree (d_max)
      - number of connected components & whether the graph is connected
      - whether every connected component has at least one leader (if leaders exist)
      - algebraic connectivity lambda_2 (second-smallest Laplacian eigenvalue)
      - theoretical spring stiffness bound: k_max < (1 - gamma_ref) / (2 * d_max)
    """
    n = int(adj.shape[0])
    A = (np.asarray(adj, dtype=int) > 0).astype(int)
    np.fill_diagonal(A, 0)
    A = np.maximum(A, A.T)

    degrees = np.sum(A, axis=1)
    d_min = int(np.min(degrees)) if n > 0 else 0
    d_max = int(np.max(degrees)) if n > 0 else 0
    d_avg = float(np.mean(degrees)) if n > 0 else 0.0
    num_edges = int(np.sum(A) // 2)

    # Connected components via BFS
    visited = [False] * n
    components: List[List[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        comp: List[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            u = queue.pop(0)
            comp.append(u)
            for v in np.where(A[u] > 0)[0].tolist():
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)
        components.append(comp)

    num_components = len(components)
    is_connected = (num_components == 1)

    leader_set = set(leader_ids)
    all_components_have_leader = (
        all(any(node in leader_set for node in comp) for comp in components)
        if leader_set
        else True
    )

    # Graph Laplacian eigenvalues (sorted ascending)
    L = np.diag(degrees.astype(float)) - A.astype(float)
    eigvals = np.linalg.eigvalsh(L) if n > 0 else np.array([0.0])
    fiedler_lambda2 = float(max(0.0, eigvals[1])) if n >= 2 else 0.0

    # Lecture 4 stability cap: k_max < (1 - gamma_max) / (2 * d_max)
    k_max_bound = (
        round(float((1.0 - gamma_ref) / (2.0 * d_max)), 4)
        if d_max > 0 and gamma_ref < 1.0
        else None
    )

    return {
        "num_nodes":                  n,
        "num_edges":                  num_edges,
        "d_min":                      d_min,
        "d_avg":                      round(d_avg, 2),
        "d_max":                      d_max,
        "num_components":             num_components,
        "is_connected":               bool(is_connected),
        "all_components_have_leader": bool(all_components_have_leader),
        "fiedler_lambda2":            round(fiedler_lambda2, 4),
        "gamma_ref":                  round(float(gamma_ref), 3),
        "k_max_bound_ref":            k_max_bound,
    }


def preview_formation_environment(
    env_size: float,
    initial_positions: np.ndarray,
    initial_headings: np.ndarray,
    target_positions: Optional[np.ndarray],
    leader_ids: List[int],
    scenario: str,
    target_angle_deg: float,
    adj_prox: np.ndarray,
    prox_metrics: Dict[str, Any],
    save_path: Path,
    show: bool = False,
) -> Path:
    """
    Save a high-DPI light-mode preview of the initial agent poses, target
    formation slots (for leader-follower), and proximity communication graph.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, env_size)
    ax.set_ylim(0.0, env_size)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", color="#94A3B8", alpha=0.55)

    # 1. Draw proximity-conditioned communication links
    n_agents = len(initial_positions)
    ref_pts = target_positions if (scenario == "leader_follower" and target_positions is not None) else initial_positions
    edge_plotted = False
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            if adj_prox[i, j] > 0:
                ax.plot(
                    [ref_pts[i, 0], ref_pts[j, 0]],
                    [ref_pts[i, 1], ref_pts[j, 1]],
                    color="#0F766E" if scenario == "leader_follower" else "#64748B",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.45,
                    label="Proximity Graph Links ($A_{\\mathrm{prox}}$)" if not edge_plotted else "",
                    zorder=1,
                )
                edge_plotted = True

    # 2. Draw initial agent poses (3-DoF unicycle: x_dot = v*sin(theta), y_dot = v*cos(theta))
    u = np.sin(initial_headings)
    v = np.cos(initial_headings)
    leader_set = set(leader_ids)
    follower_ids = [i for i in range(n_agents) if i not in leader_set]

    if follower_ids:
        ax.quiver(
            initial_positions[follower_ids, 0],
            initial_positions[follower_ids, 1],
            u[follower_ids],
            v[follower_ids],
            color="#6D28D9",
            alpha=0.82,
            scale=22,
            width=0.0055,
            headwidth=4.2,
            label="Initial Follower / Swarm Poses",
            zorder=4,
        )
    if leader_ids:
        ax.quiver(
            initial_positions[leader_ids, 0],
            initial_positions[leader_ids, 1],
            u[leader_ids],
            v[leader_ids],
            color="#B45309",
            alpha=0.95,
            scale=20,
            width=0.0070,
            headwidth=4.5,
            label="Initial Leader Poses",
            zorder=5,
        )

    # Label agent IDs lightly next to initial poses
    for i in range(n_agents):
        ax.text(
            initial_positions[i, 0] + 0.22,
            initial_positions[i, 1] + 0.22,
            f"A{i}",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            zorder=6,
        )

    # 3. Draw target geometric formation slots for leader-follower scenario
    if scenario == "leader_follower" and target_positions is not None:
        rotated_triangle = (3, 0, 90 - target_angle_deg)
        for i, pos in enumerate(target_positions):
            if i in leader_set:
                ax.scatter(
                    pos[0], pos[1],
                    c="#15803D", edgecolors="#052E16", linewidths=1.0,
                    marker=rotated_triangle, s=155,
                    label="Target Slot (Leader)" if i == leader_ids[0] else "",
                    zorder=3,
                )
            else:
                ax.scatter(
                    pos[0], pos[1],
                    c="#2563EB", edgecolors="#1E3A8A", linewidths=0.8,
                    marker=rotated_triangle, s=105,
                    label="Target Slot (Follower)" if i == follower_ids[0] else "",
                    zorder=2,
                )

    conn_tag = "CONNECTED" if prox_metrics["is_connected"] else f"DISCONNECTED ({prox_metrics['num_components']} comps)"
    title_str = (
        f"Lab 3 Environment Preview: {scenario.replace('_', ' ').title()} "
        f"(N={n_agents}, Leaders={len(leader_ids)})\n"
        f"Proximity Graph: {conn_tag} | Edges={prox_metrics['num_edges']} | "
        f"d_max={prox_metrics['d_max']} | lambda_2={prox_metrics['fiedler_lambda2']:.3f}"
    )
    ax.set_title(title_str, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlabel("x (m)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("y (m)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, facecolor="#FFFFFF", bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return save_path


def generate_lab3_params(
    scenario: str = "flocking",
    num_agents: int = 15,
    num_leaders: int = 1,
    target_angle_deg: float = 30.0,
    neighbor_radius: float = 6.0,
    max_neighbors: int = 3,
    seed: int = 42,
    output_yaml: Optional[str] = None,
    preview_out: Optional[str] = None,
    show_preview: bool = False,
) -> Tuple[Path, Path]:
    """
    Validate parameters, generate initial 3-DoF states and both communication
    graphs (`adjacency_matrix_full` and `adjacency_matrix_prox`), write
    `sim_lab3_params.yml`, and save the preview PNG figure.
    """
    rng = np.random.default_rng(int(seed))

    env_size = 20.0
    center = env_size / 2.0
    scatter_radius = env_size * 0.40
    safe_dist = 2.0

    # =========================================================
    # VALIDATION: Check agent bounds and scenario rules
    # =========================================================
    if scenario == "flocking":
        if not (10 <= num_agents <= 30):
            print(f"\n[ERROR] Flocking requires 10 to 30 agents. You requested {num_agents}.")
            sys.exit(1)
        num_leaders = 0
        leader_ids: List[int] = []
        target_positions: Optional[np.ndarray] = None

    elif scenario == "leader_follower":
        num_followers = num_agents - num_leaders
        if not (1 <= num_leaders <= 3):
            print(f"\n[ERROR] Leader-Follower requires 1 to 3 leaders. You requested {num_leaders}.")
            sys.exit(1)
        if not (5 * num_leaders <= num_followers <= 10 * num_leaders):
            print(
                f"\n[ERROR] Requires 5 to 10 followers per leader. "
                f"You have {num_leaders} leader(s) and {num_followers} follower(s)."
            )
            sys.exit(1)

        if not (15.0 <= target_angle_deg <= 60.0):
            print(f"\n[WARNING] Target angle {target_angle_deg} deg is out of bounds (15 to 60). Overriding to 30.0 deg.")
            target_angle_deg = 30.0

        leader_ids = list(range(num_leaders))

        # Construct centered geometric grid rotated by target_angle_deg
        grid_dim = math.ceil(math.sqrt(num_agents))
        local_pts = np.array(
            [[(i % grid_dim) * safe_dist, (i // grid_dim) * safe_dist] for i in range(num_agents)],
            dtype=float,
        )
        local_pts -= np.mean(local_pts, axis=0)

        angle_rad = math.radians(target_angle_deg)
        rot_matrix = np.array([
            [math.cos(angle_rad), -math.sin(angle_rad)],
            [math.sin(angle_rad),  math.cos(angle_rad)],
        ], dtype=float)
        rotated_pts = local_pts @ rot_matrix.T

        # Place formation center safely inside the 20m x 20m arena
        max_extent = float(np.max(np.abs(rotated_pts))) + 1.2
        lo = min(env_size * 0.45, max(3.0, max_extent))
        hi = max(env_size * 0.55, min(env_size - 3.0, env_size - max_extent))
        target_center = rng.uniform(lo, hi, size=2)
        target_positions = target_center + rotated_pts
    else:
        print(f"\n[ERROR] Unknown scenario '{scenario}'. Use 'flocking' or 'leader_follower'.")
        sys.exit(1)

    if not (2 <= max_neighbors <= num_agents - 1):
        print(f"\n[WARNING] max_neighbors={max_neighbors} adjusted to valid range [2, {num_agents - 1}].")
        max_neighbors = max(2, min(int(max_neighbors), num_agents - 1))

    # =========================================================
    # GENERATE INITIAL 3-DoF STATES [x, y, theta]
    # =========================================================
    initial_positions_list: List[List[float]] = []
    initial_headings_list: List[float] = []

    if scenario == "leader_follower" and target_positions is not None:
        global_shift = rng.uniform(-3.5, 3.5, size=2)
        for i in range(num_agents):
            local_noise = rng.uniform(-1.5, 1.5, size=2)
            pos = target_positions[i] + global_shift + local_noise
            px = float(np.clip(pos[0], 0.8, env_size - 0.8))
            py = float(np.clip(pos[1], 0.8, env_size - 0.8))
            heading = float(rng.uniform(0.0, 1.5 * math.pi))
            initial_positions_list.append([round(px, 4), round(py, 4)])
            initial_headings_list.append(round(heading, 4))
    else:
        for _ in range(num_agents):
            r = float(rng.uniform(0.0, scatter_radius))
            theta = float(rng.uniform(0.0, 2.0 * math.pi))
            px = float(np.clip(center + r * math.cos(theta), 0.8, env_size - 0.8))
            py = float(np.clip(center + r * math.sin(theta), 0.8, env_size - 0.8))
            heading = float(rng.uniform(0.0, 1.5 * math.pi))
            initial_positions_list.append([round(px, 4), round(py, 4)])
            initial_headings_list.append(round(heading, 4))

    initial_positions = np.array(initial_positions_list, dtype=float)
    initial_headings = np.array(initial_headings_list, dtype=float)
    initial_states = np.column_stack((initial_positions, initial_headings))

    # =========================================================
    # GENERATE STATIC NETWORK GRAPHS (Undirected for Lyapunov Stability)
    # =========================================================
    # 1. Fully Connected Graph
    A_full = np.ones((num_agents, num_agents), dtype=int)
    np.fill_diagonal(A_full, 0)

    # 2. Proximity-Conditioned Graph (uses target shape for Formation, initial shape for Flocking)
    A_prox = np.zeros((num_agents, num_agents), dtype=int)
    reference_positions = target_positions if target_positions is not None else initial_positions

    for i in range(num_agents):
        distances = []
        for j in range(num_agents):
            if i != j:
                dist = float(np.linalg.norm(reference_positions[i] - reference_positions[j]))
                distances.append((dist, j))
        valid_neighbors = [j for dist, j in sorted(distances) if dist <= neighbor_radius]
        for j in valid_neighbors[:max_neighbors]:
            A_prox[i, j] = 1

    # Enforce symmetry (undirected graph) to satisfy Lyapunov stability assumptions
    A_prox = np.maximum(A_prox, A_prox.T)

    # Compute Lecture 4 graph diagnostics & theoretical stiffness bounds
    full_metrics = analyze_graph_properties(A_full, leader_ids, gamma_ref=0.16)
    prox_metrics = analyze_graph_properties(A_prox, leader_ids, gamma_ref=0.16)

    # =========================================================
    # WRITE YAML CONFIGURATION (100% compatible with coursework schema)
    # =========================================================
    ws_root = _default_workspace_root()
    yaml_path = Path(output_yaml).resolve() if output_yaml else (ws_root / "sim_lab3_params.yml")
    if preview_out:
        preview_path = Path(preview_out).resolve()
    else:
        preview_path = ws_root / "results" / f"lab3_env_preview_{scenario}.png"

    params: Dict[str, Any] = {
        "scenario_type": scenario,
        "arena_params": {
            "num_agents": int(num_agents),
            "env_size_x": float(env_size),
            "env_size_y": float(env_size),
        },
        "agents": {
            "leader_ids": leader_ids,
        },
        "initial_conditions": {
            "states_3dof":           initial_states.tolist(),
            "target_positions":      np.round(target_positions, 4).tolist() if target_positions is not None else [],
            "adjacency_matrix_full": A_full.tolist(),
            "adjacency_matrix_prox": A_prox.tolist(),
        },
        "lab3_metadata": {
            "seed":             int(seed),
            "safe_dist":        float(safe_dist),
            "target_angle_deg": float(target_angle_deg) if scenario == "leader_follower" else None,
            "neighbor_radius":  float(neighbor_radius),
            "max_neighbors":    int(max_neighbors),
            "graph_metrics": {
                "fully_connected":       full_metrics,
                "proximity_conditioned": prox_metrics,
            },
        },
    }

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(params, f, default_flow_style=False, sort_keys=False)

    # Save (and optionally show) high-resolution preview PNG
    saved_preview = preview_formation_environment(
        env_size=env_size,
        initial_positions=initial_positions,
        initial_headings=initial_headings,
        target_positions=target_positions,
        leader_ids=leader_ids,
        scenario=scenario,
        target_angle_deg=target_angle_deg,
        adj_prox=A_prox,
        prox_metrics=prox_metrics,
        save_path=preview_path,
        show=show_preview,
    )

    # =========================================================
    # CONSOLE SUMMARY & LECTURE 4 STABILITY CHECKS
    # =========================================================
    print("\n" + "=" * 72)
    print("  LAB 3: FORMATION & FLOCKING INITIALISATION SUMMARY")
    print("=" * 72)
    print(f"  Scenario       : {scenario.replace('_', ' ').title()}")
    print(f"  Total Agents   : {num_agents}  (Leaders: {num_leaders} -> {leader_ids})")
    print(f"  Random Seed    : {seed}  (use the same seed for fair sensitivity sweeps)")
    if scenario == "leader_follower":
        print(f"  Target Angle   : {target_angle_deg:.1f} deg  (safe spacing = {safe_dist:.1f} m)")
    print(f"  Proximity Rules: neighbor_radius = {neighbor_radius:.1f} m | max_neighbors = {max_neighbors}")
    print("-" * 72)
    print("  Graph-Theoretic Diagnostics (Lecture 4 Stability Rules):")
    print(
        f"    [1] Fully Connected       : edges={full_metrics['num_edges']:3d} | "
        f"d_max={full_metrics['d_max']:2d} | connected={full_metrics['is_connected']} | "
        f"lambda_2={full_metrics['fiedler_lambda2']:6.3f} | "
        f"k_max_ref={full_metrics['k_max_bound_ref']}"
    )
    print(
        f"    [2] Proximity Conditioned : edges={prox_metrics['num_edges']:3d} | "
        f"d_max={prox_metrics['d_max']:2d} | connected={prox_metrics['is_connected']} | "
        f"lambda_2={prox_metrics['fiedler_lambda2']:6.3f} | "
        f"k_max_ref={prox_metrics['k_max_bound_ref']}"
    )
    if not prox_metrics["is_connected"]:
        print(_color(
            f"  [WARNING] Proximity graph is DISCONNECTED ({prox_metrics['num_components']} components)! "
            "Increase neighbor_radius or max_neighbors for connected consensus/formation.",
            _ANSI_AMBER_BOLD,
        ))
    if scenario == "leader_follower" and not prox_metrics["all_components_have_leader"]:
        print(_color(
            "  [WARNING] At least one follower component has NO path to any leader! "
            "Those followers cannot converge to the global target.",
            _ANSI_AMBER_BOLD,
        ))
    print("=" * 72)

    # Prominent green saved-file guide for students
    rel_yaml = os.path.relpath(yaml_path, os.getcwd())
    rel_png = os.path.relpath(saved_preview, os.getcwd())
    print("\n" + _color("-" * 72, _ANSI_GREEN_BOLD))
    print(_color("  SAVED LAB 3 INITIALISATION FILES:", _ANSI_GREEN_BOLD))
    print(_color(f"    ✓ Parameter YAML   : {rel_yaml}", _ANSI_GREEN_BOLD))
    print(_color(f"    ✓ Preview Figure   : {rel_png}", _ANSI_GREEN_BOLD))
    print(_color("  Tip: Open the preview PNG from your host swarm_ws/ folder for your report.", _ANSI_GREEN))
    print(_color("       For coursework submission, copy the YAML as <student_ID>_FormConfig_tskX.yml.", _ANSI_GREEN))
    print(_color("-" * 72, _ANSI_GREEN_BOLD) + "\n")

    return yaml_path, saved_preview


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Lab 3 Environment Initialiser (Swarm Flocking & Viscoelastic Formation Control)."
    )
    p.add_argument("--scenario", choices=["flocking", "leader_follower"], default=None,
                   help="Override active_scenario_setting ('flocking' or 'leader_follower').")
    p.add_argument("--num-agents", type=int, default=None, help="Override total number of agents.")
    p.add_argument("--num-leaders", type=int, default=None, help="Override number of leaders (1-3, leader_follower only).")
    p.add_argument("--target-angle", type=float, default=None, help="Override target formation angle in deg (15-60).")
    p.add_argument("--neighbor-radius", type=float, default=None, help="Override proximity graph radius (m).")
    p.add_argument("--max-neighbors", type=int, default=None, help="Override max neighbors per agent in A_prox.")
    p.add_argument("--seed", type=int, default=None, help="Override random seed for reproducible sensitivity studies.")
    p.add_argument("--out-yaml", default=None, help="Custom output YAML path (default: <swarm_ws>/sim_lab3_params.yml).")
    p.add_argument("--preview-out", default=None, help="Custom preview PNG path.")
    p.add_argument("--show", action="store_true", help="Optionally open an X11 preview window in addition to saving PNG.")
    return p


if __name__ == "__main__":
    # =========================================================================
    # STUDENT TASK: Environment Configuration (Lab 3 & Formation Coursework)
    #   Step 1: Choose your scenario by uncommenting ONE line below.
    #   Step 2: Adjust the parameters inside the matching block (or pass CLI
    #           flags such as `--scenario leader_follower --neighbor-radius 6.0`
    #           during sensitivity studies).
    #   Step 3: Run from `/workspace/swarm_ws`:
    #             python3 src/swarm_ros_bridge/sim_lab3_init.py
    # =========================================================================
    active_scenario_setting = "flocking"
    # active_scenario_setting = "leader_follower"

    seed_setting = 42  # Keep constant when comparing topologies or control gains!

    # Scenario defaults
    flocking_defaults = {
        "num_agents":      15,    # Valid range: 10 to 30
        "neighbor_radius": 6.0,   # Proximity sensing radius (m)
        "max_neighbors":   3,     # Valid coursework range: 2 to 4
    }
    leader_follower_defaults = {
        "num_agents":       14,   # Ensure 5 to 10 followers per leader
        "num_leaders":      2,    # Valid range: 1 to 3
        "target_angle_deg": 30.0, # Valid range: 15.0 to 60.0 deg
        "neighbor_radius":  8.0,  # Proximity sensing radius (m)
        "max_neighbors":    4,    # Valid coursework range: 2 to 4
    }

    args = _build_arg_parser().parse_args()
    scenario = args.scenario if args.scenario is not None else active_scenario_setting
    seed = args.seed if args.seed is not None else seed_setting

    if scenario == "flocking":
        generate_lab3_params(
            scenario="flocking",
            num_agents=args.num_agents if args.num_agents is not None else flocking_defaults["num_agents"],
            neighbor_radius=args.neighbor_radius if args.neighbor_radius is not None else flocking_defaults["neighbor_radius"],
            max_neighbors=args.max_neighbors if args.max_neighbors is not None else flocking_defaults["max_neighbors"],
            seed=seed,
            output_yaml=args.out_yaml,
            preview_out=args.preview_out,
            show_preview=args.show,
        )
    else:
        generate_lab3_params(
            scenario="leader_follower",
            num_agents=args.num_agents if args.num_agents is not None else leader_follower_defaults["num_agents"],
            num_leaders=args.num_leaders if args.num_leaders is not None else leader_follower_defaults["num_leaders"],
            target_angle_deg=args.target_angle if args.target_angle is not None else leader_follower_defaults["target_angle_deg"],
            neighbor_radius=args.neighbor_radius if args.neighbor_radius is not None else leader_follower_defaults["neighbor_radius"],
            max_neighbors=args.max_neighbors if args.max_neighbors is not None else leader_follower_defaults["max_neighbors"],
            seed=seed,
            output_yaml=args.out_yaml,
            preview_out=args.preview_out,
            show_preview=args.show,
        )
