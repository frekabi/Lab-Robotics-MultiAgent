#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab2_init.py
Description:        Initialization and spectral analysis script for Lab 2
                    (Discrete-Time Consensus Algorithms: Leaderless Average
                    Consensus and Leader-Follower Consensus).
                    Generates sim_lab2_params.yml with initial agent positions,
                    four communication graph topologies (path, ring, star,
                    complete), Laplacian spectral bounds, and a visual preview.

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       December 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import os
import sys
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch


# ==============================================================================
# High-Contrast Dark Palette (Consistent with Lecture 3 & Lab 2 Visuals)
# ==============================================================================
BLACK       = '#000000'
DARK_NAVY   = '#0B1F3A'
DARK_SLATE  = '#1E293B'
DARK_GRAY   = '#334155'
DARK_BLUE   = '#0C4A6E'
DARK_GREEN  = '#064E3B'
DARK_BROWN  = '#78350F'
DARK_RED    = '#7F1D1D'
DARK_PURPLE = '#3B0764'


def has_directed_spanning_tree(adj, root=0):
    """
    Check if the directed graph represented by adjacency matrix `adj`
    (where adj[i, j] > 0 means agent i listens to agent j, i.e., directed
    edge j -> i) contains a directed spanning tree rooted at `root`.
    """
    n = adj.shape[0]
    visited = {root}
    queue = [root]
    while queue:
        src = queue.pop(0)
        for dst in range(n):
            if dst not in visited and adj[dst, src] > 0:
                visited.add(dst)
                queue.append(dst)
    return len(visited) == n


def build_adjacency_matrices(num_agents, initial_positions, env_size, scenario='leaderless'):
    """
    Build four classic communication graph topologies for N agents:
      - 'path'     : Spatial open chain starting at Agent 0 (lowest connectivity)
      - 'ring'     : Spatial cycle sorted around arena center
      - 'star'     : Hub-and-spoke centered on Agent 0
      - 'complete' : All-to-all fully connected graph

    Convention (matching Lecture 3):
      p_i[k+1] = p_i[k] + epsilon * sum_j a_ij * (p_j[k] - p_i[k])
      -> a_ij = 1 means agent i receives information from agent j (edge j -> i).

    In 'leader_follower', Agent 0 is the anchored leader (refuses to compromise,
    d_0^in = 0 => row 0 of A is all zeros), while outgoing links 0 -> j remain.
    """
    n = num_agents
    center = np.array([env_size / 2.0, env_size / 2.0])
    angles = np.arctan2(initial_positions[:, 1] - center[1],
                        initial_positions[:, 0] - center[0])
    spatial_order = np.argsort(angles)
    # Rotate spatial order so Agent 0 is the start of the open chain
    idx0 = int(np.where(spatial_order == 0)[0][0])
    chain_order = np.roll(spatial_order, -idx0)

    # 1. Path (Open Chain) graph starting from Agent 0 (uncrossed visually)
    a_path = np.zeros((n, n), dtype=int)
    for k in range(n - 1):
        u, v = int(chain_order[k]), int(chain_order[k + 1])
        a_path[u, v] = 1
        a_path[v, u] = 1

    # 2. Ring (Cycle) graph: close the spatial chain
    a_ring = a_path.copy()
    u_last, u_first = int(chain_order[-1]), int(chain_order[0])
    a_ring[u_last, u_first] = 1
    a_ring[u_first, u_last] = 1

    # 3. Star graph: Agent 0 is the central hub
    a_star = np.zeros((n, n), dtype=int)
    for i in range(1, n):
        a_star[0, i] = 1
        a_star[i, 0] = 1

    # 4. Complete (Fully Connected) graph
    a_complete = np.ones((n, n), dtype=int)
    np.fill_diagonal(a_complete, 0)

    graphs = {
        'path': a_path,
        'ring': a_ring,
        'star': a_star,
        'complete': a_complete,
    }

    if scenario == 'leader_follower':
        # Ground Agent 0 as the immovable leader: row 0 = 0 (d_0^in = 0)
        for name in graphs:
            mat = graphs[name].copy()
            mat[0, :] = 0
            graphs[name] = mat

    return graphs


def analyze_graph_spectrum(adj, scenario='leaderless'):
    """
    Compute Laplacian L = D - A and theoretical convergence/stability bounds
    directly matching Lecture 3 (Slides 9-17).
    """
    a = np.asarray(adj, dtype=float)
    in_deg = np.sum(a, axis=1)
    lap = np.diag(in_deg) - a
    d_max_in = float(np.max(in_deg)) if len(in_deg) > 0 else 0.0

    if scenario == 'leaderless':
        # Symmetric undirected Laplacian: 0 = lam_1 <= lam_2 <= ... <= lam_N
        eigs = np.sort(np.linalg.eigvalsh(lap))
        lam_2 = float(eigs[1]) if len(eigs) > 1 else 0.0
        lam_n = float(eigs[-1]) if len(eigs) > 0 else 0.0
        connected = bool(lam_2 > 1e-8)
        eps_max = float(2.0 / lam_n) if lam_n > 1e-9 else 0.0
        eps_safe = float(1.0 / d_max_in) if d_max_in > 1e-9 else 0.0
        eps_opt = float(2.0 / (lam_2 + lam_n)) if (lam_2 + lam_n) > 1e-9 else 0.0
        return {
            'connected': connected,
            'd_max_in': d_max_in,
            'lambda_2': round(lam_2, 4),
            'lambda_max': round(lam_n, 4),
            'epsilon_max_theory': round(eps_max, 4),
            'epsilon_safe_bound': round(eps_safe, 4),
            'epsilon_optimal': round(eps_opt, 4),
            'num_edges': int(np.sum(a) // 2),
        }
    else:
        # Directed Laplacian partitioned around leader (agent 0): L_FF = L[1:, 1:]
        spanning_tree = has_directed_spanning_tree(a, root=0)
        l_ff = lap[1:, 1:]
        eigs_ff = np.sort(np.real(np.linalg.eigvals(l_ff)))
        lam_min_ff = float(eigs_ff[0]) if len(eigs_ff) > 0 else 0.0
        lam_max_ff = float(eigs_ff[-1]) if len(eigs_ff) > 0 else 0.0
        eps_max = float(2.0 / lam_max_ff) if lam_max_ff > 1e-9 else 0.0
        eps_safe = float(1.0 / d_max_in) if d_max_in > 1e-9 else 0.0
        return {
            'spanning_tree': spanning_tree,
            'd_max_in': d_max_in,
            'lambda_min_ff': round(lam_min_ff, 4),
            'lambda_max_ff': round(lam_max_ff, 4),
            'epsilon_max_theory': round(eps_max, 4),
            'epsilon_safe_bound': round(eps_safe, 4),
            'num_directed_links': int(np.sum(a)),
        }


def generate_initial_positions(num_agents, env_size, scenario='leaderless',
                               leader_target=(8.0, 8.0), min_sep=2.2, seed=13):
    """
    Generate well-separated initial positions across [1, env_size - 1]^2.
    For 'leader_follower', Agent 0 is placed directly at `leader_target`.
    """
    rng = np.random.default_rng(seed)
    positions = []

    if scenario == 'leader_follower':
        positions.append(np.array([float(leader_target[0]), float(leader_target[1])]))

    sep = float(min_sep)
    attempts = 0
    while len(positions) < num_agents:
        attempts += 1
        if attempts % 2000 == 0 and sep > 1.0:
            sep *= 0.85
        cand = np.array([
            rng.uniform(1.0, env_size - 1.0),
            rng.uniform(1.0, env_size - 1.0),
        ])
        if all(np.linalg.norm(cand - p) >= sep for p in positions):
            positions.append(cand)

    return np.array(positions, dtype=float)


def preview_topologies(env_size, initial_positions, graphs, metrics,
                       expected_eq, scenario, epsilon_default,
                       save_path='lab2_init_preview.png', show_plot=True):
    """
    Render and save a clean 2x2 figure showing all four communication graphs
    on the exact same initial agent positions with theoretical stability bounds.

    Note: The interactive figure uses dpi=100 and a laptop-friendly 11.2 x 8.0 in
    window (1120 x 800 px) so X11/Docker window managers do not compress it,
    while the saved PNG is exported at 250 DPI for crisp report quality.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), dpi=100)
    fig.patch.set_facecolor('white')

    scen_title = (
        'Lab 2 Initialization: Leaderless Average Consensus'
        if scenario == 'leaderless'
        else 'Lab 2 Initialization: Leader-Follower Consensus (Leader = L0)'
    )
    fig.suptitle(scen_title, fontsize=14.5, fontweight='bold', color=BLACK, y=0.975)
    fig.text(
        0.50, 0.930,
        f"N = {len(initial_positions)} agents  |  Arena: {env_size:.0f} × {env_size:.0f} m  |  "
        rf"Default $\epsilon$ = {epsilon_default:.2f}  |  Expected equilibrium: ({expected_eq[0]:.2f}, {expected_eq[1]:.2f}) m",
        ha='center', va='center', fontsize=10.8, fontweight='bold', color=DARK_SLATE,
    )

    graph_order = [
        ('path',     '(a) Path (Chain) Graph',      DARK_BROWN),
        ('ring',     '(b) Ring (Cycle) Graph',      DARK_BLUE),
        ('star',     '(c) Star Graph (Hub = L0)' if scenario == 'leader_follower' else '(c) Star Graph (Hub = A0)', DARK_PURPLE),
        ('complete', '(d) Complete (All-to-All)',   DARK_GREEN),
    ]

    for ax, (gname, gtitle, accent) in zip(axes.flat, graph_order):
        adj = graphs[gname]
        info = metrics[gname]
        ax.set_facecolor('white')
        ax.set_xlim(0.0, env_size)
        ax.set_ylim(0.0, env_size)
        ax.set_aspect('equal')
        ax.set_xticks(np.arange(0, env_size + 0.1, 2.0))
        ax.set_yticks(np.arange(0, env_size + 0.1, 2.0))
        ax.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.8, zorder=0)

        n = len(initial_positions)
        if scenario == 'leaderless':
            for i in range(n):
                for j in range(i + 1, n):
                    if adj[i, j] > 0:
                        ax.plot(
                            [initial_positions[i, 0], initial_positions[j, 0]],
                            [initial_positions[i, 1], initial_positions[j, 1]],
                            color=accent, linestyle='--', linewidth=1.7, alpha=0.80, zorder=2,
                        )
        else:
            for i in range(n):
                for j in range(n):
                    if adj[i, j] > 0:
                        if j == 0:
                            # Directed outgoing link L0 -> follower i
                            p0, pi = initial_positions[0], initial_positions[i]
                            vec = pi - p0
                            d_ij = float(np.linalg.norm(vec))
                            if d_ij > 0.8:
                                u = vec / d_ij
                                ax.add_patch(FancyArrowPatch(
                                    p0 + 0.62 * u, pi - 0.58 * u,
                                    arrowstyle='-|>', mutation_scale=13,
                                    color=DARK_RED, linewidth=2.0, zorder=3,
                                ))
                        elif i < j and adj[j, i] > 0:
                            ax.plot(
                                [initial_positions[i, 0], initial_positions[j, 0]],
                                [initial_positions[i, 1], initial_positions[j, 1]],
                                color=accent, linestyle='--', linewidth=1.5, alpha=0.75, zorder=2,
                            )

        if scenario == 'leaderless':
            ax.scatter(
                [expected_eq[0]], [expected_eq[1]],
                marker='*', s=240, facecolor=DARK_GREEN, edgecolor=BLACK,
                linewidths=1.3, zorder=6,
            )
            ax.text(
                expected_eq[0] + 0.38, expected_eq[1] - 0.68,
                r'$\bar{\mathbf{p}}[0]$', fontsize=10.5, fontweight='bold',
                color=DARK_GREEN, zorder=9,
                bbox=dict(boxstyle='round,pad=0.14', facecolor='white', edgecolor=DARK_GREEN, lw=1.0, alpha=0.94),
            )

        for idx, (px, py) in enumerate(initial_positions):
            is_leader = (scenario == 'leader_follower' and idx == 0)
            fc = DARK_RED if is_leader else DARK_NAVY
            rad = 0.56 if is_leader else 0.50
            ax.add_patch(Circle((px, py), rad, facecolor=fc, edgecolor=BLACK,
                                linewidth=1.5, zorder=7))
            lbl = 'L0' if is_leader else f'A{idx}'
            ax.text(px, py, lbl, ha='center', va='center',
                    fontsize=9.2, fontweight='bold', color='white', zorder=8)

        if scenario == 'leaderless':
            sub = (
                rf"$\lambda_2={info['lambda_2']:.2f},\;\lambda_N={info['lambda_max']:.2f}$  |  "
                rf"$\epsilon_{{\max}}={info['epsilon_max_theory']:.2f},\;1/d_{{\max}}={info['epsilon_safe_bound']:.2f}$"
            )
        else:
            st_txt = 'Tree: YES' if info['spanning_tree'] else 'Tree: NO'
            sub = (
                f"{st_txt}  |  "
                rf"$\lambda_{{\min}}(L_{{FF}})={info['lambda_min_ff']:.2f}$  |  "
                rf"$1/d_{{\max}}^{{\mathrm{{in}}}}={info['epsilon_safe_bound']:.2f}$"
            )

        ax.set_title(f"{gtitle}\n{sub}", fontsize=10.2, fontweight='bold', color=accent, pad=6)
        ax.set_xlabel('x (m)', fontsize=10.5, fontweight='bold', color=BLACK, labelpad=3)
        ax.set_ylabel('y (m)', fontsize=10.5, fontweight='bold', color=BLACK, labelpad=3)
        ax.tick_params(labelsize=9.8, colors=BLACK)
        for tlbl in ax.get_xticklabels() + ax.get_yticklabels():
            tlbl.set_fontweight('bold')
        for sp in ax.spines.values():
            sp.set_edgecolor(BLACK)
            sp.set_linewidth(1.5)

    plt.subplots_adjust(left=0.075, right=0.965, bottom=0.070, top=0.845, wspace=0.22, hspace=0.42)
    fig.savefig(save_path, dpi=250, facecolor='white')
    print(f"Saved topology preview figure to: {save_path}")

    if show_plot and (os.environ.get('DISPLAY') or sys.platform in ('darwin', 'win32')):
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)


def generate_sim_lab2_params(
    scenario='leaderless',
    num_agents=6,
    env_size=10.0,
    epsilon_default=0.15,
    dt_step=0.20,
    max_steps=80,
    leader_target=(8.0, 8.0),
    random_seed=13,
    output_yaml='sim_lab2_params.yml',
    preview_png='lab2_init_preview.png',
    show_plot=True,
):
    """
    Generate the Lab 2 YAML parameter file (`sim_lab2_params.yml`) and print
    Laplacian spectral properties for all four graph topologies.
    """
    if scenario not in ('leaderless', 'leader_follower'):
        raise ValueError("scenario must be 'leaderless' or 'leader_follower'")
    if not (4 <= num_agents <= 12):
        raise ValueError("num_agents must be between 4 and 8 for Lab 2.")
    if epsilon_default <= 0.0:
        raise ValueError("epsilon_default must be strictly positive.")

    initial_positions = generate_initial_positions(
        num_agents=num_agents,
        env_size=env_size,
        scenario=scenario,
        leader_target=leader_target,
        min_sep=2.2,
        seed=random_seed,
    )

    graphs = build_adjacency_matrices(
        num_agents=num_agents,
        initial_positions=initial_positions,
        env_size=env_size,
        scenario=scenario,
    )

    spectral_info = {
        gname: analyze_graph_spectrum(adj, scenario=scenario)
        for gname, adj in graphs.items()
    }

    if scenario == 'leaderless':
        leader_ids = []
        follower_ids = list(range(num_agents))
        expected_eq = np.mean(initial_positions, axis=0)
    else:
        leader_ids = [0]
        follower_ids = list(range(1, num_agents))
        expected_eq = np.array([float(leader_target[0]), float(leader_target[1])])

    initial_disagreement = float(
        np.linalg.norm(initial_positions - expected_eq[None, :], ord='fro')
    )
    initial_max_spread = float(
        np.max(np.linalg.norm(initial_positions - expected_eq[None, :], axis=1))
    )

    params = {
        'lab2_meta': {
            'scenario': scenario,
            'random_seed': int(random_seed),
            'default_graph_type': 'ring',
            'available_graphs': ['path', 'ring', 'star', 'complete'],
        },
        'arena_params': {
            'num_agents': int(num_agents),
            'env_size_x': float(env_size),
            'env_size_y': float(env_size),
            'agent_radius': 0.30,
        },
        'consensus_params': {
            'epsilon_default': float(epsilon_default),
            'dt_step': float(dt_step),
            'max_steps': int(max_steps),
            'convergence_tol': 0.05,
        },
        'agents': {
            'leader_ids': leader_ids,
            'follower_ids': follower_ids,
            'expected_equilibrium': [round(float(expected_eq[0]), 4),
                                     round(float(expected_eq[1]), 4)],
            'initial_disagreement_norm': round(initial_disagreement, 4),
            'initial_max_spread': round(initial_max_spread, 4),
        },
        'initial_conditions': {
            'positions': [[round(float(p[0]), 4), round(float(p[1]), 4)]
                          for p in initial_positions],
            'adjacency_matrices': {
                gname: adj.tolist() for gname, adj in graphs.items()
            },
        },
        'spectral_summary': spectral_info,
    }

    with open(output_yaml, 'w', encoding='utf-8') as f:
        yaml.dump(params, f, default_flow_style=False, sort_keys=False)

    print("\n======================================================================")
    print(f" LAB 2 PARAMETER FILE GENERATED: {output_yaml}")
    print("======================================================================")
    print(f" Scenario             : {scenario.upper()}")
    print(f" Number of Agents (N) : {num_agents}  |  Arena: {env_size:.1f} x {env_size:.1f} m")
    print(f" Default Step Size ε  : {epsilon_default:.3f}  |  dt = {dt_step:.2f} s  |  max_steps = {max_steps}")
    print(f" Random Seed          : {random_seed}")
    if scenario == 'leaderless':
        print(f" Initial Team Average : p_bar[0] = ({expected_eq[0]:.3f}, {expected_eq[1]:.3f}) m")
    else:
        print(f" Anchored Leader (L0) : p_L      = ({expected_eq[0]:.3f}, {expected_eq[1]:.3f}) m")
    print(f" Initial Spread       : ||delta[0]||_F = {initial_disagreement:.3f} m  (max = {initial_max_spread:.3f} m)")

    print("\n--- Theoretical Graph Spectral Bounds (Lecture 3) ---")
    if scenario == 'leaderless':
        print(f" {'Graph':<10} {'Edges':>5} {'d_max':>6} {'lam_2':>7} {'lam_N':>7} {'2/lam_N':>9} {'1/d_max':>9} {'eps_opt':>9}")
        for gname in ['path', 'ring', 'star', 'complete']:
            s = spectral_info[gname]
            print(
                f" {gname:<10} {s['num_edges']:>5d} {s['d_max_in']:>6.1f} "
                f"{s['lambda_2']:>7.3f} {s['lambda_max']:>7.3f} "
                f"{s['epsilon_max_theory']:>9.3f} {s['epsilon_safe_bound']:>9.3f} {s['epsilon_optimal']:>9.3f}"
            )
    else:
        print(f" {'Graph':<10} {'Links':>5} {'Tree?':>6} {'d_max_in':>8} {'lam_min_FF':>11} {'lam_max_FF':>11} {'1/d_max_in':>11} {'2/lam_max':>10}")
        for gname in ['path', 'ring', 'star', 'complete']:
            s = spectral_info[gname]
            tree_str = 'YES' if s['spanning_tree'] else 'NO'
            print(
                f" {gname:<10} {s['num_directed_links']:>5d} {tree_str:>6} {s['d_max_in']:>8.1f} "
                f"{s['lambda_min_ff']:>11.3f} {s['lambda_max_ff']:>11.3f} "
                f"{s['epsilon_safe_bound']:>11.3f} {s['epsilon_max_theory']:>10.3f}"
            )
    print("======================================================================\n")

    preview_topologies(
        env_size=env_size,
        initial_positions=initial_positions,
        graphs=graphs,
        metrics=spectral_info,
        expected_eq=expected_eq,
        scenario=scenario,
        epsilon_default=epsilon_default,
        save_path=preview_png,
        show_plot=show_plot,
    )


if __name__ == '__main__':
    # ==========================================================================
    # STUDENT CONFIGURATION BLOCK (Lab 2: Consensus Algorithms)
    # --------------------------------------------------------------------------
    # Switch `scenario_setting` between:
    #   - 'leaderless'      : Part A & B (Average Consensus & Step-Size Sensitivity)
    #   - 'leader_follower' : Part C (Anchored Leader L0 at leader_target)
    #
    # Keep `random_seed_setting = 13` fixed so all graph topologies and step
    # sizes are compared from the exact same initial positions.
    # Graph topology ('path', 'ring', 'star', 'complete') and step size
    # (epsilon) can be selected directly via ROS 2 launch arguments.
    # ==========================================================================
    scenario_setting        = 'leaderless'   # 'leaderless' or 'leader_follower'
    num_agents_setting      = 10              # Recommended: 6 (matches sim_lab2.launch.py)
    env_size_setting        = 10.0           # 10 x 10 m arena (matches Lecture 3)
    epsilon_default_setting = 0.15           # Safe baseline step size for all 4 graphs
    dt_step_setting         = 0.20           # 0.20 s per discrete iteration k (5 Hz)
    max_steps_setting       = 80             # 80 steps = 16.0 s per run
    leader_target_setting   = (8.0, 8.0)     # Leader L0 coordinate in leader_follower mode
    random_seed_setting     = 13             # Fixed seed for fair comparisons

    generate_sim_lab2_params(
        scenario=scenario_setting,
        num_agents=num_agents_setting,
        env_size=env_size_setting,
        epsilon_default=epsilon_default_setting,
        dt_step=dt_step_setting,
        max_steps=max_steps_setting,
        leader_target=leader_target_setting,
        random_seed=random_seed_setting,
        output_yaml='sim_lab2_params.yml',
        preview_png='lab2_init_preview.png',
        show_plot=True,
    )
