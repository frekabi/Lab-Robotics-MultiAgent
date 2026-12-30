#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab2_replay.py
Description:        Offline Replay, Performance Evaluation, Sensitivity
                    Analysis, and Animated GIF Generator for Lab 2
                    (Discrete-Time Consensus Algorithms).

                    Loads recorded `.npz` simulation archives saved in
                    `results/` by `sim_node_lab2.py` (no live ROS 2 nodes
                    required) and uses `EnvironmentVisualizer` from
                    `swarm_ros_bridge.visualizer` to produce:
                      1. Quantitative terminal summary table + CSV export
                      2. Multi-run Graph Topology Comparison PNGs
                         (path, ring, star, complete at fixed epsilon)
                      3. Multi-run Step-Size (epsilon) Sensitivity Analysis PNGs
                         with Lecture 3 spectral bounds (1/d_max, 2/lambda_max)
                      4. Leaderless vs. Leader-Follower Comparison PNG
                      5. Offline 2-panel Animated GIFs for selected runs

Usage Examples:
    # Auto-analyse all recorded runs in results/ and generate all plots & GIFs
    python3 src/swarm_ros_bridge/sim_lab2_replay.py

    # Run specific analysis modes via CLI arguments
    python3 src/swarm_ros_bridge/sim_lab2_replay.py --mode topology --scenario leaderless --epsilon 0.15
    python3 src/swarm_ros_bridge/sim_lab2_replay.py --mode sensitivity --scenario leaderless --graph star
    python3 src/swarm_ros_bridge/sim_lab2_replay.py --mode compare_modes --graph ring --epsilon 0.15
    python3 src/swarm_ros_bridge/sim_lab2_replay.py --mode gif --scenario leader_follower --graph ring --epsilon 0.15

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
import glob
import os
import sys
import numpy as np

import matplotlib
_HAS_DISPLAY = bool(os.environ.get('DISPLAY') or sys.platform in ('darwin', 'win32'))
if not _HAS_DISPLAY:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Support running both inside an installed ROS 2 workspace and standalone from source
try:
    from swarm_ros_bridge.visualizer import (
        EnvironmentVisualizer,
        DARK_BLACK,
        DARK_NAVY,
        DARK_GRAY,
        DARK_BLUE,
        DARK_GREEN,
        DARK_BROWN,
        DARK_RED,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from visualizer import (
        EnvironmentVisualizer,
        DARK_BLACK,
        DARK_NAVY,
        DARK_GRAY,
        DARK_BLUE,
        DARK_GREEN,
        DARK_BROWN,
        DARK_RED,
    )


# ==============================================================================
# 1. Archive Loading & Quantitative Summary Utilities
# ==============================================================================
def _unwrap_scalar(val):
    """Safely convert 0-D NumPy scalars loaded from .npz into native Python types."""
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return val.item()
    return val


def load_lab2_run(npz_path: str) -> dict:
    """Load a single Lab 2 `.npz` archive into a clean Python dictionary."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Cannot find Lab 2 run archive: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        run = {
            'filepath': npz_path,
            'filename': os.path.basename(npz_path),
            'scenario': str(_unwrap_scalar(data['scenario'])),
            'graph_type': str(_unwrap_scalar(data['graph_type'])),
            'epsilon': float(_unwrap_scalar(data['epsilon'])),
            'dt': float(_unwrap_scalar(data['dt'])),
            'max_steps': int(_unwrap_scalar(data['max_steps'])),
            'convergence_tol': float(_unwrap_scalar(data['convergence_tol'])),
            'num_agents': int(_unwrap_scalar(data['num_agents'])),
            'env_size_x': float(_unwrap_scalar(data['env_size_x'])),
            'env_size_y': float(_unwrap_scalar(data['env_size_y'])),
            'leader_ids': [int(x) for x in np.asarray(data['leader_ids']).ravel()],
            'follower_ids': [int(x) for x in np.asarray(data['follower_ids']).ravel()],
            'initial_positions': np.asarray(data['initial_positions'], dtype=float),
            'expected_eq': np.asarray(data['expected_eq'], dtype=float),
            'adjacency': np.asarray(data['adjacency'], dtype=float),
            'state_history': np.asarray(data['state_history'], dtype=float),
            'command_history': np.asarray(data['command_history'], dtype=float),
            'disagreement_hist': np.asarray(data['disagreement_hist'], dtype=float),
            'max_spread_hist': np.asarray(data['max_spread_hist'], dtype=float),
            'centroid_drift_hist': np.asarray(data['centroid_drift_hist'], dtype=float),
            'converged_step': int(_unwrap_scalar(data['converged_step'])),
            'diverged': bool(_unwrap_scalar(data['diverged'])),
            'lambda_2': float(_unwrap_scalar(data['lambda_2'])),
            'lambda_max': float(_unwrap_scalar(data['lambda_max'])),
            'lambda_min_ff': float(_unwrap_scalar(data['lambda_min_ff'])),
            'epsilon_max_theory': float(_unwrap_scalar(data['epsilon_max_theory'])),
            'epsilon_safe_bound': float(_unwrap_scalar(data['epsilon_safe_bound'])),
        }

    # Compute exact theoretical spectral contraction factor rho(epsilon)
    run['rho_theory'] = EnvironmentVisualizer.compute_theoretical_spectral_radius(
        run['adjacency'], run['epsilon'], run['scenario']
    )
    run['spectral_info'] = {
        'lambda_2': run['lambda_2'],
        'lambda_max': run['lambda_max'],
        'lambda_min_ff': run['lambda_min_ff'],
        'epsilon_max_theory': run['epsilon_max_theory'],
        'epsilon_safe_bound': run['epsilon_safe_bound'],
    }
    return run


def load_all_runs(results_dir: str = 'results') -> list:
    """Discover and load all `lab2_*.npz` run archives inside `results_dir`."""
    pattern = os.path.join(results_dir, 'lab2_*.npz')
    paths = sorted(glob.glob(pattern))
    runs = []
    for p in paths:
        try:
            runs.append(load_lab2_run(p))
        except Exception as exc:
            print(f"[WARN] Skipping unreadable archive '{p}': {exc}")
    return runs


def print_run_summary_table(runs: list, csv_path: str = None):
    """Print a Lecture-3-aligned summary table across all loaded runs and optionally export CSV."""
    if not runs:
        print("\n[INFO] No Lab 2 `.npz` run archives found. Run `sim_lab2.launch.py` first.\n")
        return

    graph_order = {'path': 0, 'ring': 1, 'star': 2, 'complete': 3}
    runs_sorted = sorted(
        runs,
        key=lambda r: (
            0 if r['scenario'] == 'leaderless' else 1,
            graph_order.get(r['graph_type'], 99),
            r['epsilon'],
        ),
    )

    print("\n==========================================================================================================")
    print(" LAB 2 CONSENSUS PERFORMANCE SUMMARY (ALL RECORDED RUNS)")
    print("==========================================================================================================")
    header = (
        f" {'Scenario':<15} {'Graph':<9} {'eps':>5} {'eps_max':>7} {'lam_conn':>8} "
        f"{'rho':>6} {'k_conv':>6} {'||d||_end':>9} {'spread':>7} {'drift':>7} {'Status':<10}"
    )
    print(header)
    print("-" * len(header))

    rows_for_csv = []
    for r in runs_sorted:
        lam_conn = r['lambda_2'] if r['scenario'] == 'leaderless' else r['lambda_min_ff']
        k_conv_str = (
            'DIV' if r['diverged']
            else (f"{r['converged_step']:d}" if r['converged_step'] >= 0 else f">{r['max_steps']}")
        )
        dis_end = float(r['disagreement_hist'][-1]) if len(r['disagreement_hist']) > 0 else 0.0
        spr_end = float(r['max_spread_hist'][-1]) if len(r['max_spread_hist']) > 0 else 0.0
        dr_end = float(r['centroid_drift_hist'][-1]) if len(r['centroid_drift_hist']) > 0 else 0.0
        status = (
            'DIVERGED' if r['diverged']
            else ('CONVERGED' if r['converged_step'] >= 0 else 'SLOW')
        )
        print(
            f" {r['scenario']:<15} {r['graph_type']:<9} {r['epsilon']:>5.2f} "
            f"{r['epsilon_max_theory']:>7.3f} {lam_conn:>8.3f} {r['rho_theory']:>6.3f} "
            f"{k_conv_str:>6} {dis_end:>9.4f} {spr_end:>7.4f} {dr_end:>7.4f} {status:<10}"
        )
        rows_for_csv.append({
            'scenario': r['scenario'],
            'graph_type': r['graph_type'],
            'epsilon': round(r['epsilon'], 4),
            'epsilon_max_theory': round(r['epsilon_max_theory'], 4),
            'lambda_connectivity': round(lam_conn, 4),
            'rho_theory': round(r['rho_theory'], 4),
            'converged_step': r['converged_step'],
            'final_disagreement_norm': round(dis_end, 5),
            'final_max_spread': round(spr_end, 5),
            'final_centroid_drift': round(dr_end, 5),
            'status': status,
            'archive_file': r['filename'],
        })

    print("==========================================================================================================\n")

    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_for_csv[0].keys()))
            writer.writeheader()
            writer.writerows(rows_for_csv)
        print(f"Saved metrics summary CSV to: {csv_path}")


# ==============================================================================
# 2. Analysis & Visualisation Tasks (Using visualizer.py)
# ==============================================================================
def _build_visualizer_for_run(run: dict) -> EnvironmentVisualizer:
    """Create and configure an offline EnvironmentVisualizer instance for a run."""
    vis = EnvironmentVisualizer(
        env_size_x=run['env_size_x'],
        env_size_y=run['env_size_y'],
        num_agents=run['num_agents'],
        leader_indices=run['leader_ids'],
        lab2_mode=True,
        enable_live=False,
    )
    vis.configure_lab2_consensus(
        adjacency=run['adjacency'],
        scenario=run['scenario'],
        graph_type=run['graph_type'],
        epsilon=run['epsilon'],
        max_steps=run['max_steps'],
        convergence_tol=run['convergence_tol'],
        initial_positions=run['initial_positions'],
        expected_eq=run['expected_eq'],
        spectral_info=run['spectral_info'],
        enable_live=False,
    )
    return vis


def run_topology_comparison(
    runs: list,
    scenario: str = 'leaderless',
    epsilon: float = 0.15,
    results_dir: str = 'results',
    show_plot: bool = False,
    verbose: bool = True,
):
    """
    Filter all recorded runs matching `(scenario, epsilon)` across different
    graph topologies and generate the 3-panel Topology Comparison figure.
    """
    # ==========================================================================
    # STUDENT TASK 1: Filter Runs for Graph Topology Evaluation (Parts 3 & 5)
    # --------------------------------------------------------------------------
    # Select all runs in `runs` that match `scenario` and `epsilon` (within
    # tolerance 1e-3), keeping one run per graph_type, and call
    # `EnvironmentVisualizer.plot_lab2_topology_comparison(...)`.
    # ==========================================================================
    matched_by_graph = {}
    for r in runs:
        if r['scenario'] == scenario and abs(r['epsilon'] - epsilon) < 1e-3:
            matched_by_graph[r['graph_type']] = r

    selected = list(matched_by_graph.values())
    if len(selected) < 2:
        if verbose:
            print(
                f"[INFO] Topology comparison skipped for scenario='{scenario}', eps={epsilon:.2f} "
                f"(found {len(selected)} graph(s); need at least 2)."
            )
        return None

    eps_tag = f"{epsilon:.2f}".replace('.', 'p')
    out_png = os.path.join(results_dir, f"lab2_topology_comparison_{scenario}_eps{eps_tag}.png")
    EnvironmentVisualizer.plot_lab2_topology_comparison(
        selected, save_path=out_png, show_plot=show_plot
    )
    print(f"Saved topology comparison figure ({len(selected)} graphs) to: {out_png}")
    return out_png


def run_epsilon_sensitivity(
    runs: list,
    scenario: str = 'leaderless',
    graph_type: str = 'star',
    results_dir: str = 'results',
    show_plot: bool = False,
    verbose: bool = True,
):
    """
    Filter all recorded runs matching `(scenario, graph_type)` across different
    step sizes epsilon and generate the 2-panel Sensitivity Analysis figure.
    """
    # ==========================================================================
    # STUDENT TASK 2: Filter Runs for Step-Size (epsilon) Sensitivity (Part 4)
    # --------------------------------------------------------------------------
    # Select all runs in `runs` matching `scenario` and `graph_type` with
    # distinct epsilon values, then invoke
    # `EnvironmentVisualizer.plot_lab2_epsilon_sensitivity(...)`.
    # ==========================================================================
    matched_by_eps = {}
    for r in runs:
        if r['scenario'] == scenario and r['graph_type'] == graph_type:
            matched_by_eps[round(r['epsilon'], 4)] = r

    selected = list(matched_by_eps.values())
    if len(selected) < 2:
        if verbose:
            print(
                f"[INFO] Epsilon sensitivity skipped for scenario='{scenario}', graph='{graph_type}' "
                f"(found {len(selected)} epsilon value(s); need at least 2)."
            )
        return None

    out_png = os.path.join(results_dir, f"lab2_epsilon_sensitivity_{scenario}_{graph_type}.png")
    EnvironmentVisualizer.plot_lab2_epsilon_sensitivity(
        selected, save_path=out_png, show_plot=show_plot
    )
    print(f"Saved epsilon sensitivity figure ({len(selected)} values) to: {out_png}")
    return out_png


def plot_leaderless_vs_leader_follower(
    runs: list,
    graph_type: str = 'ring',
    epsilon: float = 0.15,
    results_dir: str = 'results',
    show_plot: bool = False,
    verbose: bool = True,
):
    """
    Direct side-by-side comparison of Leaderless Average Consensus vs.
    Leader-Follower Consensus on the same graph topology and step size:
      (a) Equilibrium Error ||delta[k]||_F (log scale)
      (b) Team Centroid Shift ||p_bar[k] - p_bar[0]|| (Passive Invariant vs. Active Steering)
    """
    run_ll = next(
        (r for r in runs if r['scenario'] == 'leaderless'
         and r['graph_type'] == graph_type and abs(r['epsilon'] - epsilon) < 1e-3),
        None,
    )
    run_lf = next(
        (r for r in runs if r['scenario'] == 'leader_follower'
         and r['graph_type'] == graph_type and abs(r['epsilon'] - epsilon) < 1e-3),
        None,
    )
    if run_ll is None or run_lf is None:
        if verbose:
            print(
                f"[INFO] Leaderless vs. Leader-Follower comparison skipped for graph='{graph_type}', "
                f"eps={epsilon:.2f} (need both scenarios recorded)."
            )
        return None

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=240)
    fig.patch.set_facecolor('white')
    fig.suptitle(
        f"Lab 2 Comparison: Leaderless vs. Leader-Follower Consensus  |  "
        rf"Graph: {graph_type.upper()}, $\epsilon = {epsilon:.2f}$",
        fontsize=16.5, fontweight='bold', color=DARK_BLACK, y=0.960,
    )

    k_ll = np.arange(len(run_ll['disagreement_hist']))
    k_lf = np.arange(len(run_lf['disagreement_hist']))
    eps_floor = 1e-4

    # Left: Disagreement norm decay
    ax_l.set_facecolor('white')
    ax_l.semilogy(
        k_ll, np.maximum(run_ll['disagreement_hist'], eps_floor),
        color=DARK_BLUE, linestyle='-', linewidth=2.8,
        label=rf"Leaderless ($\lambda_2={run_ll['lambda_2']:.2f},\;\rho={run_ll['rho_theory']:.3f}$)",
    )
    ax_l.semilogy(
        k_lf, np.maximum(run_lf['disagreement_hist'], eps_floor),
        color=DARK_RED, linestyle='--', linewidth=2.8,
        label=rf"Leader-Follower ($\lambda_{{\min}}(L_{{FF}})={run_lf['lambda_min_ff']:.2f},\;\rho={run_lf['rho_theory']:.3f}$)",
    )
    ax_l.axhline(run_ll['convergence_tol'], color=DARK_GRAY, linestyle=':', linewidth=1.6,
                 label=f"Tol ({run_ll['convergence_tol']:.2f} m)")
    ax_l.set_xlim(0, max(k_ll[-1], k_lf[-1]))
    ax_l.set_ylim(1e-3, 30.0)
    ax_l.set_title(r'(a) Equilibrium Error Decay $\Vert\delta[k]\Vert_F$',
                   fontsize=14.0, fontweight='bold', color=DARK_BLACK, pad=8)
    ax_l.set_xlabel('Discrete iteration k', fontsize=13.2, fontweight='bold', color=DARK_BLACK)
    ax_l.set_ylabel('Error norm (m, log scale)', fontsize=13.2, fontweight='bold', color=DARK_BLACK)
    ax_l.grid(True, which='both', linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.8)
    ax_l.legend(loc='lower left', fontsize=11.8, frameon=True, facecolor='white', edgecolor=DARK_NAVY)

    # Right: Team Centroid Shift (Lecture 3 Passive Invariant vs. Active Steering)
    ax_r.set_facecolor('white')
    ax_r.plot(
        k_ll, run_ll['centroid_drift_hist'],
        color=DARK_BLUE, linestyle='-', linewidth=2.8,
        label=r'Leaderless: invariant centroid $\bar{\mathbf{p}}[k] = \bar{\mathbf{p}}[0]$',
    )
    ax_r.plot(
        k_lf, run_lf['centroid_drift_hist'],
        color=DARK_RED, linestyle='--', linewidth=2.8,
        label=r'Leader-Follower: centroid steered to $\mathbf{p}_L$',
    )
    max_dr = max(0.5, float(np.max(run_lf['centroid_drift_hist'])) * 1.22)
    ax_r.set_xlim(0, max(k_ll[-1], k_lf[-1]))
    ax_r.set_ylim(-0.05 * max_dr, max_dr)
    ax_r.set_title(r'(b) Team Centroid Shift $\Vert\bar{\mathbf{p}}[k] - \bar{\mathbf{p}}[0]\Vert$',
                   fontsize=14.0, fontweight='bold', color=DARK_BLACK, pad=8)
    ax_r.set_xlabel('Discrete iteration k', fontsize=13.2, fontweight='bold', color=DARK_BLACK)
    ax_r.set_ylabel('Centroid shift from start (m)', fontsize=13.2, fontweight='bold', color=DARK_BLACK)
    ax_r.grid(True, linestyle=':', color=DARK_GRAY, alpha=0.35, linewidth=0.8)
    ax_r.legend(
        loc='lower right', fontsize=11.8, frameon=True,
        facecolor='white', edgecolor=DARK_NAVY, bbox_to_anchor=(0.99, 0.14),
    )

    for ax in (ax_l, ax_r):
        ax.tick_params(labelsize=12.5, colors=DARK_BLACK)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight('bold')
        for sp in ax.spines.values():
            sp.set_edgecolor(DARK_BLACK)
            sp.set_linewidth(1.8)

    plt.subplots_adjust(left=0.065, right=0.975, bottom=0.135, top=0.845, wspace=0.22)
    eps_tag = f"{epsilon:.2f}".replace('.', 'p')
    out_png = os.path.join(results_dir, f"lab2_compare_modes_{graph_type}_eps{eps_tag}.png")
    os.makedirs(results_dir, exist_ok=True)
    fig.savefig(out_png, dpi=240, facecolor='white')
    if show_plot and _HAS_DISPLAY:
        plt.show(block=True)
    plt.close(fig)
    print(f"Saved Leaderless vs. Leader-Follower comparison to: {out_png}")
    return out_png


def replay_single_run(
    run: dict,
    results_dir: str = 'results',
    export_gif: bool = True,
    regenerate_report: bool = False,
    stride: int = 2,
    fps: float = 8.0,
    show_plot: bool = False,
):
    """
    Replay a single `.npz` archive to export an offline 2-panel animated GIF
    and (optionally) regenerate its 2x3 consensus performance report.
    """
    # ==========================================================================
    # STUDENT TASK 3: Customise Offline Animation Replay (Part 6)
    # --------------------------------------------------------------------------
    # Adjust `stride` (e.g., 1 for unstable short runs, 2-3 for 80-step runs)
    # and `fps` (playback speed) to export clean animations for your lab notes.
    # ==========================================================================
    vis = _build_visualizer_for_run(run)
    eps_tag = f"{run['epsilon']:.2f}".replace('.', 'p')
    base = f"lab2_{run['scenario']}_{run['graph_type']}_eps{eps_tag}"

    outputs = {}
    if regenerate_report:
        report_png = os.path.join(results_dir, f"{base}_report.png")
        vis.plot_lab2_consensus_metrics(
            state_history=run['state_history'],
            disagreement_hist=run['disagreement_hist'],
            max_spread_hist=run['max_spread_hist'],
            centroid_drift_hist=run['centroid_drift_hist'],
            converged_step=run['converged_step'],
            diverged=run['diverged'],
            save_path=report_png,
            save_prompt=False,
            show_plot=show_plot,
        )
        outputs['report_png'] = report_png
        print(f"Regenerated 2x3 report: {report_png}")

    if export_gif:
        # Automatically use stride=1 for short diverging runs so every oscillation frame is visible
        eff_stride = 1 if len(run['state_history']) <= 25 else max(1, int(stride))
        gif_path = os.path.join(results_dir, f"{base}_animation.gif")
        vis.export_lab2_gif(
            state_history=run['state_history'],
            disagreement_hist=run['disagreement_hist'],
            max_spread_hist=run['max_spread_hist'],
            centroid_drift_hist=run['centroid_drift_hist'],
            converged_step=run['converged_step'],
            diverged=run['diverged'],
            gif_path=gif_path,
            stride=eff_stride,
            fps=fps,
            dpi=100,
        )
        outputs['gif'] = gif_path
        print(f"Exported animated GIF: {gif_path}")

    return outputs


# ==============================================================================
# 3. Command-Line Entry Point & Auto-Suite
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description='Lab 2 Consensus Offline Replay, Topology Comparison & Sensitivity Analyser'
    )
    parser.add_argument(
        '--results-dir', default='results',
        help='Directory containing `lab2_*.npz` archives (default: results).',
    )
    parser.add_argument(
        '--mode',
        choices=['all', 'summary', 'topology', 'sensitivity', 'compare_modes', 'gif'],
        default='all',
        help='Analysis mode to run (default: all).',
    )
    parser.add_argument(
        '--scenario', choices=['leaderless', 'leader_follower'], default='leaderless',
        help='Target scenario for single-mode commands (default: leaderless).',
    )
    parser.add_argument(
        '--graph', choices=['path', 'ring', 'star', 'complete'], default='star',
        help='Target graph topology for sensitivity / compare_modes / gif (default: star).',
    )
    parser.add_argument(
        '--epsilon', type=float, default=0.15,
        help='Target step size epsilon for topology / compare_modes / gif (default: 0.15).',
    )
    parser.add_argument(
        '--stride', type=int, default=2,
        help='Frame stride when exporting animated GIFs (default: 2).',
    )
    parser.add_argument(
        '--fps', type=float, default=8.0,
        help='Playback frames per second for exported GIFs (default: 8.0).',
    )
    parser.add_argument(
        '--show', action='store_true',
        help='Display figures interactively if an X11/GUI display is attached.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    runs = load_all_runs(args.results_dir)

    csv_path = os.path.join(args.results_dir, 'lab2_metrics_summary.csv')
    print_run_summary_table(runs, csv_path=csv_path if runs else None)
    if not runs:
        return

    if args.mode == 'summary':
        return

    if args.mode == 'topology':
        run_topology_comparison(
            runs, scenario=args.scenario, epsilon=args.epsilon,
            results_dir=args.results_dir, show_plot=args.show,
        )
        return

    if args.mode == 'sensitivity':
        run_epsilon_sensitivity(
            runs, scenario=args.scenario, graph_type=args.graph,
            results_dir=args.results_dir, show_plot=args.show,
        )
        return

    if args.mode == 'compare_modes':
        plot_leaderless_vs_leader_follower(
            runs, graph_type=args.graph, epsilon=args.epsilon,
            results_dir=args.results_dir, show_plot=args.show,
        )
        return

    if args.mode == 'gif':
        target = next(
            (r for r in runs if r['scenario'] == args.scenario
             and r['graph_type'] == args.graph and abs(r['epsilon'] - args.epsilon) < 1e-3),
            None,
        )
        if target is None:
            print(
                f"[ERROR] No archive found matching scenario='{args.scenario}', "
                f"graph='{args.graph}', epsilon={args.epsilon:.2f}."
            )
            return
        replay_single_run(
            target, results_dir=args.results_dir, export_gif=True,
            regenerate_report=True, stride=args.stride, fps=args.fps, show_plot=args.show,
        )
        return

    # --------------------------------------------------------------------------
    # Default `--mode all`: Auto-detect and generate every available Lab 2 plot
    # --------------------------------------------------------------------------
    # 1. Topology comparisons for every (scenario, epsilon) group with >= 2 graphs
    scen_eps_pairs = sorted({(r['scenario'], round(r['epsilon'], 3)) for r in runs})
    for scen, eps in scen_eps_pairs:
        run_topology_comparison(
            runs, scenario=scen, epsilon=eps,
            results_dir=args.results_dir, show_plot=args.show, verbose=False,
        )

    # 2. Step-size sensitivity plots for every (scenario, graph) group with >= 2 epsilons
    scen_graph_pairs = sorted({(r['scenario'], r['graph_type']) for r in runs})
    for scen, gtype in scen_graph_pairs:
        run_epsilon_sensitivity(
            runs, scenario=scen, graph_type=gtype,
            results_dir=args.results_dir, show_plot=args.show, verbose=False,
        )

    # 3. Direct Leaderless vs. Leader-Follower comparisons where both exist
    graph_eps_pairs = sorted({(r['graph_type'], round(r['epsilon'], 3)) for r in runs})
    for gtype, eps in graph_eps_pairs:
        plot_leaderless_vs_leader_follower(
            runs, graph_type=gtype, epsilon=eps,
            results_dir=args.results_dir, show_plot=args.show, verbose=False,
        )

    # 4. Export representative animated GIFs (default: ring leaderless, ring leader-follower,
    #    and any diverging sensitivity run so students can inspect instability visually)
    gif_targets = []
    for scen, gtype, eps in [
        ('leaderless', 'ring', args.epsilon),
        ('leader_follower', 'ring', args.epsilon),
    ]:
        match = next(
            (r for r in runs if r['scenario'] == scen and r['graph_type'] == gtype
             and abs(r['epsilon'] - eps) < 1e-3),
            None,
        )
        if match is not None:
            gif_targets.append(match)

    # Also include the first diverged run (if any) to showcase epsilon > 2/lambda_max
    div_run = next((r for r in runs if r['diverged']), None)
    if div_run is not None and div_run not in gif_targets:
        gif_targets.append(div_run)

    for tgt in gif_targets:
        replay_single_run(
            tgt, results_dir=args.results_dir, export_gif=True,
            regenerate_report=False, stride=args.stride, fps=args.fps, show_plot=False,
        )


if __name__ == '__main__':
    main()
