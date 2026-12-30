#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab3_replay.py
Location:           <swarm_ws>/src/swarm_ros_bridge/sim_lab3_replay.py
Description:        Offline Replay, Performance Evaluation, Sensitivity Audit,
                    and Animated GIF Generator for Lab 3 (Swarm Flocking &
                    Formation Control, COMP4241, Durham University).

                    Follows the Lab 1-4 module convention: loads recorded
                    `.npz` archives from `results/` and saves all generated
                    PNG figures, animated GIFs, and CSV summaries inside
                    `results/` (only Lab 5 uses a dedicated report folder).

                    Zero ROS 2 (`rclpy`) dependency — works standalone via
                    `python3 src/swarm_ros_bridge/sim_lab3_replay.py` or via
                    `ros2 run swarm_ros_bridge sim_lab3_replay` (once added to
                    `setup.py`). Always runs headlessly (`Agg` backend) so no
                    distorted GUI popups appear across macOS/Windows/Linux;
                    prints clear green terminal notices showing the exact path
                    to every saved file.

                    Sensitivity Study Rules (Enforced Automatically):
                      - Minimum 3 distinct values per parameter (3-4+ recommended)
                      - Maximum 2 swept parameters per sensitivity study
                      - Checks data sufficiency and prints actionable feedback
                        (including ready-to-copy `ros2 launch` commands for any
                        missing runs) before plotting.

Usage Examples (from `/workspace/swarm_ws`):
    # Auto-analyse all Lab 3 runs in results/, audit sensitivity & save GIFs
    python3 src/swarm_ros_bridge/sim_lab3_replay.py

    # Specific modes
    python3 src/swarm_ros_bridge/sim_lab3_replay.py --mode summary
    python3 src/swarm_ros_bridge/sim_lab3_replay.py --mode topology --scenario leader_follower --controller viscoelastic
    python3 src/swarm_ros_bridge/sim_lab3_replay.py --mode controllers --network proximity_conditioned
    python3 src/swarm_ros_bridge/sim_lab3_replay.py --mode sensitivity --scenario leader_follower --params k,c
    python3 src/swarm_ros_bridge/sim_lab3_replay.py --mode gif --run-tag k008

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       December 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Always render headlessly so students on macOS/Windows/Linux get consistent high-DPI files
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Support running both inside an installed ROS 2 workspace and standalone from source
try:
    from swarm_ros_bridge.visualizer import (
        EnvironmentVisualizer,
        DARK_BLACK,
        DARK_NAVY,
        DARK_GRAY,
        DARK_BLUE,
        DARK_TEAL,
        DARK_GREEN,
        DARK_BROWN,
        DARK_RED,
        DARK_PURPLE,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    for _cand in (_THIS_DIR, os.path.join(_THIS_DIR, "swarm_ros_bridge")):
        if os.path.isdir(_cand) and _cand not in sys.path:
            sys.path.insert(0, _cand)
    from visualizer import (
        EnvironmentVisualizer,
        DARK_BLACK,
        DARK_NAVY,
        DARK_GRAY,
        DARK_BLUE,
        DARK_TEAL,
        DARK_GREEN,
        DARK_BROWN,
        DARK_RED,
        DARK_PURPLE,
    )


# ==============================================================================
# Sensitivity Study Policy & Terminal Styling
# ==============================================================================
MIN_SENSITIVITY_RUNS: int = 3       # Require >= 3 distinct values (3-4+ recommended)
RECOMMENDED_SENSITIVITY_RUNS: int = 4
MAX_SENSITIVITY_PARAMS: int = 2     # Allow at most 2 swept parameters per study

# Suggested parameter values printed in feedback when runs are missing
_SUGGESTED_SWEEPS: Dict[str, List[float]] = {
    "k":                  [0.03, 0.06, 0.12, 0.25],
    "c":                  [0.0,  0.25, 0.80, 1.90],
    "gamma":              [0.05, 0.16, 0.30, 0.50],
    "gamma_c":            [0.0,  0.08, 0.20, 0.40],
    "epsilon":            [0.05, 0.10, 0.20, 0.35],
    "k_cohesion":         [0.10, 0.35, 0.70, 1.20],
    "k_alignment":        [0.10, 0.40, 0.80, 1.40],
    "k_nav":              [0.02, 0.10, 0.20, 0.40],
    "target_heading_deg": [0.0,  45.0, 90.0, 135.0],
    "neighbor_radius":    [3.5,  5.5,  8.0,  12.0],
    "max_neighbors":      [2,    3,    4],
    "num_leaders":        [1,    2,    3],
    "target_angle_deg":   [15.0, 30.0, 45.0, 60.0],
}

_PARAM_DISPLAY_NAMES: Dict[str, str] = {
    "k":                  "k (Spring Stiffness)",
    "c":                  "c (Damping Coefficient)",
    "gamma":              "gamma (Leader Attraction)",
    "gamma_c":            "gamma_c (Leader Damping)",
    "epsilon":            "epsilon (1st-Order Gain)",
    "k_cohesion":         "k_cohesion (Cohesion Gain)",
    "k_alignment":        "k_alignment (Alignment Gain)",
    "k_nav":              "k_nav (Navigation Gain)",
    "target_heading_deg": "target_heading_deg (deg)",
    "neighbor_radius":    "neighbor_radius (m)",
    "max_neighbors":      "max_neighbors",
    "num_leaders":        "num_leaders",
    "target_angle_deg":   "target_angle_deg (deg)",
}

# Primary control-gain keys checked first during OFAT sensitivity detection
_PRIMARY_CONTROL_KEYS: Dict[str, Tuple[str, ...]] = {
    "flocking":     ("k_cohesion", "k_alignment", "k_nav", "target_heading_deg"),
    "viscoelastic": ("k", "c", "gamma", "gamma_c"),
    "undamped":     ("k", "gamma"),
    "first_order":  ("epsilon", "gamma"),
}
_ENV_META_KEYS: Dict[str, Tuple[str, ...]] = {
    "flocking":        ("neighbor_radius", "max_neighbors"),
    "leader_follower": ("neighbor_radius", "max_neighbors", "num_leaders", "target_angle_deg"),
}

# ANSI color helpers
_ANSI_GREEN_BOLD = "\033[1;32m"
_ANSI_GREEN      = "\033[0;32m"
_ANSI_AMBER_BOLD = "\033[1;33m"
_ANSI_AMBER      = "\033[0;33m"
_ANSI_RED_BOLD   = "\033[1;31m"
_ANSI_RESET      = "\033[0m"


def _color(text: str, code: str) -> str:
    if "NO_COLOR" in os.environ:
        return text
    return f"{code}{text}{_ANSI_RESET}"


def _print_saved_files(saved_items: Sequence[Tuple[str, str]], results_dir: str) -> None:
    """Print a prominent green terminal guide showing students where outputs were saved."""
    if not saved_items:
        return
    bar = "=" * 78
    abs_res = os.path.abspath(results_dir)
    print("\n" + _color(bar, _ANSI_GREEN_BOLD))
    print(_color("  SAVED LAB 3 RESULTS — Open directly from your swarm_ws/results/ folder:", _ANSI_GREEN_BOLD))
    print(_color(bar, _ANSI_GREEN_BOLD))
    for label, path in saved_items:
        rel_path = os.path.relpath(path, os.getcwd())
        abs_path = os.path.abspath(path)
        print(_color(f"  ✓ {label:28s}: {rel_path}", _ANSI_GREEN_BOLD))
        if abs_path != rel_path:
            print(_color(f"    {'':28s}  (Full path: {abs_path})", _ANSI_GREEN))
    print(_color("-" * 78, _ANSI_GREEN))
    print(_color(f"  Results directory : {abs_res}", _ANSI_GREEN_BOLD))
    print(_color("  Host computer path: <your-repo-folder>/swarm_ws/results/", _ANSI_GREEN))
    print(_color("  Tip: Open PNGs/GIFs in Finder (macOS), File Explorer (Windows), or VS Code.", _ANSI_GREEN))
    print(_color(bar, _ANSI_GREEN_BOLD) + "\n")


# ==============================================================================
# 1. Archive Discovery, Loading & Quantitative Summary Table
# ==============================================================================
def _optional_array(data: Any, key: str) -> Optional[np.ndarray]:
    if key not in data.files:
        return None
    arr = np.asarray(data[key], dtype=float)
    return arr if arr.size > 0 else None


def load_lab3_run(npz_path: str) -> Optional[Dict[str, Any]]:
    """
    Load a Lab 3 `.npz` archive produced by `sim_lab3_node.py`.
    Returns None cleanly if the archive belongs to another lab (e.g. Lab 2).
    """
    if not os.path.isfile(npz_path):
        raise FileNotFoundError(f"Cannot find Lab 3 archive: {npz_path}")

    required_keys = {"meta_json", "t_data", "state_history", "alignment_hist", "cohesiveness_hist", "force_hist"}
    with np.load(npz_path, allow_pickle=False) as data:
        if not required_keys.issubset(set(data.files)):
            return None
        try:
            meta = json.loads(str(data["meta_json"]))
        except Exception:
            return None

        scenario = str(meta.get("scenario_type", ""))
        if scenario not in ("flocking", "leader_follower") or "controller_mode" not in meta:
            return None

        adj_active = np.asarray(data["adjacency_matrix"], dtype=int)
        t_data = np.asarray(data["t_data"], dtype=float)
        if t_data.size == 0:
            return None

        ctrl_params = dict(meta.get("control_params", {}))
        graph_active = meta.get("graph_metrics", {}).get("active", {})
        num_edges = int(np.sum(adj_active > 0) // 2)

        # Flat parameter map used by sensitivity audit
        param_map: Dict[str, Any] = {}
        for k, v in ctrl_params.items():
            if isinstance(v, (int, float)):
                param_map[k] = round(float(v), 5)
        for mk in ("neighbor_radius", "max_neighbors", "target_angle_deg"):
            mv = meta.get(mk)
            if mv is not None and isinstance(mv, (int, float)):
                param_map[mk] = round(float(mv), 5)
        param_map["num_leaders"] = len(meta.get("leader_ids", []))

        run: Dict[str, Any] = {
            "filepath":           npz_path,
            "filename":           os.path.basename(npz_path),
            "mtime":              os.path.getmtime(npz_path),
            "run_id":             str(meta.get("run_id", os.path.splitext(os.path.basename(npz_path))[0])),
            "run_tag":            str(meta.get("run_tag", "")),
            "timestamp":          str(meta.get("timestamp", "")),
            "scenario":           scenario,
            "controller_name":    str(meta["controller_mode"]),
            "network_type":       str(meta.get("network_type", "proximity_conditioned")),
            "subscribe_mode":     str(meta.get("subscribe_mode", "all")),
            "num_agents":         int(meta.get("num_agents", data["state_history"].shape[1])),
            "env_size_x":         float(meta.get("env_size_x", 20.0)),
            "env_size_y":         float(meta.get("env_size_y", 20.0)),
            "leader_ids":         [int(x) for x in meta.get("leader_ids", [])],
            "dt":                 float(meta.get("dt", 0.1)),
            "seed":               meta.get("seed"),
            "safe_dist":          float(meta.get("safe_dist", 2.0)),
            "target_angle_deg":   float(meta["target_angle_deg"]) if meta.get("target_angle_deg") is not None else 30.0,
            "control_params":     ctrl_params,
            "param_map":          param_map,
            "stability_warning":  bool(meta.get("stability_warning", False)),
            "force_topic_active": bool(meta.get("force_topic_active", True)),
            "d_max":              graph_active.get("d_max"),
            "fiedler_lambda2":    graph_active.get("fiedler_lambda2"),
            "k_max":              graph_active.get("k_max"),
            "num_edges":          num_edges,
            "summary_kpis":       dict(meta.get("summary_kpis", {})),
            "t_data":             t_data,
            "state_history":      np.asarray(data["state_history"], dtype=float),
            "full_state_history": _optional_array(data, "full_state_history"),
            "commands_history":   _optional_array(data, "commands_history"),
            "forces_history":     _optional_array(data, "forces_history"),
            "alignment_hist":     np.asarray(data["alignment_hist"], dtype=float),
            "cohesiveness_hist":  np.asarray(data["cohesiveness_hist"], dtype=float),
            "force_hist":         np.asarray(data["force_hist"], dtype=float),
            "min_dist_hist":      np.asarray(data["min_dist_hist"], dtype=float),
            "mean_dist_hist":     _optional_array(data, "mean_dist_hist"),
            "pos_err_hist":       _optional_array(data, "pos_err_hist"),
            "shape_err_hist":     _optional_array(data, "shape_err_hist"),
            "target_positions":   _optional_array(data, "target_positions"),
            "adjacency":          adj_active,
        }
        return run


def load_all_runs(results_dir: str = "results") -> List[Dict[str, Any]]:
    """Discover and load all Lab 3 `.npz` archives inside `results_dir` (ignores Lab 1/2/4/5 files)."""
    if not os.path.isdir(results_dir):
        return []
    paths = sorted(glob.glob(os.path.join(results_dir, "*.npz")))
    runs: List[Dict[str, Any]] = []
    for p in paths:
        try:
            r = load_lab3_run(p)
            if r is not None:
                runs.append(r)
        except Exception as exc:
            print(_color(f"[WARN] Skipping unreadable archive '{p}': {exc}", _ANSI_AMBER))
    runs.sort(key=lambda r: (r["timestamp"], r["filename"]))
    return runs


def _fmt_param_brief(run: Dict[str, Any]) -> str:
    cp = run["control_params"]
    if run["controller_name"] == "flocking":
        return f"kc={cp.get('k_cohesion')},ka={cp.get('k_alignment')},kn={cp.get('k_nav')}"
    if run["controller_name"] == "first_order":
        return f"eps={cp.get('epsilon')},g={cp.get('gamma')}"
    return f"k={cp.get('k')},c={cp.get('c')},g={cp.get('gamma')}"


def print_run_summary_table(runs: Sequence[Dict[str, Any]], csv_path: Optional[str] = None) -> Optional[str]:
    """Print Lecture 4 performance summary across all loaded Lab 3 runs and export CSV."""
    if not runs:
        print(_color("\n[INFO] No Lab 3 `.npz` archives found in the results folder.", _ANSI_AMBER_BOLD))
        print("Run simulations first from `/workspace/swarm_ws`, for example:")
        print("  python3 src/swarm_ros_bridge/sim_lab3_init.py --scenario leader_follower")
        print("  ros2 launch swarm_ros_bridge sim_lab3.launch.py run_tag:=baseline")
        if os.path.isdir("lab3_logs") and glob.glob(os.path.join("lab3_logs", "*.npz")):
            print(_color(
                "  [Hint] Found `.npz` files inside 'lab3_logs/'. Re-run with "
                "`--results-dir lab3_logs`, or update log_dir/reports_dir defaults to 'results'.",
                _ANSI_AMBER_BOLD,
            ))
        print()
        return None

    print("\n" + "=" * 116)
    print(f"  LAB 3 FORMATION & FLOCKING PERFORMANCE SUMMARY ({len(runs)} recorded run(s))")
    print("=" * 116)
    header = (
        f" {'Scenario':<15} {'Controller':<12} {'Network':<10} {'N':>2} {'lam2':>5} "
        f"{'psi_end':>7} {'D_end':>6} {'FT_avg':>7} {'e_pos':>6} {'d_min':>6} "
        f"{'Gains':<22} {'Tag/Flag'}"
    )
    print(header)
    print("-" * len(header))

    csv_rows: List[Dict[str, Any]] = []
    for r in runs:
        kpis = r["summary_kpis"]
        net_s = "full" if r["network_type"] == "fully_connected" else "prox"
        lam2 = float(r["fiedler_lambda2"]) if r["fiedler_lambda2"] is not None else 0.0
        psi_end = float(r["alignment_hist"][-1])
        d_end = float(r["cohesiveness_hist"][-1])
        ft_avg = float(np.mean(r["force_hist"]))
        e_pos = float(r["pos_err_hist"][-1]) if r["pos_err_hist"] is not None else None
        e_pos_s = f"{e_pos:6.2f}" if e_pos is not None else "   N/A"
        d_min = float(np.min(r["min_dist_hist"]))
        flag = r["run_tag"] or "-"
        if r["stability_warning"]:
            flag = f"{flag} [k>=k_max]"
        if not r["force_topic_active"]:
            flag = f"{flag} [no F_T]"

        print(
            f" {r['scenario']:<15} {r['controller_name']:<12} {net_s:<10} {r['num_agents']:>2} "
            f"{lam2:>5.2f} {psi_end:>7.3f} {d_end:>6.3f} {ft_avg:>7.2f} {e_pos_s} {d_min:>6.2f} "
            f"{_fmt_param_brief(r):<22} {flag}"
        )

        csv_rows.append({
            "run_id":                 r["run_id"],
            "run_tag":                r["run_tag"],
            "scenario":               r["scenario"],
            "controller_mode":        r["controller_name"],
            "network_type":           r["network_type"],
            "subscribe_mode":         r["subscribe_mode"],
            "num_agents":             r["num_agents"],
            "num_leaders":            len(r["leader_ids"]),
            "seed":                   r["seed"],
            "num_edges":              r["num_edges"],
            "d_max":                  r["d_max"],
            "fiedler_lambda2":        r["fiedler_lambda2"],
            "k_max_bound":            r["k_max"],
            "duration_s":             kpis.get("duration_s", round(float(r["t_data"][-1]), 2)),
            "final_alignment_psi":    round(psi_end, 4),
            "time_to_psi_0_95_s":     kpis.get("time_to_psi_0_95_s"),
            "final_cohesiveness_d":   round(d_end, 4),
            "mean_total_force":       round(ft_avg, 4),
            "peak_total_force":       round(float(np.max(r["force_hist"])), 4),
            "final_pos_err_m":        round(e_pos, 4) if e_pos is not None else None,
            "final_shape_err_m":      kpis.get("final_shape_err_m"),
            "settling_time_s":        kpis.get("settling_time_s"),
            "min_inter_agent_dist_m": round(d_min, 4),
            "collision_steps":        kpis.get("collision_steps"),
            "control_params_json":    json.dumps(r["control_params"]),
            "stability_warning":      r["stability_warning"],
            "archive_file":           r["filename"],
        })

    print("=" * 116)

    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        return csv_path
    return None


# ==============================================================================
# 2. Visualizer Helper & Single-Run PNG Report + Animated GIF Exporter
# ==============================================================================
def _build_visualizer_for_run(run: Dict[str, Any]) -> EnvironmentVisualizer:
    vis = EnvironmentVisualizer(
        env_size_x=run["env_size_x"],
        env_size_y=run["env_size_y"],
        num_agents=run["num_agents"],
        leader_indices=run["leader_ids"],
        lab3_mode=True,
        enable_live=False,
    )
    vis.configure_lab3_formation(
        adjacency=run["adjacency"],
        scenario=run["scenario"],
        network_type=run["network_type"],
        controller_name=run["controller_name"],
        target_positions=run["target_positions"],
        leader_indices=run["leader_ids"],
        safe_dist=run["safe_dist"],
        target_angle_deg=run["target_angle_deg"],
        max_time=float(run["t_data"][-1]) if len(run["t_data"]) else 40.0,
        control_params=run["control_params"],
        enable_live=False,
    )
    return vis


def replay_single_run(
    run: Dict[str, Any],
    results_dir: str = "results",
    export_report: bool = True,
    export_gif: bool = True,
    stride: int = 6,
    fps: float = 10.0,
) -> List[Tuple[str, str]]:
    """Save a run's 2x3 performance graph PNG and/or offline animated GIF inside `results/`."""
    vis = _build_visualizer_for_run(run)
    saved: List[Tuple[str, str]] = []
    os.makedirs(results_dir, exist_ok=True)
    base = run["run_id"]

    if export_report:
        png_path = os.path.join(results_dir, f"{base}_report.png")
        vis.plot_lab3_formation_metrics(
            t_data=run["t_data"],
            state_history=run["state_history"],
            alignment_hist=run["alignment_hist"],
            cohesiveness_hist=run["cohesiveness_hist"],
            force_hist=run["force_hist"],
            min_dist_hist=run["min_dist_hist"],
            pos_err_hist=run["pos_err_hist"],
            shape_err_hist=run["shape_err_hist"],
            save_path=png_path,
            show_plot=False,
        )
        saved.append((f"Report PNG ({run['run_tag'] or run['controller_name']})", png_path))

    if export_gif:
        gif_path = os.path.join(results_dir, f"{base}_animation.gif")
        eff_stride = 1 if len(run["state_history"]) <= 30 else max(1, int(stride))
        try:
            vis.export_lab3_gif(
                t_data=run["t_data"],
                state_history=run["state_history"],
                alignment_hist=run["alignment_hist"],
                cohesiveness_hist=run["cohesiveness_hist"],
                force_hist=run["force_hist"],
                pos_err_hist=run["pos_err_hist"],
                gif_path=gif_path,
                stride=eff_stride,
                fps=fps,
                dpi=100,
            )
            saved.append((f"Replay GIF ({run['run_tag'] or run['controller_name']})", gif_path))
        except ImportError as exc:
            print(_color(f"[WARN] Skipping GIF export ({exc}). Install Pillow with `pip3 install pillow`.", _ANSI_AMBER_BOLD))

    return saved


# ==============================================================================
# 3. Network Topology & Controller Comparisons (Coursework & Lecture 4)
# ==============================================================================
def run_topology_comparison(
    runs: Sequence[Dict[str, Any]],
    scenario: str,
    controller_mode: str,
    results_dir: str = "results",
    verbose: bool = True,
) -> Optional[str]:
    """Compare Fully Connected vs. Proximity-Conditioned runs for `(scenario, controller_mode)`."""
    matched_by_net: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        if r["scenario"] == scenario and r["controller_name"] == controller_mode:
            # Keep newest run per network topology
            matched_by_net[r["network_type"]] = r

    selected = list(matched_by_net.values())
    if len(selected) < 2:
        if verbose:
            print(_color(
                f"[INFO] Topology comparison skipped for ({scenario}, {controller_mode}): "
                f"found {len(selected)} topology; run both 'fully_connected' and 'proximity_conditioned'.",
                _ANSI_AMBER,
            ))
        return None

    seeds = {r["seed"] for r in selected}
    if len(seeds) > 1:
        print(_color(
            f"[WARN] Topology comparison ({scenario}, {controller_mode}) mixes different seeds ({sorted(s for s in seeds if s is not None)}). "
            "Use the same seed in sim_lab3_init.py for a strictly controlled comparison.",
            _ANSI_AMBER,
        ))

    out_png = os.path.join(results_dir, f"lab3_topology_comparison_{scenario}_{controller_mode}.png")
    EnvironmentVisualizer.plot_lab3_topology_comparison(
        selected, save_path=out_png, show_plot=False
    )
    return out_png


def run_controller_comparison(
    runs: Sequence[Dict[str, Any]],
    network_type: str = "proximity_conditioned",
    results_dir: str = "results",
    verbose: bool = True,
) -> Optional[str]:
    """Compare First-Order vs. Undamped (c=0) vs. Viscoelastic (c>0) formation controllers (Lecture 4)."""
    order = ["first_order", "undamped", "viscoelastic"]
    nice_labels = {
        "first_order":  "First-Order (1st)",
        "undamped":     "Undamped (c = 0)",
        "viscoelastic": "Viscoelastic (c > 0)",
    }

    matched: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        if (
            r["scenario"] == "leader_follower"
            and r["network_type"] == network_type
            and r["controller_name"] in order
        ):
            matched[r["controller_name"]] = r

    if len(matched) < 2:
        if verbose:
            print(_color(
                f"[INFO] Controller comparison skipped for network='{network_type}': "
                f"found {list(matched.keys())} (need at least 2 of {order}).",
                _ANSI_AMBER,
            ))
        return None

    selected = []
    for mode in order:
        if mode in matched:
            item = dict(matched[mode])
            item["param_value"] = nice_labels[mode]
            item["label"] = nice_labels[mode]
            selected.append(item)

    net_short = "full" if network_type == "fully_connected" else "prox"
    out_png = os.path.join(results_dir, f"lab3_controller_comparison_{net_short}.png")
    EnvironmentVisualizer.plot_lab3_sensitivity_analysis(
        selected,
        param_name="Controller Type",
        save_path=out_png,
        stability_bound=None,
        show_plot=False,
    )
    return out_png


# ==============================================================================
# 4. Controlled Sensitivity Study Audit & Plotting (3-4+ Runs/Param, Max 2 Params)
# ==============================================================================
def _detect_varied_params(group_runs: Sequence[Dict[str, Any]], controller_mode: str, scenario: str) -> List[Tuple[str, List[float]]]:
    """Return `(param_name, sorted_distinct_values)` for every parameter that varies in `group_runs`."""
    candidate_keys = list(_PRIMARY_CONTROL_KEYS.get(controller_mode, ())) + [
        k for k in _ENV_META_KEYS.get(scenario, ()) if k not in _PRIMARY_CONTROL_KEYS.get(controller_mode, ())
    ]
    varied: List[Tuple[str, List[float]]] = []
    for key in candidate_keys:
        vals = sorted({r["param_map"][key] for r in group_runs if key in r["param_map"]})
        if len(vals) >= 2:
            varied.append((key, vals))
    # Sort by most distinct values first (primary keys win ties)
    varied.sort(key=lambda kv: (-len(kv[1]), candidate_keys.index(kv[0])))
    return varied


def _select_ofat_subset(group_runs: Sequence[Dict[str, Any]], target_param: str, controller_mode: str) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Pick the largest controlled one-factor-at-a-time (OFAT) subset where other
    primary control parameters stay constant, keeping the newest run per distinct
    value of `target_param`. Returns `(selected_runs, is_clean_ofat)`.
    """
    other_keys = [k for k in _PRIMARY_CONTROL_KEYS.get(controller_mode, ()) if k != target_param]
    buckets: Dict[Tuple[Any, ...], Dict[float, Dict[str, Any]]] = {}
    for r in group_runs:
        if target_param not in r["param_map"]:
            continue
        sig = tuple(r["param_map"].get(ok) for ok in other_keys)
        pval = r["param_map"][target_param]
        buckets.setdefault(sig, {})[pval] = r

    if not buckets:
        return [], False

    best_sig, best_map = max(buckets.items(), key=lambda kv: len(kv[1]))
    selected_ofat = [best_map[v] for v in sorted(best_map.keys())]

    all_distinct = {r["param_map"][target_param]: r for r in group_runs if target_param in r["param_map"]}
    is_clean = (len(buckets) == 1) or (len(selected_ofat) >= len(all_distinct))
    if len(selected_ofat) >= MIN_SENSITIVITY_RUNS:
        return selected_ofat, is_clean
    return selected_ofat, (len(buckets) == 1)


def _print_missing_run_commands(param: str, scenario: str, controller_mode: str, network_type: str, existing_vals: Sequence[float]) -> None:
    """Print ready-to-copy `ros2 launch` commands for students lacking sensitivity runs."""
    suggestions = _SUGGESTED_SWEEPS.get(param, [])
    missing = [v for v in suggestions if all(abs(v - ev) > 1e-4 for ev in existing_vals)]
    need_count = max(0, MIN_SENSITIVITY_RUNS - len(existing_vals))
    to_show = missing[:max(need_count + 1, 2)]

    if param in ("neighbor_radius", "max_neighbors", "num_leaders", "target_angle_deg"):
        flag = f"--{param.replace('_', '-')}"
        print("    Suggested commands to add missing runs:")
        for val in to_show:
            print(f"      python3 src/swarm_ros_bridge/sim_lab3_init.py --scenario {scenario} {flag} {val}")
            print(
                f"      ros2 launch swarm_ros_bridge sim_lab3.launch.py "
                f"network_type:={network_type} controller_mode:={controller_mode} "
                f"run_tag:={param}_{str(val).replace('.', 'p')} enable_live_viz:=false sim_rate_scale:=3.0"
            )
    else:
        print("    Suggested commands to add missing runs:")
        for val in to_show:
            g_str = json.dumps({param: val})
            tag = f"{param}_{str(val).replace('.', 'p')}"
            print(
                f"      ros2 launch swarm_ros_bridge sim_lab3.launch.py "
                f"network_type:={network_type} controller_mode:={controller_mode} "
                f"gains_json:='{g_str}' run_tag:={tag} enable_live_viz:=false sim_rate_scale:=3.0"
            )


def run_sensitivity_audit_and_plots(
    runs: Sequence[Dict[str, Any]],
    results_dir: str = "results",
    scenario_filter: Optional[str] = None,
    controller_filter: Optional[str] = None,
    network_filter: Optional[str] = None,
    requested_params: Optional[Sequence[str]] = None,
    enforce_strict_mode: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Dict[str, Any]]]:
    """
    Validate sensitivity-study requirements (3-4+ distinct values per parameter,
    maximum 2 swept parameters per study), print clear green/amber/red feedback,
    and generate 2x2 sensitivity figures for every parameter with enough data.
    """
    saved: List[Tuple[str, str]] = []
    audit_log: List[Dict[str, Any]] = []

    if requested_params and len(requested_params) > MAX_SENSITIVITY_PARAMS:
        msg = (
            f"[ERROR] You requested {len(requested_params)} parameters ({list(requested_params)}), "
            f"but Lab 3 allows a MAXIMUM of {MAX_SENSITIVITY_PARAMS} parameters per sensitivity study! "
            f"Re-run with e.g. `--params {requested_params[0]},{requested_params[1]}`."
        )
        print(_color("\n" + msg + "\n", _ANSI_RED_BOLD))
        if enforce_strict_mode:
            sys.exit(1)
        requested_params = list(requested_params)[:MAX_SENSITIVITY_PARAMS]

    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in runs:
        if scenario_filter and r["scenario"] != scenario_filter:
            continue
        if controller_filter and r["controller_name"] != controller_filter:
            continue
        if network_filter and r["network_type"] != network_filter:
            continue
        key = (r["scenario"], r["controller_name"], r["network_type"])
        groups.setdefault(key, []).append(r)

    print("\n" + "=" * 78)
    print("  LAB 3 SENSITIVITY STUDY DATA CHECK")
    print(f"  Policy: {MIN_SENSITIVITY_RUNS}-{RECOMMENDED_SENSITIVITY_RUNS}+ distinct values per parameter | Max {MAX_SENSITIVITY_PARAMS} parameters per study")
    print("=" * 78)

    if not groups:
        print(_color("  [INSUFFICIENT DATA] No recorded runs match the selected filters.", _ANSI_RED_BOLD))
        print("=" * 78)
        return saved, audit_log

    for (scen, ctrl, net), grp in sorted(groups.items()):
        net_short = "full" if net == "fully_connected" else "prox"
        print(f"\n  Group: scenario={scen} | controller={ctrl} | network={net}  ({len(grp)} run(s))")

        if requested_params:
            params_to_check = list(requested_params)
        else:
            varied = _detect_varied_params(grp, ctrl, scen)
            if not varied:
                default_p = "k_cohesion" if ctrl == "flocking" else ("epsilon" if ctrl == "first_order" else "k")
                existing_vals = sorted({r["param_map"][default_p] for r in grp if default_p in r["param_map"]})
                print(_color(
                    f"    [INSUFFICIENT DATA] No varied parameters detected yet (only {len(existing_vals)} value(s) "
                    f"for '{default_p}': {existing_vals}). Need at least {MIN_SENSITIVITY_RUNS}-{RECOMMENDED_SENSITIVITY_RUNS} distinct values.",
                    _ANSI_AMBER_BOLD,
                ))
                _print_missing_run_commands(default_p, scen, ctrl, net, existing_vals)
                audit_log.append({
                    "group": (scen, ctrl, net), "param": default_p,
                    "count": len(existing_vals), "status": "insufficient",
                })
                continue

            if len(varied) > MAX_SENSITIVITY_PARAMS:
                all_names = [kv[0] for kv in varied]
                print(_color(
                    f"    [NOTE] Detected {len(varied)} varied parameters ({all_names}). "
                    f"Lab 3 limits each sensitivity study to MAX {MAX_SENSITIVITY_PARAMS} parameters — "
                    f"evaluating the top {MAX_SENSITIVITY_PARAMS}: {all_names[:MAX_SENSITIVITY_PARAMS]} "
                    f"(use `--params p1,p2` to select a specific pair).",
                    _ANSI_AMBER_BOLD,
                ))
            params_to_check = [kv[0] for kv in varied[:MAX_SENSITIVITY_PARAMS]]

        for param in params_to_check:
            ofat_runs, is_clean_ofat = _select_ofat_subset(grp, param, ctrl)
            vals = [r["param_map"][param] for r in ofat_runs]
            n_vals = len(vals)

            if n_vals < MIN_SENSITIVITY_RUNS:
                print(_color(
                    f"    ✗ Parameter '{param}': INSUFFICIENT DATA — found {n_vals} controlled value(s) {vals}; "
                    f"need at least {MIN_SENSITIVITY_RUNS} (recommended {RECOMMENDED_SENSITIVITY_RUNS}).",
                    _ANSI_RED_BOLD,
                ))
                if not is_clean_ofat:
                    print(_color(
                        "      (Tip: Some runs changed other gains at the same time; hold all other gains constant for OFAT sensitivity!)",
                        _ANSI_AMBER,
                    ))
                _print_missing_run_commands(param, scen, ctrl, net, vals)
                audit_log.append({
                    "group": (scen, ctrl, net), "param": param,
                    "count": n_vals, "values": vals, "status": "insufficient",
                })
                continue

            status_tag = "COMPLETE" if n_vals >= RECOMMENDED_SENSITIVITY_RUNS else "MINIMUM MET (1 more recommended)"
            print(_color(
                f"    ✓ Parameter '{param}': SUFFICIENT DATA ({status_tag}) — {n_vals} distinct value(s): {vals}",
                _ANSI_GREEN_BOLD,
            ))
            if not is_clean_ofat:
                print(_color(
                    "      (Note: Multiple baseline gain sets detected; plotted the largest controlled OFAT subset.)",
                    _ANSI_AMBER,
                ))
            seeds = {r["seed"] for r in ofat_runs}
            if len(seeds) > 1:
                print(_color(
                    f"      (Warning: Runs use mixed random seeds {sorted(s for s in seeds if s is not None)}; keep seed constant for fair comparison.)",
                    _ANSI_AMBER,
                ))

            plot_runs = []
            for r in ofat_runs:
                pv = r["param_map"][param]
                item = dict(r)
                item["param_value"] = pv
                tag_suffix = " (k>=k_max)" if (param == "k" and r["stability_warning"]) else ""
                item["label"] = f"{param} = {pv:g}{tag_suffix}"
                plot_runs.append(item)

            stab_bound = None
            if param == "k" and ctrl in ("viscoelastic", "undamped"):
                stab_bound = ofat_runs[0].get("k_max")

            nice_name = _PARAM_DISPLAY_NAMES.get(param, param)
            out_png = os.path.join(
                results_dir, f"lab3_sensitivity_{scen}_{ctrl}_{net_short}_{param}.png"
            )
            EnvironmentVisualizer.plot_lab3_sensitivity_analysis(
                plot_runs,
                param_name=nice_name,
                save_path=out_png,
                stability_bound=stab_bound,
                show_plot=False,
            )
            saved.append((f"Sensitivity ({param}, {net_short})", out_png))
            audit_log.append({
                "group": (scen, ctrl, net), "param": param,
                "count": n_vals, "values": vals, "status": "ok", "png": out_png,
            })

    print("=" * 78)
    return saved, audit_log


# ==============================================================================
# 5. CLI Entry Point
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lab 3 Flocking & Formation Offline Replay, Performance Graphs & Sensitivity Analyser"
    )
    parser.add_argument(
        "--results-dir", default="results",
        help="Folder containing Lab 3 `.npz` archives and where all outputs are saved (default: results).",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "summary", "topology", "controllers", "sensitivity", "gif"],
        default="all",
        help="Analysis mode to execute (default: all).",
    )
    parser.add_argument(
        "--scenario", choices=["flocking", "leader_follower"], default=None,
        help="Optional filter: 'flocking' or 'leader_follower'.",
    )
    parser.add_argument(
        "--controller", choices=["flocking", "first_order", "undamped", "viscoelastic"], default=None,
        help="Optional filter: controller mode.",
    )
    parser.add_argument(
        "--network", choices=["proximity_conditioned", "fully_connected"], default=None,
        help="Optional filter: network topology.",
    )
    parser.add_argument(
        "--params", default="",
        help="Comma-separated parameter(s) to check for sensitivity (max 2, e.g. 'k,c' or 'k_cohesion').",
    )
    parser.add_argument(
        "--run-tag", default="",
        help="Select a specific run matching this tag substring (used by --mode gif).",
    )
    parser.add_argument(
        "--all-gifs", action="store_true",
        help="Export animated GIFs for ALL recorded runs in --mode all (otherwise smart subset when >6 runs).",
    )
    parser.add_argument(
        "--stride", type=int, default=6,
        help="Frame stride when exporting animated GIFs (default: 6).",
    )
    parser.add_argument(
        "--fps", type=float, default=10.0,
        help="Playback FPS for exported animated GIFs (default: 10.0).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    results_dir = args.results_dir
    runs = load_all_runs(results_dir)
    saved_outputs: List[Tuple[str, str]] = []

    if runs:
        os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "lab3_metrics_summary.csv") if runs else None
    saved_csv = print_run_summary_table(runs, csv_path=csv_path)
    if saved_csv:
        saved_outputs.append(("Metrics Summary CSV", saved_csv))

    if not runs or args.mode == "summary":
        _print_saved_files(saved_outputs, results_dir)
        return

    req_params = [p.strip() for p in args.params.split(",") if p.strip()] if args.params else None

    if args.mode == "topology":
        pairs = sorted({(r["scenario"], r["controller_name"]) for r in runs})
        for scen, ctrl in pairs:
            if args.scenario and scen != args.scenario:
                continue
            if args.controller and ctrl != args.controller:
                continue
            out = run_topology_comparison(runs, scen, ctrl, results_dir=results_dir, verbose=True)
            if out:
                saved_outputs.append((f"Topology ({scen}/{ctrl})", out))
        _print_saved_files(saved_outputs, results_dir)
        return

    if args.mode == "controllers":
        nets = [args.network] if args.network else sorted({r["network_type"] for r in runs if r["scenario"] == "leader_follower"})
        for net in nets:
            out = run_controller_comparison(runs, network_type=net, results_dir=results_dir, verbose=True)
            if out:
                saved_outputs.append((f"Controllers ({net})", out))
        _print_saved_files(saved_outputs, results_dir)
        return

    if args.mode == "sensitivity":
        sens_saved, _ = run_sensitivity_audit_and_plots(
            runs,
            results_dir=results_dir,
            scenario_filter=args.scenario,
            controller_filter=args.controller,
            network_filter=args.network,
            requested_params=req_params,
            enforce_strict_mode=True,
        )
        saved_outputs.extend(sens_saved)
        _print_saved_files(saved_outputs, results_dir)
        return

    if args.mode == "gif":
        candidates = list(runs)
        if args.scenario:
            candidates = [r for r in candidates if r["scenario"] == args.scenario]
        if args.controller:
            candidates = [r for r in candidates if r["controller_name"] == args.controller]
        if args.network:
            candidates = [r for r in candidates if r["network_type"] == args.network]
        if args.run_tag:
            candidates = [r for r in candidates if args.run_tag in r["run_tag"] or args.run_tag in r["run_id"]]
        if not candidates:
            print(_color("[ERROR] No Lab 3 archive matched your filter criteria.", _ANSI_RED_BOLD))
            sys.exit(1)
        target = candidates[-1]
        saved_outputs.extend(
            replay_single_run(
                target, results_dir=results_dir,
                export_report=True, export_gif=True,
                stride=args.stride, fps=args.fps,
            )
        )
        _print_saved_files(saved_outputs, results_dir)
        return

    # Default `--mode all`: Full Lab 3 Report Bundle inside `results/`
    for r in runs:
        saved_outputs.extend(
            replay_single_run(
                r, results_dir=results_dir,
                export_report=True, export_gif=False,
                stride=args.stride, fps=args.fps,
            )
        )

    scen_ctrl_pairs = sorted({(r["scenario"], r["controller_name"]) for r in runs})
    for scen, ctrl in scen_ctrl_pairs:
        out = run_topology_comparison(runs, scen, ctrl, results_dir=results_dir, verbose=False)
        if out:
            saved_outputs.append((f"Topology ({scen}/{ctrl})", out))

    lf_nets = sorted({r["network_type"] for r in runs if r["scenario"] == "leader_follower"})
    for net in lf_nets:
        out = run_controller_comparison(runs, network_type=net, results_dir=results_dir, verbose=False)
        if out:
            saved_outputs.append((f"Controllers ({net})", out))

    sens_saved, _ = run_sensitivity_audit_and_plots(
        runs,
        results_dir=results_dir,
        scenario_filter=args.scenario,
        controller_filter=args.controller,
        network_filter=args.network,
        requested_params=req_params,
        enforce_strict_mode=False,
    )
    saved_outputs.extend(sens_saved)

    if args.all_gifs or len(runs) <= 6:
        gif_runs = list(runs)
    else:
        latest_per_group: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for r in runs:
            latest_per_group[(r["scenario"], r["controller_name"], r["network_type"])] = r
        gif_runs = list(latest_per_group.values())
        print(_color(
            f"\n[INFO] Exporting representative GIFs for {len(gif_runs)} unique (scenario, controller, network) group(s). "
            "Pass `--all-gifs` to animate every sweep run.",
            _ANSI_GREEN,
        ))

    for gr in gif_runs:
        saved_outputs.extend(
            replay_single_run(
                gr, results_dir=results_dir,
                export_report=False, export_gif=True,
                stride=args.stride, fps=args.fps,
            )
        )

    _print_saved_files(saved_outputs, results_dir)


if __name__ == "__main__":
    main()
