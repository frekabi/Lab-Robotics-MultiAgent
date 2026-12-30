#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab4_replay.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/sim_lab4_replay.py
Description:        Offline Replay, Performance Reporting, Algorithm Comparison,
                    and Controlled Sensitivity Analysis Tool for Lab 4: Swarm
                    Aggregation & Obstacle Avoidance (COMP4241, Durham University).

                    Reads structured `.npz` archives produced by `sim_node_lab4`
                    under `<swarm_ws>/results/` (`allow_pickle=False`) and exports
                    high-DPI PNG reports, animated replay GIFs, and CSV tables
                    directly into `<swarm_ws>/results/`:

                      1. Inspect / Replay a single run:
                           - 2x3 Lab 4 Performance Report PNG
                           - Offline 2-panel Animated Replay GIF
                           - Per-timestep metrics CSV
                      2. Algorithm Comparison (Coursework Tasks 2-3 & Lecture 7):
                           - Side-by-side Artificial Potential Fields (APF) vs.
                             Density-Based BEECLUST vs. Cue-Modulated BEECLUST
                             on identical initial arena conditions
                      3. Controlled Sensitivity Studies (Lecture 7 Slides 21-22
                         & Coursework APF/BEECLUST Tuning):
                           - Sweeps one parameter at a time (minimum 3 distinct
                             values recommended; supports up to 2 parameter
                             studies per report):
                               * Lecture 7 Cue-BEECLUST: `tau_max`, `num_agents`,
                                 `n` (Hill exponent), `K`, `stop_threshold`
                               * Coursework APF: `k_att`, `k_rep`, `rep_dist`,
                                 `k_obs`, `k_wall`, `wall_type`, `obs_shape`, `obs_size`
                               * Coursework Density-BEECLUST: `stop_threshold`,
                                 `base_stop_time`, `density_multiplier`
                      4. Ready-to-copy sweep command generator (`--suggest-sweeps`)
                         with ASCII quotes for safe copy-pasting into Bash.

                    Quick Usage (from `/workspace/swarm_ws`):
                      # Interactive menu (lists runs and guides you step by step)
                      ros2 run swarm_ros_bridge sim_lab4_replay

                      # List all Lab 4 runs in results/
                      ros2 run swarm_ros_bridge sim_lab4_replay --list

                      # Replay latest run (exports 2x3 PNG + GIF + CSV)
                      ros2 run swarm_ros_bridge sim_lab4_replay --replay latest --gif --csv

                      # Compare APF vs Density-BEECLUST vs Cue-BEECLUST
                      ros2 run swarm_ros_bridge sim_lab4_replay --compare 1 2 3

                      # Controlled sensitivity sweep (e.g. tau_max across 4 runs)
                      ros2 run swarm_ros_bridge sim_lab4_replay \
                        --sensitivity tau_max --runs 1 2 3 4

                      # Print ready-to-run Lecture 7 & APF sweep bash commands
                      ros2 run swarm_ros_bridge sim_lab4_replay --suggest-sweeps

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
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .visualizer import EnvironmentVisualizer
except ImportError:
    from swarm_ros_bridge.visualizer import EnvironmentVisualizer


# ANSI terminal styling
_ANSI_GREEN_BOLD = "\033[1;32m"
_ANSI_GREEN      = "\033[0;32m"
_ANSI_CYAN_BOLD  = "\033[1;36m"
_ANSI_AMBER_BOLD = "\033[1;33m"
_ANSI_RED_BOLD   = "\033[1;31m"
_ANSI_RESET      = "\033[0m"

# Pretty display labels for sensitivity parameters
_PARAM_DISPLAY = {
    "tau_max":            "Max Waiting Time tau_max (s)",
    "K":                  "Half-Saturation Threshold K",
    "n":                  "Hill Contrast Exponent n",
    "num_agents":         "Swarm Size N",
    "k_att":              "APF Attraction Gain k_att",
    "k_rep":              "APF Peer Repulsion Gain k_rep",
    "rep_dist":           "APF Repulsion Threshold rep_dist (m)",
    "k_obs":              "Obstacle Repulsion Gain k_obs",
    "obs_margin":         "Obstacle Influence Margin (m)",
    "k_wall":             "Wall Repulsion Gain k_wall",
    "wall_margin":        "Wall Influence Margin (m)",
    "stop_threshold":     "BEECLUST Detection Radius stop_threshold (m)",
    "base_stop_time":     "BEECLUST Base Stop Time (s)",
    "density_multiplier": "BEECLUST Density Multiplier (s/peer)",
    "t_clear":            "BEECLUST Clearance Cooldown t_clear (s)",
    "cruise_speed":       "BEECLUST Cruise Speed (m/s)",
    "max_speed":          "APF Max Speed (m/s)",
    "wall_type":          "Arena Wall Layout",
    "obs_shape":          "Obstacle Shape",
    "obs_size":           "Obstacle Size (m)",
    "algorithm_mode":     "Aggregation Algorithm",
    "subscribe_mode":     "ROS 2 Subscription Wiring",
}

_PARAM_ALIASES = {
    "N":               "num_agents",
    "swarm_size":      "num_agents",
    "tau":             "tau_max",
    "hill_n":          "n",
    "k_half":          "K",
    "obstacle_radius": "obs_size",
    "obstacle_shape":  "obs_shape",
    "algo":            "algorithm_mode",
    "algorithm":       "algorithm_mode",
}


def _color(text: str, code: str) -> str:
    if "NO_COLOR" in os.environ:
        return text
    return f"{code}{text}{_ANSI_RESET}"


def _default_workspace_root() -> Path:
    """Resolve `<swarm_ws>/` whether run from workspace root or elsewhere."""
    cwd = Path.cwd().resolve()
    if (cwd / "src" / "swarm_ros_bridge").is_dir():
        return cwd
    here = Path(__file__).resolve().parent
    if here.parent.parent.name == "src":
        return here.parent.parent.parent
    return cwd


def _sanitize_name(raw: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in str(raw).strip())
    return cleaned.strip("_") or "lab4"


def _print_saved_files(saved_items: Sequence[Tuple[str, str]]) -> None:
    if not saved_items:
        return
    bar = "-" * 74
    print("\n" + _color(bar, _ANSI_GREEN_BOLD))
    print(_color("  SAVED LAB 4 ANALYSIS FILE(S) — Open from your swarm_ws/results/ folder:", _ANSI_GREEN_BOLD))
    for label, path in saved_items:
        rel_path = os.path.relpath(path, os.getcwd())
        abs_path = os.path.abspath(path)
        print(_color(f"    ✓ {label:24s}: {rel_path}", _ANSI_GREEN_BOLD))
        if abs_path != rel_path:
            print(_color(f"      {'':24s}  (Full path: {abs_path})", _ANSI_GREEN))
    print(_color(bar, _ANSI_GREEN_BOLD) + "\n")


# =============================================================================
# Archive Discovery & Loading
# =============================================================================
def load_lab4_archive(npz_path: str | Path) -> Dict[str, Any]:
    """Load a Lab 4 `.npz` archive (`allow_pickle=False`) and validate its schema."""
    p = Path(npz_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Archive not found: {p}")

    with np.load(p, allow_pickle=False) as data:
        if "meta_json" not in data.files or "dispersion_hist" not in data.files:
            raise ValueError(f"'{p.name}' is not a Lab 4 aggregation archive.")
        meta = json.loads(str(data["meta_json"]))
        if "algorithm_mode" not in meta:
            raise ValueError(f"'{p.name}' metadata is missing 'algorithm_mode' (not a Lab 4 archive).")
        arrays = {k: data[k].copy() for k in data.files if k != "meta_json"}

    return {
        "path":   str(p),
        "run_id": str(meta.get("run_id", p.stem)),
        "meta":   meta,
        "arrays": arrays,
    }


def discover_lab4_runs(results_dir: Path) -> List[Dict[str, Any]]:
    """Scan `results_dir` for valid Lab 4 `.npz` archives sorted oldest -> newest."""
    if not results_dir.is_dir():
        return []
    candidates = sorted(results_dir.glob("*.npz"), key=lambda x: (x.stat().st_mtime, x.name))
    runs: List[Dict[str, Any]] = []
    for path in candidates:
        try:
            rec = load_lab4_archive(path)
            runs.append(rec)
        except Exception:
            # Skip archives belonging to Labs 1, 2, 3, or 5 in the shared results/ folder
            continue
    return runs


def resolve_run_selector(selector: str, runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Resolve a 1-based index, `latest`, filepath, exact run_tag, or run_id substring."""
    sel = str(selector).strip()
    if not sel:
        raise ValueError("Empty run selector.")

    if sel.lower() == "latest":
        if not runs:
            raise FileNotFoundError("No Lab 4 `.npz` runs found in results/.")
        return runs[-1]

    # Direct file path
    cand_path = Path(sel)
    if cand_path.is_file():
        return load_lab4_archive(cand_path)

    # 1-based table index
    if sel.isdigit():
        idx = int(sel)
        if 1 <= idx <= len(runs):
            return runs[idx - 1]
        raise IndexError(f"Run index #{idx} out of range (1..{len(runs)}).")

    # 1. Exact run_id or filename stem match
    exact_id = [r for r in runs if sel == r["run_id"] or sel == Path(r["path"]).stem]
    if len(exact_id) == 1:
        return exact_id[0]

    # 2. Exact run_tag match (prevents 'bc_dens' colliding with 'bc_dens_tuned')
    exact_tag = [r for r in runs if sel == str(r["meta"].get("run_tag", "")).strip()]
    if len(exact_tag) == 1:
        return exact_tag[0]
    if len(exact_tag) > 1:
        chosen = exact_tag[-1]
        print(_color(
            f"  [Note] {len(exact_tag)} runs share tag '{sel}'; using latest: {chosen['run_id']} "
            "(pass a 1-based # index from --list to pick an older run).",
            _ANSI_AMBER_BOLD,
        ))
        return chosen

    # 3. Fallback substring match against run_id / filename
    matches = [
        (i, r)
        for i, r in enumerate(runs, start=1)
        if sel in r["run_id"] or sel in Path(r["path"]).name
    ]
    if len(matches) == 1:
        return matches[0][1]
    if len(matches) > 1:
        names = ", ".join(f"#{i}: {r['run_id']}" for i, r in matches[-5:])
        raise ValueError(
            f"Selector '{sel}' matched multiple runs: {names}. "
            "Use a 1-based # index from `--list` or an exact run_tag / run_id."
        )

    raise FileNotFoundError(f"Could not match run selector '{sel}' to any Lab 4 archive.")


def extract_param_value(run: Dict[str, Any], param_name: str) -> Any:
    """Extract a canonical parameter value from a loaded Lab 4 run's metadata."""
    canon = _PARAM_ALIASES.get(param_name, param_name)
    meta = run["meta"]
    cp = meta.get("control_params", {})
    kp = meta.get("kinematics_params", {})

    if canon in cp:
        return cp[canon]
    if canon in kp:
        return kp[canon]
    if canon == "num_agents":
        return int(meta.get("num_agents", 0))
    if canon == "obs_size":
        return float(meta.get("obstacle_radius", 0.0))
    if canon == "obs_shape":
        return str(meta.get("obstacle_shape", "none"))
    if canon == "wall_type":
        return str(meta.get("wall_type", "none"))
    if canon == "algorithm_mode":
        return str(meta.get("algorithm_mode", ""))
    if canon == "subscribe_mode":
        return str(meta.get("subscribe_mode", ""))
    if canon in meta:
        return meta[canon]

    raise KeyError(
        f"Parameter '{param_name}' (canonical: '{canon}') not found in run '{run['run_id']}'. "
        f"Available control_params: {sorted(cp.keys())}, kinematics: {sorted(kp.keys())}."
    )


# =============================================================================
# Console Tables & CSV Exporters
# =============================================================================
def print_runs_table(runs: Sequence[Dict[str, Any]]) -> None:
    """Print a clean, readable summary table of all discovered Lab 4 runs."""
    if not runs:
        print(_color("\n[No Lab 4 runs found in results/]", _ANSI_AMBER_BOLD))
        print("Run `python3 src/swarm_ros_bridge/sim_lab4_init.py` and `ros2 launch swarm_ros_bridge sim_lab4.launch.py` first.\n")
        return

    print("\n" + "=" * 116)
    print(f"  DISCOVERED LAB 4 RUNS ({len(runs)} archive(s) in results/)")
    print("=" * 116)
    hdr = (
        f"  {'#':>2s}  {'Run ID':40s}  {'Algo':9s}  {'N':>2s}  {'Subs':5s}  "
        f"{'D0->DT (m)':11s}  {'Clust%':>6s}  {'G% / L%':9s}  {'MinSep':>6s}"
    )
    print(hdr)
    print("-" * 116)
    for idx, r in enumerate(runs, start=1):
        m = r["meta"]
        k = m.get("summary_kpis", {})
        algo_short = {
            "potential_field":  "APF",
            "beeclust_density": "BC-Dens",
            "beeclust_cue":     "BC-Cue",
        }.get(m.get("algorithm_mode", ""), str(m.get("algorithm_mode", ""))[:9])
        sub_short = "local" if m.get("subscribe_mode") == "local_sensor" else "all"
        d0 = k.get("initial_dispersion_m", 0.0)
        dt_end = k.get("final_dispersion_m", 0.0)
        lc = 100.0 * float(k.get("final_largest_cluster", 0.0))
        if m.get("cue_enabled", False) and k.get("final_global_frac") is not None:
            gl = f"{100.0*k['final_global_frac']:3.0f}%/{100.0*k['final_local_frac']:2.0f}%"
        else:
            gl = "   n/a   "
        dmin = k.get("min_inter_agent_dist_m", 0.0)
        rid = r["run_id"]
        if len(rid) > 40:
            rid = rid[:37] + "..."
        print(
            f"  {idx:2d}  {rid:40s}  {algo_short:9s}  {int(m.get('num_agents', 0)):2d}  {sub_short:5s}  "
            f"{d0:4.2f}->{dt_end:4.2f}  {lc:5.0f}%  {gl:9s}  {dmin:5.2f}m"
        )
    print("=" * 116 + "\n")


def export_timeseries_csv(run: Dict[str, Any], csv_path: Path) -> str:
    """Export per-timestep Lab 4 metrics to CSV for student spreadsheet/LaTeX tables."""
    arr = run["arrays"]
    t = arr["t_data"]
    n_steps = len(t)
    has_obs = len(arr.get("obs_clearance_hist", [])) == n_steps
    has_cue = len(arr.get("global_frac_hist", [])) == n_steps

    cols = [
        "time_s", "dispersion_m", "mean_pairwise_dist_m", "min_inter_agent_dist_m",
        "cluster_count", "largest_cluster_frac", "stopped_frac", "mean_speed_mps",
    ]
    if has_obs:
        cols.append("min_obs_clearance_m")
    if has_cue:
        cols.extend(["global_peak_frac", "local_peak_frac", "selectivity"])

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sp = arr["speed_hist"]
    mean_sp = np.mean(sp, axis=1) if (sp.ndim == 2 and len(sp) == n_steps) else np.zeros(n_steps)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols)
        for i in range(n_steps):
            row = [
                f"{float(t[i]):.3f}",
                f"{float(arr['dispersion_hist'][i]):.4f}",
                f"{float(arr['mean_dist_hist'][i]):.4f}",
                f"{float(arr['min_dist_hist'][i]):.4f}",
                int(arr["cluster_count_hist"][i]),
                f"{float(arr['largest_cluster_hist'][i]):.4f}",
                f"{float(arr['stopped_frac_hist'][i]):.4f}",
                f"{float(mean_sp[i]):.4f}",
            ]
            if has_obs:
                row.append(f"{float(arr['obs_clearance_hist'][i]):.4f}")
            if has_cue:
                row.extend([
                    f"{float(arr['global_frac_hist'][i]):.4f}",
                    f"{float(arr['local_frac_hist'][i]):.4f}",
                    f"{float(arr['selectivity_hist'][i]):.4f}",
                ])
            writer.writerow(row)
    return str(csv_path)


def export_summary_csv(runs: Sequence[Dict[str, Any]], csv_path: Path, extra_col_name: str = "", extra_vals: Optional[Sequence[Any]] = None) -> str:
    """Export a multi-run comparison or sensitivity KPI summary table to CSV."""
    cols = [
        "run_id", "scenario_type", "algorithm_mode", "subscribe_mode",
        "num_agents", "wall_type", "obstacle_shape", "seed",
    ]
    if extra_col_name:
        cols.append(extra_col_name)
    cols.extend([
        "duration_s", "initial_dispersion_m", "final_dispersion_m", "dispersion_reduction_pct",
        "final_mean_dist_m", "min_inter_agent_dist_m", "collision_steps", "min_obs_clearance_m",
        "final_cluster_count", "final_largest_cluster", "final_stopped_frac",
        "final_global_frac", "mean_global_frac_last20", "final_local_frac",
        "final_selectivity", "t50_sec",
    ])

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols)
        for idx, r in enumerate(runs):
            m = r["meta"]
            k = m.get("summary_kpis", {})
            row = [
                r["run_id"],
                m.get("scenario_type", ""),
                m.get("algorithm_mode", ""),
                m.get("subscribe_mode", ""),
                m.get("num_agents", ""),
                m.get("wall_type", ""),
                m.get("obstacle_shape", ""),
                m.get("seed", ""),
            ]
            if extra_col_name:
                row.append(extra_vals[idx] if extra_vals is not None else "")
            row.extend([
                k.get("duration_s", ""),
                k.get("initial_dispersion_m", ""),
                k.get("final_dispersion_m", ""),
                k.get("dispersion_reduction_pct", ""),
                k.get("final_mean_dist_m", ""),
                k.get("min_inter_agent_dist_m", ""),
                k.get("collision_steps", ""),
                k.get("min_obs_clearance_m", ""),
                k.get("final_cluster_count", ""),
                k.get("final_largest_cluster", ""),
                k.get("final_stopped_frac", ""),
                k.get("final_global_frac", ""),
                k.get("mean_global_frac_last20", ""),
                k.get("final_local_frac", ""),
                k.get("final_selectivity", ""),
                k.get("t50_sec", ""),
            ])
            writer.writerow(row)
    return str(csv_path)


# =============================================================================
# Core Actions: Replay, Algorithm Comparison, Sensitivity Analysis
# =============================================================================
def _build_visualizer_for_run(run: Dict[str, Any]) -> EnvironmentVisualizer:
    m = run["meta"]
    t_arr = run["arrays"]["t_data"]
    max_t = float(t_arr[-1]) if len(t_arr) > 0 else float(m.get("time_steps", 600)) * float(m.get("dt", 0.1))
    vis = EnvironmentVisualizer(
        env_size_x=float(m.get("env_size_x", 18.0)),
        env_size_y=float(m.get("env_size_y", 18.0)),
        num_agents=int(m.get("num_agents", 15)),
        lab4_mode=True,
        enable_live=False,
    )
    cp = dict(m.get("control_params", {}))
    if m.get("algorithm_mode") == "potential_field" and "obs_margin" in cp:
        cp.setdefault("safe_margin", float(cp["obs_margin"]))
    vis.configure_lab4_aggregation(
        scenario=str(m.get("scenario_type", "obstacle_aggregation")),
        algorithm_name=str(m.get("algorithm_mode", "potential_field")),
        wall_type=str(m.get("wall_type", "none")),
        has_obstacle=bool(m.get("has_obstacle", False)),
        obstacle_pos=m.get("obstacle_pos", [9.0, 9.0]),
        obstacle_radius=float(m.get("obstacle_radius", 0.0)),
        obstacle_shape=str(m.get("obstacle_shape", "none")),
        cue_field=m.get("cue_field", {"enabled": False}),
        max_time=max_t,
        control_params=cp,
        enable_live=False,
    )
    return vis


def run_single_replay(
    run: Dict[str, Any],
    out_dir: Path,
    make_gif: bool = False,
    make_csv: bool = False,
    gif_stride: int = 8,
    gif_fps: float = 10.0,
    show_plot: bool = False,
) -> List[Tuple[str, str]]:
    """Regenerate 2x3 PNG report (and optional GIF/CSV) for a single archived Lab 4 run."""
    m = run["meta"]
    k = m.get("summary_kpis", {})
    arr = run["arrays"]
    rid = run["run_id"]
    vis = _build_visualizer_for_run(run)

    oc = arr["obs_clearance_hist"] if len(arr.get("obs_clearance_hist", [])) == len(arr["t_data"]) else None
    gf = arr["global_frac_hist"] if len(arr.get("global_frac_hist", [])) == len(arr["t_data"]) else None
    lf = arr["local_frac_hist"] if len(arr.get("local_frac_hist", [])) == len(arr["t_data"]) else None
    sel = arr["selectivity_hist"] if len(arr.get("selectivity_hist", [])) == len(arr["t_data"]) else None

    saved: List[Tuple[str, str]] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    rep_path = out_dir / f"{rid}_report.png"
    vis.plot_lab4_aggregation_metrics(
        t_data=arr["t_data"],
        state_history=arr["state_history"],
        dispersion_hist=arr["dispersion_hist"],
        mean_dist_hist=arr["mean_dist_hist"],
        min_dist_hist=arr["min_dist_hist"],
        cluster_count_hist=arr["cluster_count_hist"],
        largest_cluster_hist=arr["largest_cluster_hist"],
        stopped_frac_hist=arr["stopped_frac_hist"],
        fsm_state_hist=arr["fsm_state_hist"],
        speed_hist=arr["speed_hist"],
        obs_clearance_hist=oc,
        global_frac_hist=gf,
        local_frac_hist=lf,
        selectivity_hist=sel,
        t50_sec=k.get("t50_sec"),
        save_path=str(rep_path),
        show_plot=show_plot,
    )
    saved.append(("2x3 Performance Report", str(rep_path)))

    if make_gif:
        gif_path = out_dir / f"{rid}_replay.gif"
        vis.export_lab4_gif(
            t_data=arr["t_data"],
            state_history=arr["state_history"],
            dispersion_hist=arr["dispersion_hist"],
            mean_dist_hist=arr["mean_dist_hist"],
            fsm_state_hist=arr["fsm_state_hist"],
            global_frac_hist=gf,
            local_frac_hist=lf,
            selectivity_hist=sel,
            cluster_count_hist=arr["cluster_count_hist"],
            stopped_frac_hist=arr["stopped_frac_hist"],
            gif_path=str(gif_path),
            stride=max(1, int(gif_stride)),
            fps=max(1.0, float(gif_fps)),
        )
        saved.append(("Animated Replay GIF", str(gif_path)))

    if make_csv:
        csv_path = out_dir / f"{rid}_timeseries.csv"
        export_timeseries_csv(run, csv_path)
        saved.append(("Time-Series CSV", str(csv_path)))

    # Print detailed run summary
    print("\n" + "=" * 74)
    print(f"  LAB 4 REPLAY SUMMARY — {rid}")
    print("=" * 74)
    print(f"  Scenario / Algo : {m.get('scenario_type')}  |  {m.get('algorithm_mode')}  |  subs={m.get('subscribe_mode')}")
    print(f"  Arena / Seed    : N={m.get('num_agents')}, wall={m.get('wall_type')}, obs={m.get('obstacle_shape')}, seed={m.get('seed')}")
    print(f"  Control Params  : {m.get('control_params', {})}")
    print(f"  Cohesion D(t)   : {k.get('initial_dispersion_m', 0):.2f} -> {k.get('final_dispersion_m', 0):.2f} m ({k.get('dispersion_reduction_pct', 0):+.1f}%)")
    print(f"  Clusters / Wait : largest={100.0*float(k.get('final_largest_cluster', 0)):.0f}%  |  clusters={k.get('final_cluster_count', 0)}  |  wait/stop={100.0*float(k.get('final_stopped_frac', 0)):.0f}%")
    if m.get("cue_enabled", False) and k.get("final_global_frac") is not None:
        print(
            f"  Cue Selectivity : Global={100.0*k['final_global_frac']:.0f}% (tail20={100.0*k['mean_global_frac_last20']:.0f}%)  |  "
            f"Local={100.0*k['final_local_frac']:.0f}%  |  S={100.0*k['final_selectivity']:+.0f}%  |  T_50={k.get('t50_sec')} s"
        )
    print(f"  Safety          : min_sep={k.get('min_inter_agent_dist_m', 0):.2f} m  |  collisions={k.get('collision_steps', 0)}  |  min_obs_clr={k.get('min_obs_clearance_m')}")
    print("=" * 74)
    _print_saved_files(saved)
    return saved


def run_algorithm_comparison(
    runs: Sequence[Dict[str, Any]],
    out_dir: Path,
    tag: str = "",
    show_plot: bool = False,
) -> List[Tuple[str, str]]:
    """Compare 2+ Lab 4 runs (e.g. APF vs. Density-BEECLUST vs. Cue-BEECLUST)."""
    if len(runs) < 2:
        raise ValueError("Algorithm comparison requires at least 2 runs.")

    # Warn if initial conditions (N, wall, seed) do not match for fair comparison
    seeds = {r["meta"].get("seed") for r in runs}
    ns = {r["meta"].get("num_agents") for r in runs}
    walls = {r["meta"].get("wall_type") for r in runs}
    if len(seeds) > 1 or len(ns) > 1 or len(walls) > 1:
        print(_color(
            f"  [WARNING] Compared runs differ in arena setup (N={ns}, wall={walls}, seed={seeds}). "
            "Keep sim_lab4_params.yml unchanged across APF and BEECLUST for a fair comparison!",
            _ANSI_AMBER_BOLD,
        ))

    vis_runs = []
    for r in runs:
        m = r["meta"]
        arr = r["arrays"]
        t = arr["t_data"]
        algo = str(m.get("algorithm_mode", "unknown"))
        sub = str(m.get("subscribe_mode", "all"))
        tag_s = m.get("run_tag", "")
        nice = {
            "potential_field":  "APF",
            "beeclust_density": "BEECLUST (Density)",
            "beeclust_cue":     "BEECLUST (Cue-Hill)",
        }.get(algo, algo)
        label = f"{nice} [{tag_s}]" if tag_s else (f"{nice} ({sub})" if sub == "local_sensor" else nice)
        short = tag_s if tag_s else algo.replace("beeclust_", "BC-").replace("potential_field", "APF").upper()
        vis_runs.append({
            "algorithm_name":       algo,
            "label":                label,
            "short_label":          short,
            "t_data":               t,
            "dispersion_hist":      arr["dispersion_hist"],
            "mean_dist_hist":       arr["mean_dist_hist"],
            "largest_cluster_hist": arr["largest_cluster_hist"],
            "cue_enabled":          bool(m.get("cue_enabled", False)),
            "global_frac_hist":     arr["global_frac_hist"] if len(arr.get("global_frac_hist", [])) == len(t) else None,
        })

    suffix = f"_{_sanitize_name(tag)}" if tag else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"lab4_algorithm_comparison{suffix}.png"
    csv_path = out_dir / f"lab4_algorithm_comparison{suffix}.csv"

    EnvironmentVisualizer.plot_lab4_algorithm_comparison(
        runs=vis_runs,
        save_path=str(png_path),
        show_plot=show_plot,
    )
    export_summary_csv(runs, csv_path)

    print("\n" + "=" * 96)
    print("  LAB 4 ALGORITHM COMPARISON SUMMARY")
    print("=" * 96)
    print(f"  {'Run / Algorithm':32s}  {'D(0)->D(T)':11s}  {'MeanDist':>8s}  {'Clust%':>6s}  {'Global%':>7s}  {'Select.':>7s}  {'MinSep':>6s}")
    print("-" * 96)
    for r, vr in zip(runs, vis_runs):
        k = r["meta"].get("summary_kpis", {})
        g_str = f"{100.0*k['final_global_frac']:6.0f}%" if k.get("final_global_frac") is not None else "   n/a "
        s_str = f"{100.0*k['final_selectivity']:+6.0f}%" if k.get("final_selectivity") is not None else "   n/a "
        print(
            f"  {vr['label'][:32]:32s}  {k.get('initial_dispersion_m',0):4.2f}->{k.get('final_dispersion_m',0):4.2f}  "
            f"{k.get('final_mean_dist_m',0):7.2f}m  {100.0*k.get('final_largest_cluster',0):5.0f}%  "
            f"{g_str}  {s_str}  {k.get('min_inter_agent_dist_m',0):5.2f}m"
        )
    print("=" * 96)

    saved = [
        ("Algorithm Comparison PNG", str(png_path)),
        ("Comparison Summary CSV", str(csv_path)),
    ]
    _print_saved_files(saved)
    return saved


def run_sensitivity_study(
    runs: Sequence[Dict[str, Any]],
    param_name: str,
    out_dir: Path,
    tag: str = "",
    show_plot: bool = False,
) -> List[Tuple[str, str]]:
    """
    Generate a controlled One-Factor-At-a-Time (OFAT) 2x2 sensitivity plot and CSV
    for `param_name`. Enforces >= 3 distinct parameter values for meaningful trends.
    """
    canon = _PARAM_ALIASES.get(param_name, param_name)
    display_name = _PARAM_DISPLAY.get(canon, canon)

    if len(runs) < 2:
        raise ValueError("Sensitivity study requires at least 3 runs (at least 2 to plot).")

    vals = [extract_param_value(r, canon) for r in runs]
    unique_vals = set(vals)
    if len(unique_vals) < 3:
        print(_color(
            f"\n  [WARNING] Only {len(unique_vals)} distinct value(s) of '{canon}' detected ({sorted(unique_vals, key=str)}). "
            "Lab 4 controlled sensitivity studies require at least 3-4 distinct values of the swept parameter!",
            _ANSI_AMBER_BOLD,
        ))

    # Controlled-experiment check: warn if algorithm_mode or seed changed unintentionally
    if canon != "algorithm_mode":
        algos = {r["meta"].get("algorithm_mode") for r in runs}
        if len(algos) > 1:
            print(_color(
                f"  [WARNING] Mixed algorithms {algos} inside a '{canon}' sweep. "
                "Hold algorithm_mode constant while sweeping a single parameter.",
                _ANSI_AMBER_BOLD,
            ))
    if canon != "num_agents":
        ns = {r["meta"].get("num_agents") for r in runs}
        if len(ns) > 1:
            print(_color(
                f"  [WARNING] Mixed swarm sizes N={ns} inside a '{canon}' sweep.",
                _ANSI_AMBER_BOLD,
            ))

    vis_runs = []
    for r, pval in zip(runs, vals):
        m = r["meta"]
        arr = r["arrays"]
        t = arr["t_data"]
        if canon == "tau_max":
            lbl = rf"$\tau_{{\max}}={pval:g}$ s"
        elif canon == "num_agents":
            lbl = f"N = {int(pval)}"
        elif isinstance(pval, (int, float)):
            lbl = f"{canon} = {pval:g}"
        else:
            lbl = f"{canon} = {pval}"

        vis_runs.append({
            "scenario":             m.get("scenario_type", "obstacle_aggregation"),
            "algorithm_name":       m.get("algorithm_mode", ""),
            "param_value":          pval,
            "label":                lbl,
            "t_data":               t,
            "dispersion_hist":      arr["dispersion_hist"],
            "mean_dist_hist":       arr["mean_dist_hist"],
            "min_dist_hist":        arr["min_dist_hist"],
            "largest_cluster_hist": arr["largest_cluster_hist"],
            "cue_enabled":          bool(m.get("cue_enabled", False)),
            "global_frac_hist":     arr["global_frac_hist"] if len(arr.get("global_frac_hist", [])) == len(t) else None,
            "local_frac_hist":      arr["local_frac_hist"] if len(arr.get("local_frac_hist", [])) == len(t) else None,
            "selectivity_hist":     arr["selectivity_hist"] if len(arr.get("selectivity_hist", [])) == len(t) else None,
        })

    suffix = f"_{_sanitize_name(tag)}" if tag else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"lab4_sensitivity_{_sanitize_name(canon)}{suffix}.png"
    csv_path = out_dir / f"lab4_sensitivity_{_sanitize_name(canon)}{suffix}.csv"

    EnvironmentVisualizer.plot_lab4_sensitivity_analysis(
        runs=vis_runs,
        param_name=display_name,
        save_path=str(png_path),
        show_plot=show_plot,
    )
    export_summary_csv(runs, csv_path, extra_col_name=f"swept_{canon}", extra_vals=vals)

    print("\n" + "=" * 96)
    print(f"  LAB 4 SENSITIVITY SUMMARY — {display_name} ({len(runs)} runs)")
    print("=" * 96)
    print(f"  {canon:16s}  {'D(T) (m)':>8s}  {'Red%':>6s}  {'Clust%':>6s}  {'Global%':>7s}  {'Local%':>6s}  {'T_50':>6s}  {'MinSep':>6s}")
    print("-" * 96)
    paired = list(zip(runs, vals))
    if all(isinstance(v, (int, float)) for v in vals):
        paired.sort(key=lambda x: float(x[1]))
    for r, pval in paired:
        k = r["meta"].get("summary_kpis", {})
        p_str = f"{pval:g}" if isinstance(pval, (int, float)) else str(pval)
        g_str = f"{100.0*k['final_global_frac']:6.0f}%" if k.get("final_global_frac") is not None else "   n/a "
        l_str = f"{100.0*k['final_local_frac']:5.0f}%" if k.get("final_local_frac") is not None else "  n/a "
        t50_str = f"{k['t50_sec']:5.1f}s" if k.get("t50_sec") is not None else "  n/a "
        print(
            f"  {p_str:16s}  {k.get('final_dispersion_m',0):8.2f}  {k.get('dispersion_reduction_pct',0):+5.0f}%  "
            f"{100.0*k.get('final_largest_cluster',0):5.0f}%  {g_str}  {l_str}  {t50_str}  "
            f"{k.get('min_inter_agent_dist_m',0):5.2f}m"
        )
    print("=" * 96)

    saved = [
        (f"Sensitivity Plot ({canon})", str(png_path)),
        (f"Sensitivity CSV ({canon})", str(csv_path)),
    ]
    _print_saved_files(saved)
    return saved


def print_suggested_sweeps() -> None:
    """Print ready-to-copy Bash sweep commands for Coursework & Lecture 7 experiments."""
    print("\n" + "=" * 78)
    print(_color("  LAB 4 SUGGESTED EXPERIMENT & SENSITIVITY SWEEP COMMANDS", _ANSI_CYAN_BOLD))
    print("  (Run from /workspace/swarm_ws; keep --seed 42 fixed for fair comparisons!)")
    print("=" * 78)
    print("""
[A] Coursework Tasks 2-3: APF vs. Density-BEECLUST on Identical Obstacle Arena
------------------------------------------------------------------------------
python3 src/swarm_ros_bridge/sim_lab4_init.py \\
  --scenario obstacle_aggregation --num-agents 15 --wall-type vertical \\
  --obs-shape square --obs-size 1.2 --obs-pos 5.0 9.0 --seed 42

ros2 launch swarm_ros_bridge sim_lab4.launch.py \\
  algorithm_mode:=potential_field run_tag:=apf_base time_steps:=450 \\
  enable_live_viz:=false sim_rate_scale:=3.0

ros2 launch swarm_ros_bridge sim_lab4.launch.py \\
  algorithm_mode:=beeclust_density subscribe_mode:=local_sensor \\
  run_tag:=bc_dens time_steps:=600 enable_live_viz:=false sim_rate_scale:=3.0

ros2 run swarm_ros_bridge sim_lab4_replay --compare apf_base bc_dens

[B] Lecture 7 Sensitivity Study 1: Maximum Waiting Time tau_max (4 values)
------------------------------------------------------------------------------
python3 src/swarm_ros_bridge/sim_lab4_init.py \\
  --scenario cue_aggregation --num-agents 18 --seed 42

for TM in 5 15 40 120; do
  ros2 launch swarm_ros_bridge sim_lab4.launch.py \\
    algorithm_mode:=beeclust_cue subscribe_mode:=local_sensor \\
    gains_json:="{\\"tau_max\\":${TM}.0,\\"K\\":0.60,\\"n\\":3.0}" \\
    run_tag:="tau${TM}" time_steps:=800 enable_live_viz:=false sim_rate_scale:=4.0
done

ros2 run swarm_ros_bridge sim_lab4_replay \\
  --sensitivity tau_max --runs tau5 tau15 tau40 tau120

[C] Lecture 7 Sensitivity Study 2: Swarm Size N (4 values)
------------------------------------------------------------------------------
for N in 8 12 16 20; do
  python3 src/swarm_ros_bridge/sim_lab4_init.py \\
    --scenario cue_aggregation --num-agents $N --seed 42
  ros2 launch swarm_ros_bridge sim_lab4.launch.py \\
    algorithm_mode:=beeclust_cue subscribe_mode:=local_sensor \\
    gains_json:='{"tau_max":40.0,"K":0.60,"n":3.0}' \\
    run_tag:="cueN${N}" time_steps:=800 enable_live_viz:=false sim_rate_scale:=4.0
done

ros2 run swarm_ros_bridge sim_lab4_replay \\
  --sensitivity num_agents --runs cueN8 cueN12 cueN16 cueN20

[D] APF Attraction Gain Sweep k_att (4 values on obstacle_aggregation)
------------------------------------------------------------------------------
python3 src/swarm_ros_bridge/sim_lab4_init.py \\
  --scenario obstacle_aggregation --num-agents 15 --wall-type vertical --seed 42

for KA in 0.05 0.15 0.30 0.60; do
  TAG=$(echo $KA | tr -d '.')
  ros2 launch swarm_ros_bridge sim_lab4.launch.py \\
    algorithm_mode:=potential_field \\
    gains_json:="{\\"k_att\\":${KA},\\"k_rep\\":1.50,\\"rep_dist\\":1.50}" \\
    run_tag:="katt_${TAG}" time_steps:=450 enable_live_viz:=false sim_rate_scale:=3.0
done

ros2 run swarm_ros_bridge sim_lab4_replay \\
  --sensitivity k_att --runs katt_005 katt_015 katt_030 katt_060
""")
    print("=" * 78 + "\n")


# =============================================================================
# Interactive Menu & CLI Entrypoint
# =============================================================================
def _interactive_menu(results_dir: Path) -> None:
    runs = discover_lab4_runs(results_dir)
    print_runs_table(runs)
    if not runs:
        print_suggested_sweeps()
        return

    print("Choose an action:")
    print("  [1] Replay a single run (2x3 PNG + optional GIF & CSV)")
    print("  [2] Compare algorithms (APF vs. Density-BEECLUST vs. Cue-BEECLUST)")
    print("  [3] Controlled sensitivity study (3+ values of 1 parameter, max 2 studies)")
    print("  [4] Print suggested Lecture 7 & APF sweep bash commands")
    print("  [q] Quit")

    try:
        choice = input("\nSelection [1]: ").strip().lower() or "1"
    except (EOFError, KeyboardInterrupt):
        print()
        return

    if choice == "q":
        return

    if choice == "4":
        print_suggested_sweeps()
        return

    if choice == "1":
        sel = input(f"Enter run # or tag [latest ({len(runs)})]: ").strip() or "latest"
        run = resolve_run_selector(sel, runs)
        mk_gif = (input("Export animated GIF? [y/N]: ").strip().lower() in ("y", "yes"))
        mk_csv = (input("Export time-series CSV? [y/N]: ").strip().lower() in ("y", "yes"))
        run_single_replay(run, out_dir=results_dir, make_gif=mk_gif, make_csv=mk_csv)
        return

    if choice == "2":
        raw = input("Enter 2+ run numbers/tags separated by spaces (e.g. `1 2 3`): ").strip()
        sels = raw.split()
        selected = [resolve_run_selector(s, runs) for s in sels]
        tag = input("Optional output tag [Enter for none]: ").strip()
        run_algorithm_comparison(selected, out_dir=results_dir, tag=tag)
        return

    if choice == "3":
        print("Supported parameters: tau_max, num_agents, n, K, k_att, k_rep, rep_dist, stop_threshold, density_multiplier, wall_type, obs_shape")
        for study_idx in range(1, 3):
            pname = input(f"\n[Study {study_idx}/2] Parameter name: ").strip()
            if not pname:
                break
            raw = input("Enter 3+ run numbers/tags separated by spaces: ").strip()
            selected = [resolve_run_selector(s, runs) for s in raw.split()]
            tag = input("Optional output tag [Enter for none]: ").strip()
            run_sensitivity_study(selected, param_name=pname, out_dir=results_dir, tag=tag)
            if study_idx == 1:
                more = input("Run a 2nd sensitivity study (max 2 per report)? [y/N]: ").strip().lower()
                if more not in ("y", "yes"):
                    break
        return

    print(f"Unknown choice '{choice}'.")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Lab 4 Offline Replay, Algorithm Comparison & Sensitivity Analysis Tool."
    )
    p.add_argument("--results-dir", default="", help="Directory containing Lab 4 .npz archives (default: <swarm_ws>/results).")
    p.add_argument("--list", action="store_true", help="List all Lab 4 .npz archives in results/ with summary KPIs.")
    p.add_argument("--replay", default="", help="Replay a single run (1-based index, 'latest', tag substring, or .npz path).")
    p.add_argument("--gif", action="store_true", help="Also export an animated replay GIF when using --replay.")
    p.add_argument("--gif-stride", type=int, default=8, help="Frame stride for GIF export (default: 8).")
    p.add_argument("--gif-fps", type=float, default=10.0, help="Frame rate (FPS) for GIF export (default: 10.0).")
    p.add_argument("--csv", action="store_true", help="Also export per-timestep metrics CSV when using --replay.")
    p.add_argument("--compare", nargs="+", default=None, help="Compare 2+ runs side by side (APF vs. BEECLUST).")
    p.add_argument("--sensitivity", default="", help="Parameter name for controlled sensitivity study (e.g. tau_max, num_agents, k_att).")
    p.add_argument("--runs", nargs="+", default=None, help="Run selectors (3+ recommended) for --sensitivity.")
    p.add_argument("--tag", default="", help="Optional suffix tag for saved comparison/sensitivity PNG & CSV files.")
    p.add_argument("--suggest-sweeps", action="store_true", help="Print ready-to-copy Bash sweep commands for Lab 4.")
    p.add_argument("--show", action="store_true", help="Optionally display generated figures in an X11 window.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # Strip any ROS 2 runtime flags (`--ros-args ...`) if invoked via `ros2 run`
    if "--ros-args" in raw_args:
        raw_args = raw_args[:raw_args.index("--ros-args")]

    args = _build_arg_parser().parse_args(raw_args)

    ws_root = _default_workspace_root()
    results_dir = Path(args.results_dir).resolve() if args.results_dir else (ws_root / "results")

    if args.suggest_sweeps:
        print_suggested_sweeps()
        return

    runs = discover_lab4_runs(results_dir)

    if args.list:
        print_runs_table(runs)
        return

    if args.replay:
        target = resolve_run_selector(args.replay, runs)
        run_single_replay(
            run=target,
            out_dir=results_dir,
            make_gif=bool(args.gif),
            make_csv=bool(args.csv),
            gif_stride=int(args.gif_stride),
            gif_fps=float(args.gif_fps),
            show_plot=bool(args.show),
        )
        return

    if args.compare:
        selected = [resolve_run_selector(s, runs) for s in args.compare]
        run_algorithm_comparison(selected, out_dir=results_dir, tag=args.tag, show_plot=bool(args.show))
        return

    if args.sensitivity:
        if not args.runs:
            print(_color("[ERROR] --sensitivity requires --runs <r1> <r2> <r3> [...]", _ANSI_RED_BOLD))
            sys.exit(1)
        selected = [resolve_run_selector(s, runs) for s in args.runs]
        run_sensitivity_study(selected, param_name=args.sensitivity, out_dir=results_dir, tag=args.tag, show_plot=bool(args.show))
        return

    # No CLI mode specified -> launch guided interactive menu
    _interactive_menu(results_dir)


if __name__ == "__main__":
    main()
