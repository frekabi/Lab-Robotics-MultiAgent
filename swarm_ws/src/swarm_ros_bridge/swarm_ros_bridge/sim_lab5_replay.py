#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab5_replay.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/sim_lab5_replay.py
Description:        Offline mission replay, per-state performance analysis,
                    and overall mission completion / failure-point diagnostic
                    tool for Lab 5 (Post-Disaster SAR Heterogeneous MARS).

                    Zero ROS 2 (`rclpy`) dependency — works both inside the
                    ROS 2 workspace (`ros2 run swarm_ros_bridge sim_lab5_replay`)
                    and standalone offline (`python3 sim_lab5_replay.py`).

                    Loads configuration from `<swarm_ws>/sim_lab5_config.yml`
                    via `lab5_config.py` (with automatic fallback to the
                    `config_snapshot` embedded inside `.npz` archives so
                    archived runs remain inspectable even without the YAML).

                    Cross-Platform Safety for Lab Students:
                      - All 4-panel performance figures (S1-S5 & Overall) are
                        rendered headlessly and saved directly as high-DPI PNGs
                        under `lab5_reports/<run_id>/` (no X11/GUI popup
                        distortion across macOS/Windows/Linux setups).
                      - Prints clear green terminal notices showing the exact
                        file path of every saved figure, report, and GIF.

                    Capabilities:
                      1. Scans `lab5_logs/` for available `.npz` run archives
                         created by `sim_node_lab5.py` (via `sim_lab5.launch.py`).
                      2. Presents valid choices dynamically based on available
                         recorded segments:
                           - Individual state analysis & saved 4-panel figure
                             for any recorded state in {S1, S2, S3, S4, S5}
                           - Continuous connected multi-state replay when the
                             run contains a contiguous chain (e.g. S1-S2 or
                             S1-S5)
                      3. Dedicated per-state quantitative analyzers:
                           `analyze_S1`, `analyze_S2`, `analyze_S3`,
                           `analyze_S4`, `analyze_S5`
                      4. Overall mission completion & root-cause failure-point
                         subroutine: `analyze_mission_overall`
                      5. High-DPI PNG figure, JSON report, and GIF replay
                         export for lab reports.

                    Quick Usage (from `<swarm_ws>/`):
                      # Interactive menu (scans `lab5_logs/`)
                      ros2 run swarm_ros_bridge sim_lab5_replay

                      # Analyze & save State S1 figure (e.g. Part 1 -> S1)
                      ros2 run swarm_ros_bridge sim_lab5_replay --state 1 --save-plots

                      # Overall mission report + all PNG figures + replay GIF
                      ros2 run swarm_ros_bridge sim_lab5_replay --overall --save-plots --save-gif

                      # Use a custom YAML config path
                      ros2 run swarm_ros_bridge sim_lab5_replay --config my_lab5.yml --overall

Author:             Fatemeh Rekabi Bana
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
===============================================================================
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from . import lab5_config as cfg
    from . import lab5_visualisation as viz
except ImportError:
    import lab5_config as cfg
    import lab5_visualisation as viz


_DEFAULT_STATE_NAMES: Dict[int, str] = {
    1: "S1: Deployment & Backbone",
    2: "S2: Area Exploration",
    3: "S3: Target Verification",
    4: "S4: Mobile Recharging",
    5: "S5: Completion & Recall",
    6: "Mission Complete",
}

# ANSI color codes for clear student-facing terminal notices
_ANSI_GREEN_BOLD = "\033[1;32m"
_ANSI_GREEN      = "\033[0;32m"
_ANSI_RESET      = "\033[0m"


def _green(text: str, *, bold: bool = False) -> str:
    """Wrap `text` in green ANSI escape codes unless `NO_COLOR` is set."""
    if "NO_COLOR" in os.environ:
        return text
    code = _ANSI_GREEN_BOLD if bold else _ANSI_GREEN
    return f"{code}{text}{_ANSI_RESET}"


def _print_saved_files(saved_items: Sequence[Tuple[str, str]]) -> None:
    """Print a prominent green terminal guide showing students where outputs were saved."""
    if not saved_items:
        return
    bar = "-" * 74
    print("\n" + _green(bar, bold=True))
    print(_green("  SAVED OUTPUT FILE(S) — Open directly from your workspace folder:", bold=True))
    for label, path in saved_items:
        rel_path = os.path.relpath(path, os.getcwd())
        abs_path = os.path.abspath(path)
        print(_green(f"    ✓ {label:22s}: {rel_path}", bold=True))
        if abs_path != rel_path:
            print(_green(f"      {'':22s}  (Full path: {abs_path})", bold=False))
    print(_green("  Tip: On your host computer, look inside your mounted swarm_ws/ folder", bold=False))
    print(_green("       at the relative path shown above to view or insert into your report.", bold=False))
    print(_green(bar, bold=True) + "\n")


def _state_name(state_id: int) -> str:
    return cfg.STATE_NAMES.get(int(state_id), _DEFAULT_STATE_NAMES.get(int(state_id), f"S{state_id}"))


def _ensure_headless_backend() -> None:
    """Switch Matplotlib to headless Agg backend safely (no X11 display needed)."""
    try:
        viz.plt.switch_backend("Agg")
    except Exception:
        pass


# ==============================================================================
# 1. Archive Discovery & Eligibility Inspection
# ==============================================================================
def inspect_npz_metadata(filepath: str) -> Optional[Dict[str, Any]]:
    """Read lightweight metadata from a Lab 5 `.npz` archive."""
    try:
        with np.load(filepath, allow_pickle=False) as f:
            if "meta_json" not in f.files:
                return None
            meta = json.loads(str(f["meta_json"]))
    except Exception:
        return None

    active_states = [int(s) for s in meta.get("active_states", [])]
    recorded_states = [int(s) for s in meta.get("recorded_states", [])]
    is_contiguous = bool(meta.get("is_contiguous", cfg.is_contiguous_state_chain(active_states)))
    kpis = meta.get("summary_kpis", {})

    return {
        "filepath":             filepath,
        "filename":             os.path.basename(filepath),
        "run_id":               meta.get("run_id", os.path.splitext(os.path.basename(filepath))[0]),
        "timestamp":            meta.get("timestamp", ""),
        "config_file":          meta.get("config_file"),
        "mtime":                os.path.getmtime(filepath),
        "size_kb":              round(os.path.getsize(filepath) / 1024.0, 1),
        "active_states":        active_states,
        "recorded_states":      recorded_states,
        "is_contiguous":        is_contiguous,
        "can_connected_replay": bool(is_contiguous and len(recorded_states) >= 2),
        "duration_s":           float(kpis.get("duration_s", 0.0)),
        "stop_reason":          str(kpis.get("stop_reason", "unknown")),
        "summary_kpis":         kpis,
        "scenario_note":        str(meta.get("scenario_note", "")),
    }


def discover_available_runs(log_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Scan `log_dir` for valid Lab 5 `.npz` mission archives, sorted newest first.
    """
    target_dir = str(log_dir if log_dir is not None else cfg.DEFAULT_LOG_DIR)
    if not os.path.isdir(target_dir):
        return []
    candidates = glob.glob(os.path.join(target_dir, "*.npz"))
    runs: List[Dict[str, Any]] = []
    for path in candidates:
        info = inspect_npz_metadata(path)
        if info is not None:
            runs.append(info)
    runs.sort(key=lambda r: (r["mtime"], r["filename"]), reverse=True)
    return runs


# ==============================================================================
# 2. Per-State Performance Analysis Library (S1 through S5)
# ==============================================================================
def analyze_S1(data: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Quantitative performance analysis for State S1 (T1 Formation & Consensus)."""
    if "S1_t" not in data or len(data["S1_t"]) == 0:
        return {"state": 1, "available": False, "reason": "No S1 segment in archive."}

    t = np.asarray(data["S1_t"], dtype=float)
    err = np.asarray(data["S1_t1_form_err"], dtype=float)
    cons = np.asarray(data["S1_t1_consensus"], dtype=float)
    ready = np.asarray(data["S1_t1_ready"], dtype=bool)
    links = np.asarray(data["S1_t1_links"], dtype=float)
    obs_clr = np.asarray(data["S1_min_obs_clr"], dtype=float)

    c_th = float(cfg.S1_CONSENSUS_PARAMS["c_th"])
    eps_p = float(cfg.S1_CONSENSUS_PARAMS["eps_p"])
    r_c1 = float(cfg.TYPE1_SPECS["comm_range"])
    d_safe = float(cfg.TYPE1_SPECS["safe_relay_dist"])
    d_min1 = float(cfg.TYPE1_SPECS["d_min"])

    arrival_times: Dict[str, Optional[float]] = {}
    for i, r1 in enumerate(cfg.T1_IDS):
        idx = np.where(ready[:, i])[0]
        arrival_times[r1] = round(float(t[idx[0]]), 2) if len(idx) > 0 else None

    conf_idx = np.where(np.all(cons >= c_th, axis=1))[0]
    t_confirm = round(float(t[conf_idx[0]]), 2) if len(conf_idx) > 0 else None

    settled_vals = [v for v in arrival_times.values() if v is not None]
    last_arrival = max(settled_vals) if len(settled_vals) == cfg.N_TYPE1 else None
    consensus_lag = round(t_confirm - last_arrival, 2) if (t_confirm is not None and last_arrival is not None) else None
    premature_trigger = bool(t_confirm is not None and (last_arrival is None or t_confirm < last_arrival - 0.15))

    max_link = float(np.max(links))
    min_pair_dist = float(np.min(links[:, 1:]))
    min_obs = float(np.min(obs_clr))
    final_errs = {r1: round(float(err[-1, i]), 3) for i, r1 in enumerate(cfg.T1_IDS)}

    checks = {
        "consensus_confirmed":     t_confirm is not None,
        "no_premature_trigger":    not premature_trigger,
        "backbone_within_12m":     max_link <= r_c1,
        "backbone_within_9m_safe": max_link <= d_safe + 0.15,
        "collision_free_t1":       min_pair_dist >= d_min1,
        "debris_clearance_ok":     min_obs > 0.0,
    }

    diagnostics: List[str] = []
    if t_confirm is None:
        diagnostics.append("S1 consensus did not reach c_th — check k_p, k_f, alpha, beta, or c_th.")
    if premature_trigger:
        diagnostics.append("Premature S1->S2 trigger before all 3 T1 rovers settled — raise c_th (e.g. 0.92) or lower beta.")
    if max_link > r_c1:
        diagnostics.append(f"Backbone link broke {r_c1:.1f} m limit (peak {max_link:.2f} m) — check k_p/k_f ratio.")
    elif max_link > d_safe + 0.15:
        diagnostics.append(f"Backbone link exceeded {d_safe:.1f} m safe margin (peak {max_link:.2f} m) during transit.")
    if min_pair_dist < d_min1:
        diagnostics.append(f"Type 1 inter-rover spacing dropped below {d_min1:.2f} m ({min_pair_dist:.2f} m) — increase d_col.")

    return {
        "state": 1,
        "name": _state_name(1),
        "available": True,
        "passed": all(checks.values()),
        "metrics": {
            "duration_s":          round(float(t[-1] - t[0]), 2),
            "arrival_times_s":     arrival_times,
            "t_confirm_s":         t_confirm,
            "consensus_lag_s":     consensus_lag,
            "final_form_err_m":    final_errs,
            "eps_p_m":             eps_p,
            "max_backbone_link_m": round(max_link, 3),
            "min_t1_spacing_m":    round(min_pair_dist, 3),
            "min_obs_clearance_m": round(min_obs, 3),
            "final_consensus_c":   [round(float(v), 3) for v in cons[-1]],
        },
        "checks": checks,
        "diagnostics": diagnostics,
    }


def analyze_S2(data: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Quantitative performance analysis for State S2 (Distributed Area Exploration)."""
    if "S2_t" not in data or len(data["S2_t"]) == 0:
        return {"state": 2, "available": False, "reason": "No S2 segment in archive."}

    t = np.asarray(data["S2_t"], dtype=float)
    cov = np.asarray(data["S2_cov_pct"], dtype=float)
    ovl = np.asarray(data["S2_overlap_ratio"], dtype=float)
    teth = np.asarray(data["S2_t2_tether_dist"], dtype=float)
    bb = np.asarray(data["S2_backbone_connected"], dtype=bool)
    free_mask = np.asarray(data["overall_free_mask"], dtype=bool)

    dur = max(0.1, float(t[-1] - t[0]))
    free_area_m2 = float(np.sum(free_mask)) * (cfg.GRID_RES ** 2)
    cov_start, cov_end = float(cov[0]), float(cov[-1])
    net_area_swept = free_area_m2 * max(0.0, cov_end - cov_start) / 100.0
    avg_sweep_rate = net_area_swept / dur

    i80 = np.where(cov >= 80.0)[0]
    i90 = np.where(cov >= 90.0)[0]
    t_80 = round(float(t[i80[0]] - t[0]), 2) if len(i80) > 0 else None
    t_90 = round(float(t[i90[0]] - t[0]), 2) if len(i90) > 0 else None

    steady_mask = (t >= t[0] + 8.0) if (cfg.STATE_S1 in meta.get("active_states", []) and dur > 10.0) else np.ones(len(t), dtype=bool)
    teth_steady = teth[steady_mask]
    r_teth = float(cfg.TYPE2_SPECS["tether_radius"])
    max_tether_steady = float(np.max(teth_steady))
    tether_compliance_pct = 100.0 * float(np.mean(teth_steady <= r_teth + 0.5))
    bb_uptime_pct = 100.0 * float(np.mean(bb))

    checks = {
        "coverage_ge_80pct":          cov_end >= 80.0,
        "backbone_uptime_ge_98pct":   bb_uptime_pct >= 98.0,
        "tether_compliance_ge_90pct": tether_compliance_pct >= 90.0,
    }

    diagnostics: List[str] = []
    if cov_end < 80.0:
        diagnostics.append(f"Low area coverage ({cov_end:.1f}% < 80%) — check tether_radius, w_frontier, or w_repel.")
    if bb_uptime_pct < 98.0:
        diagnostics.append(f"Backbone connectivity dropped ({bb_uptime_pct:.1f}%) during S2 — tighten d_safe_link or lower k_shift.")
    if tether_compliance_pct < 90.0:
        diagnostics.append(
            f"Scouts frequently exceeded safe tether ({tether_compliance_pct:.1f}% compliant, max {max_tether_steady:.2f} m) — "
            "tighten tether_radius to avoid S4 battery stranding."
        )

    return {
        "state": 2,
        "name": _state_name(2),
        "available": True,
        "passed": all(checks.values()),
        "metrics": {
            "duration_s":            round(dur, 2),
            "start_coverage_pct":    round(cov_start, 2),
            "final_coverage_pct":    round(cov_end, 2),
            "avg_sweep_rate_m2_s":   round(avg_sweep_rate, 3),
            "time_to_80pct_s":       t_80,
            "time_to_90pct_s":       t_90,
            "final_overlap_pct":     round(100.0 * float(ovl[-1]), 2),
            "max_tether_steady_m":   round(max_tether_steady, 3),
            "tether_compliance_pct": round(tether_compliance_pct, 2),
            "backbone_uptime_pct":   round(bb_uptime_pct, 2),
        },
        "checks": checks,
        "diagnostics": diagnostics,
    }


def analyze_S3(data: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Quantitative performance analysis for State S3 (Verification & Reporting)."""
    if "S3_t" not in data or len(data["S3_t"]) == 0:
        return {"state": 3, "available": False, "reason": "No S3 segment in archive."}

    t = np.asarray(data["S3_t"], dtype=float)
    tgts = np.asarray(data["S3_targets_count"], dtype=int)
    decoys_rej = np.asarray(data["S3_decoys_rejected"], dtype=int)
    thermal = np.asarray(data["S3_t2_thermal"], dtype=float)
    s3_sub = np.asarray(data["S3_t2_s3_sub"], dtype=int)
    events = json.loads(str(data["S3_events_json"])) if "S3_events_json" in data else []
    reported = meta.get("reported_targets", [])

    true_survivors = [s for s in cfg.THERMAL_SOURCES if s["is_survivor"]]
    matched_surv_ids: set[str] = set()
    loc_errors: List[float] = []
    false_positives: int = 0
    duplicate_reports: int = 0

    for rep in reported:
        r_pos = np.asarray(rep["pos"], dtype=float)
        best_s, best_d = None, 1e9
        for s in true_survivors:
            d = float(np.linalg.norm(r_pos - np.asarray(s["pos"], dtype=float)))
            if d < best_d:
                best_d, best_s = d, s
        if best_s is not None and best_d <= 2.5:
            if best_s["id"] in matched_surv_ids:
                duplicate_reports += 1
            else:
                matched_surv_ids.add(best_s["id"])
                loc_errors.append(best_d)
        else:
            false_positives += 1

    n_true_found = len(matched_surv_ids)
    mean_loc_err = round(float(np.mean(loc_errors)), 3) if loc_errors else None
    max_loc_err = round(float(np.max(loc_errors)), 3) if loc_errors else None

    i4 = np.where(tgts >= cfg.NUM_SURVIVORS)[0]
    t_all_verified = round(float(t[i4[0]]), 2) if (len(i4) > 0 and n_true_found == cfg.NUM_SURVIVORS) else None
    inspect_steps = int(np.sum(s3_sub == 1))
    mule_steps = int(np.sum(s3_sub == 2))

    checks = {
        "all_4_survivors_found":  n_true_found == cfg.NUM_SURVIVORS,
        "zero_false_positives":   false_positives == 0,
        "zero_duplicate_reports": duplicate_reports == 0,
        "mean_loc_err_le_1_5m":   (mean_loc_err is not None and mean_loc_err <= 1.5),
    }

    diagnostics: List[str] = []
    if n_true_found < cfg.NUM_SURVIVORS:
        missed = [s["id"] for s in true_survivors if s["id"] not in matched_surv_ids]
        diagnostics.append(
            f"Missed {cfg.NUM_SURVIVORS - n_true_found} survivor(s) ({missed}) — check i_confirm (too high?), "
            "tau_verify, or S2 tether_radius."
        )
    if false_positives > 0:
        diagnostics.append(
            f"Logged {false_positives} false positive report(s) (weak decoy I=0.40 accepted!) — "
            "raise i_confirm strictly above 0.40 (default 0.65)."
        )
    if duplicate_reports > 0:
        diagnostics.append(
            f"Logged {duplicate_reports} duplicate report(s) for same survivor — increase dedup_radius (default 2.0 m)."
        )

    return {
        "state": 3,
        "name": _state_name(3),
        "available": True,
        "passed": all(checks.values()),
        "metrics": {
            "duration_s":            round(float(t[-1] - t[0]), 2),
            "true_survivors_found":  n_true_found,
            "total_reports_at_base": len(reported),
            "false_positives":       false_positives,
            "duplicate_reports":     duplicate_reports,
            "decoys_rejected_local": int(decoys_rej[-1]),
            "t_all_verified_s":      t_all_verified,
            "mean_loc_error_m":      mean_loc_err,
            "max_loc_error_m":       max_loc_err,
            "peak_thermal_observed": round(float(np.max(thermal)), 3),
            "inspect_time_scout_s":  round(inspect_steps * cfg.DT, 2),
            "mule_time_scout_s":     round(mule_steps * cfg.DT, 2),
            "num_relay_events":      len(events),
        },
        "checks": checks,
        "diagnostics": diagnostics,
    }


def analyze_S4(data: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Quantitative performance analysis for State S4 (Mobile Recharging & Safety)."""
    if "S4_t" not in data or len(data["S4_t"]) == 0:
        return {"state": 4, "available": False, "reason": "No S4 segment in archive."}

    t = np.asarray(data["S4_t"], dtype=float)
    batt = np.asarray(data["S4_t2_battery"], dtype=float)
    bmax2 = float(cfg.TYPE2_SPECS["battery_max"])
    soc = 100.0 * batt / bmax2
    t2_st = np.asarray(data["S4_t2_state"], dtype=int)
    docked = np.asarray(data["S4_t2_s4_docked"], dtype=bool)
    t1_q = np.asarray(data["S4_t1_dock_queue"], dtype=int)
    t1_busy = np.asarray(data["S4_t1_dock_busy"], dtype=bool)
    charge_events = json.loads(str(data["S4_charge_events_json"])) if "S4_charge_events_json" in data else []

    alive_mask = batt[-1] > 0.0
    n_alive = int(np.sum(alive_mask))
    dead_scouts = [cfg.T2_IDS[i] for i in range(cfg.N_TYPE2) if not alive_mask[i]]
    min_batt_s = float(np.min(batt))
    min_soc_pct = float(np.min(soc))

    s4_entries = 0
    for i in range(cfg.N_TYPE2):
        in_s4 = (t2_st[:, i] == cfg.STATE_S4).astype(int)
        s4_entries += int(np.sum(np.diff(np.concatenate(([0], in_s4))) == 1))

    charge_durs = [float(ev["duration"]) for ev in charge_events]
    mean_charge_dur = round(float(np.mean(charge_durs)), 2) if charge_durs else None
    max_queue_len = int(np.max(t1_q))
    avg_pad_util_pct = 100.0 * float(np.mean(t1_busy))
    s4_duty_pct = 100.0 * float(np.mean(t2_st == cfg.STATE_S4))
    docked_duty_pct = 100.0 * float(np.mean(docked))

    short_cycles = sum(1 for d in charge_durs if d < 1.5)
    no_chatter = (short_cycles <= 1)

    checks = {
        "all_6_scouts_survived": n_alive == cfg.N_TYPE2,
        "min_soc_positive":      min_batt_s > 0.0,
        "no_hysteresis_chatter": no_chatter,
        "manageable_dock_queue": max_queue_len <= 3,
    }

    diagnostics: List[str] = []
    if n_alive < cfg.N_TYPE2:
        diagnostics.append(
            f"Battery failure on {dead_scouts} (survival {n_alive}/{cfg.N_TYPE2})! Raise e_rth_pct (default 0.35), "
            "enable use_dynamic_rth=True, or reduce tether_radius."
        )
    if not no_chatter:
        diagnostics.append(
            f"Detected {short_cycles} very short charge cycles (<1.5 s) — widen hysteresis gap (e_rth_pct=0.35, e_exit_pct=0.95)."
        )
    if max_queue_len > 3:
        diagnostics.append(
            f"Heavy charging queue (peak {max_queue_len} scouts on one T1 dock) — lower redirect_load_th (default 2)."
        )

    return {
        "state": 4,
        "name": _state_name(4),
        "available": True,
        "passed": all(checks.values()),
        "metrics": {
            "duration_s":          round(float(t[-1] - t[0]), 2),
            "scouts_survived":     n_alive,
            "dead_scouts":         dead_scouts,
            "min_battery_s":       round(min_batt_s, 2),
            "min_soc_pct":         round(min_soc_pct, 1),
            "s4_entries_total":    s4_entries,
            "charge_cycles_done":  len(charge_events),
            "mean_charge_dur_s":   mean_charge_dur,
            "max_dock_queue":      max_queue_len,
            "avg_t1_pad_util_pct": round(avg_pad_util_pct, 1),
            "fleet_s4_time_pct":   round(s4_duty_pct, 1),
            "fleet_charging_pct":  round(docked_duty_pct, 1),
        },
        "checks": checks,
        "diagnostics": diagnostics,
    }


def analyze_S5(data: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Quantitative performance analysis for State S5 (Guided Flocking Recall)."""
    if "S5_t" not in data or len(data["S5_t"]) == 0:
        return {"state": 5, "available": False, "reason": "No S5 segment in archive."}

    t = np.asarray(data["S5_t"], dtype=float)
    phi = np.asarray(data["S5_phi"], dtype=float)
    dbase = np.asarray(data["S5_t2_dist_base"], dtype=float)
    dmin2 = np.asarray(data["S5_min_t2_dist"], dtype=float)
    obs_clr = np.asarray(data["S5_min_obs_clr"], dtype=float)
    arrived = np.asarray(data["S5_t2_arrived"], dtype=bool)

    dur = float(t[-1] - t[0])
    n_docked = int(np.sum(arrived[-1]))
    d_min2_spec = float(cfg.TYPE2_SPECS["d_min"])
    bmax2 = float(cfg.TYPE2_SPECS["battery_max"])
    min_peer = float(np.min(dmin2))
    min_obs = float(np.min(obs_clr))
    mean_phi = float(np.mean(phi))
    peak_phi = float(np.max(phi))

    idx_90 = np.where(phi >= 0.90)[0]
    t_align_90 = round(float(t[idx_90[0]] - t[0]), 2) if len(idx_90) > 0 else None

    idx_all_arr = np.where(np.all(arrived, axis=1))[0]
    t_return_dur = round(float(t[idx_all_arr[0]] - t[0]), 2) if len(idx_all_arr) > 0 else None

    checks = {
        "all_6_scouts_docked":     n_docked == cfg.N_TYPE2,
        "collision_free_scouts":   min_peer >= d_min2_spec,
        "debris_clearance_ok":     min_obs > 0.0,
        "high_flocking_alignment": peak_phi >= 0.88,
        "within_30s_return":       (t_return_dur is not None and t_return_dur <= bmax2),
    }

    diagnostics: List[str] = []
    if n_docked < cfg.N_TYPE2:
        diagnostics.append(
            f"Only {n_docked}/{cfg.N_TYPE2} scouts reached BASE before end of run — increase w_goal, "
            "increase recall_tx_range, or raise t_recall_margin."
        )
    if min_peer < d_min2_spec:
        diagnostics.append(
            f"Inter-scout distance dropped to {min_peer:.2f} m (< {d_min2_spec:.2f} m collision bound!) — "
            "increase w_sep (default 2.60)."
        )
    if peak_phi < 0.88:
        diagnostics.append(
            f"Weak flock alignment (peak Phi = {peak_phi:.2f}) — increase w_ali (default 0.60)."
        )

    return {
        "state": 5,
        "name": _state_name(5),
        "available": True,
        "passed": all(checks.values()),
        "metrics": {
            "segment_duration_s":  round(dur, 2),
            "scouts_docked":       n_docked,
            "return_time_s":       t_return_dur,
            "time_to_phi_0_90_s":  t_align_90,
            "mean_alignment_phi":  round(mean_phi, 3),
            "peak_alignment_phi":  round(peak_phi, 3),
            "min_inter_scout_m":   round(min_peer, 3),
            "min_obs_clearance_m": round(min_obs, 3),
            "final_mean_dist_m":   round(float(np.mean(dbase[-1])), 2),
        },
        "checks": checks,
        "diagnostics": diagnostics,
    }


def analyze_state(npz_or_path: Any, state_id: int) -> Dict[str, Any]:
    """Dispatch single-state quantitative analysis for `state_id in {1..5}`."""
    data, meta = viz.load_npz_dict(npz_or_path)
    analyzers = {
        1: analyze_S1,
        2: analyze_S2,
        3: analyze_S3,
        4: analyze_S4,
        5: analyze_S5,
    }
    if int(state_id) not in analyzers:
        raise ValueError(f"Invalid state_id={state_id}; expected 1..5.")
    return analyzers[int(state_id)](data, meta)


# ==============================================================================
# 3. Overall Mission Completion & Failure-Point Diagnosis Subroutine
# ==============================================================================
def analyze_mission_overall(npz_or_path: Any) -> Dict[str, Any]:
    """
    Comprehensive mission-level evaluation across all recorded states, returning:
      - `per_state`: individual S1..S5 analysis dicts
      - `mission_score`: weighted score in [0, 100]
      - `verdict`: "MISSION SUCCESS", "PARTIAL SUCCESS", or "MISSION FAILED"
      - `failure_points`: prioritized root-cause failure list with tuning advice
      - `advisory_warnings`: non-critical soft safety-margin notes
      - `overall_kpis`: clean summary KPIs for lab reports
    """
    data, meta = viz.load_npz_dict(npz_or_path)
    active_states = [int(s) for s in meta.get("active_states", [])]
    recorded_states = [int(s) for s in meta.get("recorded_states", [])]
    kpis = dict(meta.get("summary_kpis", {}))

    per_state: Dict[int, Dict[str, Any]] = {}
    for s_id in cfg.VALID_MISSION_STATES:
        if s_id in recorded_states:
            per_state[s_id] = analyze_state(data, s_id)

    t_all = np.asarray(data["overall_t"], dtype=float)
    cov_end = float(data["overall_cov_pct"][-1])
    bb_uptime = 100.0 * float(np.mean(data["overall_backbone_connected"]))
    max_t1_link = float(np.max(data["overall_max_t1_link"]))
    min_t1_dist = float(np.min(data["overall_min_t1_dist"]))
    min_t2_dist = float(np.min(data["overall_min_t2_dist"]))
    min_obs_clr = float(np.min(data["overall_min_obs_clr"]))
    batt_end = np.asarray(data["overall_battery"][-1, cfg.N_TYPE1:], dtype=float)
    scouts_alive = int(np.sum(batt_end > 0.0))

    criteria: Dict[str, Tuple[float, bool]] = {}
    failure_points: List[str] = []

    if 1 in per_state:
        s1 = per_state[1]
        criteria["S1_deployment_and_consensus"] = (15.0, bool(s1["passed"]))
        for d in s1["diagnostics"]:
            failure_points.append(f"[S1] {d}")
    else:
        bb_ok = (bb_uptime >= 98.0 and max_t1_link <= float(cfg.TYPE1_SPECS["comm_range"]))
        criteria["backbone_connectivity"] = (10.0, bb_ok)
        if not bb_ok:
            failure_points.append(
                f"[Backbone] Connectivity dropped to {bb_uptime:.1f}% (max link {max_t1_link:.2f} m)."
            )

    if 2 in per_state:
        s2 = per_state[2]
        criteria["S2_area_coverage"] = (20.0, bool(s2["passed"]))
        for d in s2["diagnostics"]:
            failure_points.append(f"[S2] {d}")

    if 3 in per_state:
        s3 = per_state[3]
        criteria["S3_target_acquisition"] = (30.0, bool(s3["passed"]))
        for d in s3["diagnostics"]:
            failure_points.append(f"[S3] {d}")

    if 4 in per_state:
        s4 = per_state[4]
        criteria["S4_energy_survival"] = (20.0, bool(s4["passed"]))
        for d in s4["diagnostics"]:
            failure_points.append(f"[S4] {d}")
    elif scouts_alive < cfg.N_TYPE2:
        criteria["scout_survival"] = (20.0, False)
        failure_points.append(f"[Energy] Only {scouts_alive}/{cfg.N_TYPE2} scouts survived.")

    if 5 in per_state:
        s5 = per_state[5]
        criteria["S5_guided_recall"] = (15.0, bool(s5["passed"]))
        for d in s5["diagnostics"]:
            failure_points.append(f"[S5] {d}")

    # Global physical collision vs. soft safety-margin advisory checks
    advisory_warnings: List[str] = []
    t1_contact = 2.0 * float(cfg.TYPE1_SPECS["body_radius"])
    t2_contact = 2.0 * float(cfg.TYPE2_SPECS["body_radius"])
    d_min1 = float(cfg.TYPE1_SPECS["d_min"])
    d_min2 = float(cfg.TYPE2_SPECS["d_min"])

    if min_t1_dist < t1_contact:
        criteria["physical_collision_free_t1"] = (10.0, False)
        failure_points.append(
            f"[Safety] Type 1 physical collision ({min_t1_dist:.2f} m < {t1_contact:.2f} m) — increase d_col."
        )
    elif min_t1_dist < d_min1:
        advisory_warnings.append(
            f"[Margin] Type 1 min spacing {min_t1_dist:.2f} m dipped below soft target {d_min1:.2f} m (collision-free)."
        )

    if min_t2_dist < t2_contact:
        criteria["physical_collision_free_t2"] = (10.0, False)
        failure_points.append(
            f"[Safety] Type 2 physical collision ({min_t2_dist:.2f} m < {t2_contact:.2f} m) — increase w_sep / w_repel / w_yield."
        )
    elif min_t2_dist < d_min2:
        advisory_warnings.append(
            f"[Margin] Type 2 min spacing {min_t2_dist:.2f} m briefly dipped below soft target {d_min2:.2f} m (no physical contact)."
        )

    if min_obs_clr <= 0.0:
        criteria["obstacle_collision_free"] = (10.0, False)
        failure_points.append(f"[Safety] Debris contact detected (min clearance {min_obs_clr:.2f} m).")

    missing_states = [s for s in active_states if s not in recorded_states]
    for ms in missing_states:
        criteria[f"S{ms}_entered"] = (15.0, False)
        failure_points.append(
            f"[Transition] Active state S{ms} was never reached! Check upstream transition threshold."
        )

    total_w = sum(w for w, _ in criteria.values())
    earned_w = sum(w for w, ok in criteria.values() if ok)
    score = round(100.0 * earned_w / max(total_w, 1.0), 1)

    if score >= 99.9 and len(failure_points) == 0:
        verdict = "MISSION SUCCESS"
    elif score >= 65.0:
        verdict = "PARTIAL SUCCESS"
    else:
        verdict = "MISSION FAILED"

    overall_kpis = {
        "run_id":              meta.get("run_id", ""),
        "config_file":         meta.get("config_file"),
        "active_states":       active_states,
        "recorded_states":     recorded_states,
        "is_contiguous":       bool(meta.get("is_contiguous", False)),
        "duration_s":          round(float(t_all[-1]), 2),
        "stop_reason":         kpis.get("stop_reason", "unknown"),
        "final_coverage_pct":  round(cov_end, 2),
        "targets_confirmed":   int(kpis.get("targets_confirmed", 0)),
        "decoys_rejected":     int(kpis.get("decoys_rejected", 0)),
        "backbone_uptime_pct": round(bb_uptime, 2),
        "scouts_survived":     scouts_alive,
        "min_t2_battery_s":    kpis.get("min_t2_battery_s"),
        "max_t1_link_m":       round(max_t1_link, 3),
        "min_t1_dist_m":       round(min_t1_dist, 3),
        "min_t2_dist_m":       round(min_t2_dist, 3),
        "min_obs_clr_m":       round(min_obs_clr, 3),
    }

    return {
        "verdict":           verdict,
        "mission_score":     score,
        "criteria":          {k: ok for k, (_, ok) in criteria.items()},
        "overall_kpis":      overall_kpis,
        "per_state":         per_state,
        "failure_points":    failure_points,
        "advisory_warnings": advisory_warnings,
    }


# ==============================================================================
# 4. Clean Console Formatters (Per-State & Overall Mission Reports)
# ==============================================================================
def print_state_report(report: Dict[str, Any]) -> None:
    """Pretty-print a single state's quantitative performance report."""
    s_id = report["state"]
    if not report.get("available", False):
        print(f"\n[S{s_id}] Unavailable: {report.get('reason', '')}")
        return
    status_str = "PASS" if report["passed"] else "CHECK / FAIL"
    print("\n" + "=" * 74)
    print(f"  {report['name']}  —  Status: {status_str}")
    print("=" * 74)
    for k, v in report["metrics"].items():
        print(f"  {k:26s}: {v}")
    print("-" * 74)
    print("  Design Checks:")
    for chk, ok in report["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {chk}")
    if report["diagnostics"]:
        print("  Diagnostic Notes / Tuning Suggestions:")
        for d in report["diagnostics"]:
            print(f"    -> {d}")
    print("=" * 74)


def print_overall_report(overall: Dict[str, Any]) -> None:
    """Pretty-print the overall mission completion score and failure-point diagnosis."""
    k = overall["overall_kpis"]
    r_c1 = float(cfg.TYPE1_SPECS.get("comm_range", 12.0))
    print("\n" + "#" * 74)
    print(f"  OVERALL MISSION EVALUATION — {overall['verdict']}  (Score: {overall['mission_score']:.1f} / 100)")
    print("#" * 74)
    print(f"  Run ID            : {k['run_id']}")
    print(f"  Active / Recorded : {k['active_states']} / {k['recorded_states']} (contiguous={k['is_contiguous']})")
    print(f"  Duration / Stop   : {k['duration_s']:.1f} s  ({k['stop_reason']})")
    print(f"  Area Coverage     : {k['final_coverage_pct']:.1f} %")
    print(f"  Survivors / Decoy : {k['targets_confirmed']}/{cfg.NUM_SURVIVORS} verified  |  {k['decoys_rejected']} decoys rejected")
    print(f"  Backbone Uptime   : {k['backbone_uptime_pct']:.1f} %  (max link = {k['max_t1_link_m']:.2f} m / {r_c1:.1f} m)")
    print(f"  Fleet Survival    : {k['scouts_survived']}/{cfg.N_TYPE2} scouts alive  (min E = {k['min_t2_battery_s']} s)")
    print(f"  Safety Margins    : min T1={k['min_t1_dist_m']:.2f} m | min T2={k['min_t2_dist_m']:.2f} m | min Obs={k['min_obs_clr_m']:.2f} m")
    print("-" * 74)
    print("  Criteria Checklist:")
    for cname, ok in overall["criteria"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {cname}")
    print("-" * 74)
    if overall["failure_points"]:
        print(f"  Identified Failure Points ({len(overall['failure_points'])}):")
        for idx, fp in enumerate(overall["failure_points"], 1):
            print(f"    {idx}. {fp}")
    else:
        print("  Identified Failure Points: None — all active criteria passed cleanly!")
    if overall.get("advisory_warnings"):
        print(f"  Safety Margin Advisories ({len(overall['advisory_warnings'])}):")
        for warn in overall["advisory_warnings"]:
            print(f"    * {warn}")
    print("#" * 74)


# ==============================================================================
# 5. Interactive Student Menu (Scans Available Data & Dynamically Filters Options)
# ==============================================================================
def run_interactive_menu(log_dir: str, out_dir: str) -> None:
    """Interactive CLI letting students inspect available runs, replay, and analyse."""
    runs = discover_available_runs(log_dir)
    if not runs:
        print(f"\nNo Lab 5 `.npz` mission archives found in '{log_dir}'.")
        print("Run a simulation first from your workspace root (swarm_ws/), for example:")
        print("  python3 src/swarm_ros_bridge/sim_lab5_init.py")
        print('  ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1"')
        print('  ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:="1,2,3,4,5"')
        return

    print("\n" + "=" * 78)
    print(f"  Lab 5 Available Mission Data in '{log_dir}' ({len(runs)} run(s) found)")
    print("=" * 78)
    for idx, r in enumerate(runs, 1):
        st_txt = ",".join(f"S{s}" for s in r["recorded_states"])
        chain_tag = "Connected" if r["can_connected_replay"] else ("Single" if len(r["recorded_states"]) == 1 else "Non-Contig")
        kpi = r["summary_kpis"]
        print(
            f"  [{idx}] {r['filename']:34s} | States=[{st_txt:14s}] ({chain_tag:9s}) | "
            f"T={r['duration_s']:5.1f}s | Cov={kpi.get('final_coverage_pct', 0.0):5.1f}% | "
            f"Tgt={kpi.get('targets_confirmed', 0)}/4 | Alive={kpi.get('scouts_survived', 0)}/6"
        )
    print("=" * 78)

    raw_sel = input("Select run index [default = 1 (newest), q = quit]: ").strip()
    if raw_sel.lower() == "q":
        return
    sel_idx = int(raw_sel) - 1 if raw_sel.isdigit() else 0
    if not (0 <= sel_idx < len(runs)):
        print("Invalid selection.")
        return

    chosen = runs[sel_idx]
    npz_path = chosen["filepath"]
    rec_states = chosen["recorded_states"]
    can_connected = chosen["can_connected_replay"]
    run_out_dir = os.path.join(out_dir, chosen["run_id"])

    while True:
        print(f"\n--- Selected Archive: {chosen['filename']} | Recorded States: {[f'S{s}' for s in rec_states]} ---")
        options: Dict[str, Tuple[str, Any]] = {}
        opt_num = 1

        for s_id in rec_states:
            options[str(opt_num)] = (f"Analyze & Save Figure for State S{s_id} ({_state_name(s_id)})", ("analyze_state", s_id))
            opt_num += 1
            options[str(opt_num)] = (f"Save Replay GIF for State S{s_id}", ("replay_state", s_id))
            opt_num += 1

        if can_connected:
            st_lbl = "->".join(f"S{s}" for s in rec_states)
            options[str(opt_num)] = (f"Save Connected Continuous Mission Replay GIF ({st_lbl})", ("replay_overall", None))
            opt_num += 1
        elif len(rec_states) >= 2:
            print("  (Note: Recorded states are non-contiguous; continuous chained replay is disabled.)")

        options[str(opt_num)] = ("Overall Mission Performance & Failure-Point Analysis (Save Figure)", ("analyze_overall", None))
        opt_num += 1
        options[str(opt_num)] = (f"Export All Figures, JSON Report & Replay GIF to '{run_out_dir}'", ("export_all", None))
        opt_num += 1

        for key, (desc, _) in options.items():
            print(f"  [{key}] {desc}")
        print("  [q] Quit")

        choice = input("Choose action: ").strip().lower()
        if choice == "q":
            break
        if choice not in options:
            print("Invalid option, please try again.")
            continue

        action, arg = options[choice][1]
        os.makedirs(run_out_dir, exist_ok=True)
        _ensure_headless_backend()

        if action == "analyze_state":
            rep = analyze_state(npz_path, arg)
            print_state_report(rep)
            png_path = os.path.join(run_out_dir, f"analysis_S{arg}.png")
            fig = viz.plot_state_analysis(npz_path, arg, save_path=png_path, show=False)
            viz.plt.close(fig)
            _print_saved_files([(f"State S{arg} Figure", png_path)])

        elif action == "replay_state":
            gif_path = os.path.join(run_out_dir, f"replay_S{arg}.gif")
            viz.replay_mission_animation(npz_path, state_filter=arg, stride=4, fps=10.0, save_gif_path=gif_path, show=False)
            _print_saved_files([(f"State S{arg} Replay GIF", gif_path)])

        elif action == "replay_overall":
            gif_path = os.path.join(run_out_dir, "replay_overall.gif")
            viz.replay_mission_animation(npz_path, state_filter=None, stride=6, fps=10.0, save_gif_path=gif_path, show=False)
            _print_saved_files([("Mission Replay GIF", gif_path)])

        elif action == "analyze_overall":
            ov = analyze_mission_overall(npz_path)
            print_overall_report(ov)
            png_path = os.path.join(run_out_dir, "analysis_overall_mission.png")
            fig = viz.plot_overall_mission_summary(npz_path, save_path=png_path, show=False)
            viz.plt.close(fig)
            _print_saved_files([("Overall Summary Figure", png_path)])

        elif action == "export_all":
            saved_bundle: List[Tuple[str, str]] = []
            ov = analyze_mission_overall(npz_path)
            print_overall_report(ov)
            for s_id in rec_states:
                rep = ov["per_state"][s_id]
                print_state_report(rep)
                sp = os.path.join(run_out_dir, f"analysis_S{s_id}.png")
                fig = viz.plot_state_analysis(npz_path, s_id, save_path=sp, show=False)
                viz.plt.close(fig)
                saved_bundle.append((f"State S{s_id} Figure", sp))
            ov_png = os.path.join(run_out_dir, "analysis_overall_mission.png")
            fig = viz.plot_overall_mission_summary(npz_path, save_path=ov_png, show=False)
            viz.plt.close(fig)
            saved_bundle.append(("Overall Summary Figure", ov_png))
            gif_path = os.path.join(run_out_dir, "replay_mission.gif")
            s_filter = None if (can_connected or len(rec_states) > 1) else rec_states[0]
            viz.replay_mission_animation(npz_path, state_filter=s_filter, stride=8, fps=10.0, save_gif_path=gif_path, show=False)
            saved_bundle.append(("Mission Replay GIF", gif_path))
            json_path = os.path.join(run_out_dir, "mission_report.json")
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(ov, jf, indent=2)
            saved_bundle.append(("JSON KPI Report", json_path))
            _print_saved_files(saved_bundle)


# ==============================================================================
# 6. CLI Entry Point (Interactive or Scripted Non-Interactive Mode)
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Lab 5 Mission Replay, Per-State Analysis & Failure-Point Diagnostics."
    )
    p.add_argument("--config", default=None, help="Optional path to sim_lab5_config.yml (auto-discovered if omitted).")
    p.add_argument("--log-dir", default=None, help="Directory containing Lab 5 .npz logs (default from YAML or 'lab5_logs').")
    p.add_argument("--file", default=None, help="Specific .npz archive to analyze/replay (default: newest).")
    p.add_argument("--list", action="store_true", help="List available runs in --log-dir and exit.")
    p.add_argument("--state", type=int, default=None, choices=[1, 2, 3, 4, 5],
                   help="Analyze/replay a specific state (1-5) and save its 4-panel performance PNG.")
    p.add_argument("--overall", action="store_true", help="Run overall mission completion & failure diagnosis and save summary PNG.")
    p.add_argument("--replay", action="store_true", help="Launch animated replay (interactive GUI, or GIF export with --save-gif).")
    p.add_argument("--save-plots", action="store_true", help="Save all recorded 4-panel analysis PNG figure(s) to --out-dir.")
    p.add_argument("--save-gif", action="store_true", help="Export animated replay GIF to --out-dir.")
    p.add_argument("--stride", type=int, default=5, help="Frame stride for replay animation.")
    p.add_argument("--fps", type=float, default=10.0, help="Frames per second for replay animation.")
    p.add_argument("--out-dir", default="lab5_reports", help="Output folder for exported PNGs, GIFs, and JSON.")
    p.add_argument("--no-show", action="store_true", help="Headless mode (suppresses GUI windows even for --replay).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Use headless Agg backend whenever we do not need an interactive replay window
    need_live_replay_gui = bool(args.replay and not args.save_gif and not args.no_show)
    if not need_live_replay_gui or not os.environ.get("DISPLAY"):
        _ensure_headless_backend()

    # Load explicit YAML if provided; otherwise allow graceful offline `.npz` fallback
    if args.config is not None:
        cfg.load_config(args.config)
        viz._refresh_palette()
    elif not cfg.RAW_CONFIG:
        found = cfg.find_yaml_config_path()
        if found is not None and found.is_file():
            cfg.load_config(found)
            viz._refresh_palette()

    log_dir = args.log_dir if args.log_dir is not None else cfg.DEFAULT_LOG_DIR

    if args.list:
        runs = discover_available_runs(log_dir)
        if not runs:
            print(f"No Lab 5 `.npz` archives found in '{log_dir}'.")
            return
        for i, r in enumerate(runs, 1):
            print(
                f"[{i}] {r['filename']} | recorded={r['recorded_states']} | "
                f"connected_replay={r['can_connected_replay']} | T={r['duration_s']:.1f}s | {r['stop_reason']}"
            )
        return

    non_interactive = any([args.state is not None, args.overall, args.replay, args.save_plots, args.save_gif])
    if not non_interactive:
        run_interactive_menu(log_dir, args.out_dir)
        return

    if args.file is not None:
        npz_path = args.file
        info = inspect_npz_metadata(npz_path)
        if info is None:
            print(f"Error: '{npz_path}' is not a valid Lab 5 `.npz` archive.", file=sys.stderr)
            sys.exit(1)
    else:
        runs = discover_available_runs(log_dir)
        if not runs:
            print(f"Error: no `.npz` archives found in '{log_dir}'.", file=sys.stderr)
            sys.exit(1)
        info = runs[0]
        npz_path = info["filepath"]

    run_out_dir = os.path.join(args.out_dir, info["run_id"])
    os.makedirs(run_out_dir, exist_ok=True)
    saved_outputs: List[Tuple[str, str]] = []

    # 1. Per-state performance analysis & saved PNG (always saved headlessly, never popped up)
    if args.state is not None:
        rep = analyze_state(npz_path, args.state)
        print_state_report(rep)
        if rep.get("available", False):
            sp = os.path.join(run_out_dir, f"analysis_S{args.state}.png")
            fig = viz.plot_state_analysis(npz_path, args.state, save_path=sp, show=False)
            viz.plt.close(fig)
            saved_outputs.append((f"State S{args.state} Figure", sp))

    # 2. Overall mission completion & failure-point analysis (always saved headlessly)
    if args.overall or (args.state is None and args.save_plots):
        ov = analyze_mission_overall(npz_path)
        print_overall_report(ov)
        ov_png = os.path.join(run_out_dir, "analysis_overall_mission.png")
        fig = viz.plot_overall_mission_summary(npz_path, save_path=ov_png, show=False)
        viz.plt.close(fig)
        saved_outputs.append(("Overall Summary Figure", ov_png))

        if args.save_plots:
            for s_id in info["recorded_states"]:
                if args.state is not None and int(s_id) == int(args.state):
                    continue  # Already saved in step 1
                sp = os.path.join(run_out_dir, f"analysis_S{s_id}.png")
                fig_s = viz.plot_state_analysis(npz_path, s_id, save_path=sp, show=False)
                viz.plt.close(fig_s)
                saved_outputs.append((f"State S{s_id} Figure", sp))

        jpath = os.path.join(run_out_dir, "mission_report.json")
        with open(jpath, "w", encoding="utf-8") as jf:
            json.dump(ov, jf, indent=2)
        saved_outputs.append(("JSON KPI Report", jpath))

    # 3. Animated replay (GIF export, or interactive GUI with automatic GIF fallback if headless)
    if args.replay or args.save_gif:
        s_filter = args.state
        if s_filter is None and not info["can_connected_replay"] and len(info["recorded_states"]) == 1:
            s_filter = info["recorded_states"][0]
        elif s_filter is None and not info["can_connected_replay"] and len(info["recorded_states"]) > 1:
            print(
                f"Warning: recorded states {info['recorded_states']} are non-contiguous; "
                "replaying full recorded timeline as-is."
            )
        gif_tag = f"replay_S{s_filter}.gif" if s_filter is not None else "replay_overall.gif"
        gif_out = os.path.join(run_out_dir, gif_tag)

        if args.save_gif or args.no_show or not os.environ.get("DISPLAY"):
            _ensure_headless_backend()
            viz.replay_mission_animation(
                npz_path,
                state_filter=s_filter,
                stride=args.stride,
                fps=args.fps,
                save_gif_path=gif_out,
                show=False,
            )
            saved_outputs.append(("Replay Animation GIF", gif_out))
        else:
            try:
                viz.replay_mission_animation(
                    npz_path,
                    state_filter=s_filter,
                    stride=args.stride,
                    fps=args.fps,
                    save_gif_path=None,
                    show=True,
                )
            except Exception as exc:
                print(f"Interactive replay window unavailable ({exc}); exporting GIF instead...")
                _ensure_headless_backend()
                viz.replay_mission_animation(
                    npz_path,
                    state_filter=s_filter,
                    stride=args.stride,
                    fps=args.fps,
                    save_gif_path=gif_out,
                    show=False,
                )
                saved_outputs.append(("Replay Animation GIF", gif_out))

    # 4. Prominent green summary telling students exactly where every saved file is located
    _print_saved_files(saved_outputs)


if __name__ == "__main__":
    main()
