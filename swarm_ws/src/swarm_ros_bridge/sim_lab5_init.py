#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab5_init.py
Location:           <swarm_ws>/src/swarm_ros_bridge/sim_lab5_init.py
Description:        Lab 5 initialization & YAML configuration generator for
                    Post-Disaster Search & Rescue Heterogeneous MARS.

                    Consistent with previous lab sessions:
                      1. Run this script once (or whenever you edit scenario /
                         arena / robot / default framework parameters) to
                         validate all constraints and generate:
                             <swarm_ws>/sim_lab5_config.yml
                      2. Launch the ROS 2 simulation (`sim_lab5.launch.py`) or
                         offline replay (`sim_lab5_replay.py`), which load the
                         generated YAML file directly.

                    Usage:
                      # Generate default config in <swarm_ws>/sim_lab5_config.yml
                      python3 src/swarm_ros_bridge/sim_lab5_init.py

                      # Generate config pre-selected for a single state (e.g. Part 1)
                      python3 src/swarm_ros_bridge/sim_lab5_init.py --active-states "1"

                      # Generate config to a custom path
                      python3 src/swarm_ros_bridge/sim_lab5_init.py -o my_lab5.yml

Author:             Fatemeh Rekabi Bana
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
===============================================================================
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import yaml  # Standard in ROS 2 Humble (python3-yaml)
except ImportError:
    yaml = None


# ==============================================================================
# 0. Workspace & Package Path Conventions
# ==============================================================================
PACKAGE_NAME: str = "swarm_ros_bridge"
DEFAULT_YAML_FILENAME: str = "sim_lab5_config.yml"


def resolve_default_yaml_path() -> Path:
    """
    Resolve `<swarm_ws>/sim_lab5_config.yml` relative to this script's location.
    Expected layout: `<swarm_ws>/src/swarm_ros_bridge/sim_lab5_init.py`.
    Falls back to current working directory if run outside a ROS 2 workspace.
    """
    script_dir = Path(__file__).resolve().parent
    if script_dir.parent.name == "src":
        return script_dir.parent.parent / DEFAULT_YAML_FILENAME
    return Path.cwd() / DEFAULT_YAML_FILENAME


# ==============================================================================
# 1. Mission Timing, Logging & Execution Defaults
# ==============================================================================
DT: float = 0.10                      # Global simulation & control tick (10 Hz)
CONSENSUS_EVERY_N_STEPS: int = 2      # Consensus/fusion cadence: 0.20 s (5 Hz)
DT_CONSENSUS: float = round(DT * CONSENSUS_EVERY_N_STEPS, 6)

T_MAX: float = 180.0                  # Full mission horizon (s)
DEFAULT_SEED: int = 42
VIZ_UPDATE_HZ: float = 3.0            # Throttled live viz rate (X11 friendly)
DEFAULT_LOG_DIR: str = "lab5_logs"

# Standalone test horizons (s) when a single state is run in isolation
STATE_STANDALONE_HORIZON: Dict[int, float] = {
    1: 60.0,   # S1: Deployment & Consensus (nominal confirmation ~39 s)
    2: 90.0,   # S2: Distributed Area Exploration
    3: 60.0,   # S3: Target Verification & Data-Mule Reporting
    4: 60.0,   # S4: Mobile Recharging & Safety Loop
    5: 40.0,   # S5: Coordinated Recall & Guided Flocking (nominal ~21.5 s)
}


# ==============================================================================
# 2. Operational State Definitions & Priority Rules
# ==============================================================================
STATE_S1: int = 1
STATE_S2: int = 2
STATE_S3: int = 3
STATE_S4: int = 4
STATE_S5: int = 5
STATE_DONE: int = 6

VALID_MISSION_STATES: List[int] = [
    STATE_S1, STATE_S2, STATE_S3, STATE_S4, STATE_S5
]

STATE_NAMES: Dict[int, str] = {
    STATE_S1:   "S1: Deployment & Backbone",
    STATE_S2:   "S2: Area Exploration",
    STATE_S3:   "S3: Target Verification",
    STATE_S4:   "S4: Mobile Recharging",
    STATE_S5:   "S5: Completion & Recall",
    STATE_DONE: "Mission Complete",
}

STATE_SHORT_NAMES: Dict[int, str] = {
    STATE_S1:   "S1",
    STATE_S2:   "S2",
    STATE_S3:   "S3",
    STATE_S4:   "S4",
    STATE_S5:   "S5",
    STATE_DONE: "DONE",
}

# Hierarchical preemption priority on Type 2 scouts (higher number = higher priority)
T2_STATE_PRIORITY: Dict[int, int] = {
    STATE_S4: 5,  # Safety / Battery survival preempts all other active tasks
    STATE_S5: 4,  # Global Recall overrides exploration & new inspections
    STATE_S3: 3,  # Target verification / data-mule upload overrides search
    STATE_S2: 2,  # Nominal area exploration
    STATE_S1: 1,  # Waiting at Base / staging during backbone deployment
}


# ==============================================================================
# 3. Environment & Post-Disaster Warehouse Arena
# ==============================================================================
ARENA_W: float = 24.0                 # m (East-West length)
ARENA_H: float = 16.0                 # m (South-North width)
ARENA_AREA: float = ARENA_W * ARENA_H # 384.0 m^2

# Coverage evaluation grid (consistent with Lab 1)
GRID_RES: float = 0.50                # m per cell
GRID_NX: int = int(round(ARENA_W / GRID_RES))  # 48 columns
GRID_NY: int = int(round(ARENA_H / GRID_RES))  # 32 rows

# Fixed Base Station (Command Post) at Western Entrance
BASE_POS: List[float] = [1.0, 8.0]
BASE_DEDUP_RADIUS: float = 2.0        # m (target deduplication cluster radius)
BASE_ARRIVAL_RADIUS: float = 2.8      # m (safe S5 staging arc outside Base)
BASE_T1_DOCK_RADIUS: float = 3.2      # m (T1 final recall arrival threshold)

# Static structural debris obstacles: list of [x, y, radius] in meters
OBSTACLES: List[List[float]] = [
    [6.0,  3.8, 1.05],
    [10.0, 12.2, 1.15],
    [13.2, 4.4, 1.10],
    [17.2, 12.9, 1.10],
    [21.4, 5.6, 1.05],
]

# Thermal targets: 4 genuine survivors (I_peak = 1.00) + 1 weak decoy (I_peak = 0.40)
# Gaussian field: I(r) = peak * exp(-r^2 / (2 * sigma^2)) for r <= R_s2 = 1.50 m
THERMAL_SOURCES: List[Dict[str, Any]] = [
    {"id": "SURV_1",  "pos": [5.4, 13.2],  "peak": 1.00, "sigma": 0.95, "is_survivor": True},
    {"id": "SURV_2",  "pos": [13.2, 13.8], "peak": 1.00, "sigma": 0.95, "is_survivor": True},
    {"id": "SURV_3",  "pos": [20.2, 11.4], "peak": 1.00, "sigma": 0.95, "is_survivor": True},
    {"id": "SURV_4",  "pos": [21.8, 2.3],  "peak": 1.00, "sigma": 0.95, "is_survivor": True},
    {"id": "DECOY_1", "pos": [9.4, 4.8],   "peak": 0.40, "sigma": 0.95, "is_survivor": False},
]

NUM_SURVIVORS: int = sum(1 for src in THERMAL_SOURCES if src["is_survivor"])
NUM_DECOYS: int = sum(1 for src in THERMAL_SOURCES if not src["is_survivor"])


# ==============================================================================
# 4. Heterogeneous Fleet Identity, Pairing & Hardware Specifications
# ==============================================================================
T1_IDS: List[str] = ["T1R1", "T1R2", "T1R3"]
T2_IDS: List[str] = ["T2R1", "T2R2", "T2R3", "T2R4", "T2R5", "T2R6"]
ALL_ROBOT_IDS: List[str] = T1_IDS + T2_IDS

N_TYPE1: int = len(T1_IDS)            # 3 Support & Relay UGVs
N_TYPE2: int = len(T2_IDS)            # 6 Agile Thermal Scouts
N_TOTAL: int = len(ALL_ROBOT_IDS)     # 9 Agent Nodes (+ 1 sim_node = 10 ROS 2 nodes)

# Deterministic 2:1 static sector pairing (from Lecture 8-9 S1 design)
PAIRING_T1_TO_T2: Dict[str, List[str]] = {
    "T1R1": ["T2R1", "T2R2"],
    "T1R2": ["T2R3", "T2R4"],
    "T1R3": ["T2R5", "T2R6"],
}
PAIRING_T2_TO_T1: Dict[str, str] = {
    t2_id: t1_id
    for t1_id, t2_pair in PAIRING_T1_TO_T2.items()
    for t2_id in t2_pair
}

# Initial north/south half-sector split sign per paired scout (+1 north, -1 south)
SCOUT_SECTOR_SIGN: Dict[str, float] = {
    "T2R1": +1.0, "T2R2": -1.0,
    "T2R3": +1.0, "T2R4": -1.0,
    "T2R5": +1.0, "T2R6": -1.0,
}

# Type 1: Heavy Support, Relay & Mobile Charging UGVs
TYPE1_SPECS: Dict[str, Any] = {
    "agent_type":      1,
    "v_max":           0.35,   # m/s
    "comm_range":      12.0,   # m (long-range backbone radio)
    "safe_relay_dist": 9.0,    # m (0.75 * comm_range link margin)
    "battery_max":     300.0,  # s (exceeds T_MAX = 180 s)
    "drain_move_rate": 1.0,    # s/s
    "drain_idle_rate": 0.2,    # s/s
    "charge_radius":   1.20,   # m (mobile charging dock pad radius)
    "charge_time":     5.0,    # s (full recharge duration for Type 2)
    "charge_capacity": 1,      # concurrent scouts on pad (second yields outside)
    "d_min":           1.50,   # m (minimum inter-robot safety separation)
    "body_radius":     0.45,   # m (for physical collision checks)
}

# Type 2: Agile Thermal Scouts
TYPE2_SPECS: Dict[str, Any] = {
    "agent_type":      2,
    "v_max":           1.20,   # m/s (3.4x faster than Type 1)
    "comm_range":      4.0,    # m (short-range peer & upload radio)
    "sensor_range":    1.50,   # m (thermal & coverage footprint radius)
    "battery_max":     30.0,   # s active motion endurance
    "drain_move_rate": 1.0,    # s/s while moving
    "drain_idle_rate": 0.15,   # s/s while paused in S3 inspection
    "charge_rate":     6.0,    # s/s inside Type 1 dock (30 s / 5 s)
    "tether_radius":   8.50,   # m (nominal operational tether around anchor)
    "d_min":           0.80,   # m (minimum inter-scout safety separation)
    "body_radius":     0.28,   # m (for physical collision checks)
}


# ==============================================================================
# 5. Interaction Framework Parameters (Defaults + 1-3 Tunable Knobs per Alg)
# ==============================================================================
T1_TARGET_TRIANGLE: Dict[str, List[float]] = {
    "T1R1": [8.5,  8.0],
    "T1R2": [15.0, 10.9],
    "T1R3": [16.8, 5.1],
}

T1_STAGING_CENTER: List[float] = [4.1, 8.0]
T1_STAGING_RADIUS: float = 1.30
T1_STAGING_ANGLES_DEG: Dict[str, float] = {
    "T1R1": 180.0,
    "T1R2":  60.0,
    "T1R3": -60.0,
}

# S1a: T1 Leader-Follower Pinning Formation Control (tunables: k_p, k_f, d_col)
S1_FORMATION_PARAMS: Dict[str, float] = {
    "k_p":         0.60,
    "k_f":         0.50,
    "d_col":       1.60,
    "k_col":       0.90,
    "d_obs":       1.35,
    "k_obs":       1.25,
    "obs_tangent": 0.35,
}

# S1b: T1 Dynamic Average Consensus (tunables: alpha, beta, c_th)
S1_CONSENSUS_PARAMS: Dict[str, float] = {
    "alpha": 0.28,
    "beta":  0.10,
    "c_th":  0.92,
    "eps_p": 0.20,
}

# S2: Distributed Area Exploration (T2: tether_radius, w_repel, w_frontier; T1: k_shift, d_safe_link)
S2_EXPLORATION_PARAMS: Dict[str, float] = {
    "tether_radius":    8.50,
    "w_repel":          1.40,
    "w_frontier":       1.00,
    "k_shift":          0.18,
    "d_safe_link":      9.00,
    "d_repel":          3.50,
    "w_tether":         2.20,
    "w_obs":            1.50,
    "d_obs":            1.15,
    "heading_jitter":   0.22,
    "max_anchor_drift": 1.80,
    "frontier_hold_s":  3.0,
}

# S3: Target Inspection, Verification & Reporting (tunables: i_inspect, i_confirm, tau_verify; dedup_radius)
S3_VERIFICATION_PARAMS: Dict[str, float] = {
    "i_inspect":        0.35,
    "i_confirm":        0.65,
    "tau_verify":       2.00,
    "dedup_radius":     BASE_DEDUP_RADIUS,
    "upload_range":     float(TYPE2_SPECS["comm_range"]),
    "local_ignore_rad": 2.20,
    "k_mule":           1.20,
}

# S4: Mobile Recharging & Safety Loop (tunables: e_rth_pct, e_exit_pct, use_dynamic_rth; queue_radius, w_yield; redirect_load_th)
S4_RECHARGING_PARAMS: Dict[str, Any] = {
    "e_rth_pct":        0.35,
    "e_exit_pct":       0.95,
    "use_dynamic_rth":  True,
    "detour_factor":    1.30,
    "dock_buffer_s":    2.00,
    "r_charge":         float(TYPE1_SPECS["charge_radius"]),
    "queue_radius":     2.20,
    "w_yield":          1.80,
    "redirect_load_th": 2,
}

# S5: Mission Completion & Guided Flocking Recall (T2: w_sep, w_ali, w_goal; T1/Base: recall_tx_range, t_recall_margin, t1_retract_speed)
S5_FLOCKING_PARAMS: Dict[str, float] = {
    "w_sep":            2.60,
    "w_ali":            0.60,
    "w_goal":           1.00,
    "recall_tx_range":  8.50,
    "t_recall_margin":  25.0,
    "w_coh":            0.25,
    "d_sep":            2.00,
    "w_obs":            1.50,
    "d_obs":            1.25,
    "tau_v":            0.85,
    "r_arrive":         BASE_ARRIVAL_RADIUS,
    "t1_retract_speed": 0.35,
}

# Aggregated Transition Configuration
TRANSITION_CONFIG: Dict[str, Any] = {
    "s1_to_s2_c_th":          S1_CONSENSUS_PARAMS["c_th"],
    "s2_to_s3_i_inspect":     S3_VERIFICATION_PARAMS["i_inspect"],
    "s3_confirm_i_thresh":    S3_VERIFICATION_PARAMS["i_confirm"],
    "s2_or_s3_to_s4_e_rth":   S4_RECHARGING_PARAMS["e_rth_pct"],
    "s4_to_s2_e_exit":        S4_RECHARGING_PARAMS["e_exit_pct"],
    "s2_to_s5_targets_req":   NUM_SURVIVORS,
    "s2_to_s5_time_trigger":  T_MAX - S5_FLOCKING_PARAMS["t_recall_margin"],
    "s5_complete_all_docked": True,
}


# ==============================================================================
# 6. ROS 2 Topic & Frame Conventions (Zero Custom .msg Dependency)
# ==============================================================================
ROS_NAMESPACE: str = "/lab5"

ROS_TOPICS: Dict[str, str] = {
    "sim_status":     f"{ROS_NAMESPACE}/sim_status",
    "perception_fmt": f"{ROS_NAMESPACE}/robot/{{rid}}/perception",
    "cmd_vel_fmt":    f"{ROS_NAMESPACE}/robot/{{rid}}/cmd_vel",
    "comm_out_fmt":   f"{ROS_NAMESPACE}/robot/{{rid}}/comm_out",
}


# ==============================================================================
# 7. Strict Light-Mode Visualisation Palette (All Text Dark, Fonts > 12 pt)
# ==============================================================================
VIZ_STYLE: Dict[str, Any] = {
    "font_family":   "DejaVu Sans",
    "font_title":    15.0,
    "font_subtitle": 13.2,
    "font_label":    12.8,
    "font_tick":     12.2,
    "font_legend":   12.2,
    "font_annot":    12.2,
    "ink": {
        "black":  "#0B1220",
        "navy":   "#0F172A",
        "slate":  "#1E293B",
        "gray":   "#334155",
        "blue":   "#0C4A6E",
        "teal":   "#0F766E",
        "green":  "#064E3B",
        "amber":  "#78350F",
        "red":    "#7F1D1D",
        "purple": "#3B0764",
    },
    "fill": {
        "white":       "#FFFFFF",
        "bg":          "#F8FAFC",
        "strip":       "#F1F5F9",
        "obstacle":    "#E2E8F0",
        "blue_soft":   "#F0F9FF",
        "blue_hdr":    "#DBEAFE",
        "teal_soft":   "#F0FDFA",
        "teal_hdr":    "#CCFBF1",
        "green_soft":  "#ECFDF5",
        "green_hdr":   "#D1FAE5",
        "amber_soft":  "#FFFBEB",
        "amber_hdr":   "#FEF3C7",
        "red_soft":    "#FEF2F2",
        "red_hdr":     "#FEE2E2",
        "purple_soft": "#FAF5FF",
        "purple_hdr":  "#EDE9FE",
        "heat_outer":  "#FFEDD5",
        "heat_inner":  "#FDBA74",
        "decoy":       "#FEF9C3",
    },
}


# ==============================================================================
# 8. Helper Functions: Thermal Field, State Parsing & Preset Initial Conditions
# ==============================================================================
def evaluate_thermal_field(pos: np.ndarray, sensor_range: float = float(TYPE2_SPECS["sensor_range"])) -> float:
    """Return normalized scalar thermal reading I in [0, 1] at 2D position `pos`."""
    p = np.asarray(pos, dtype=float)
    reading = 0.0
    for src in THERMAL_SOURCES:
        d = float(np.linalg.norm(p - np.asarray(src["pos"], dtype=float)))
        if d <= sensor_range:
            val = float(src["peak"]) * math.exp(-(d * d) / (2.0 * float(src["sigma"]) ** 2))
            if val > reading:
                reading = val
    return float(np.clip(reading, 0.0, 1.0))


def parse_active_states(raw: Sequence[int] | str) -> List[int]:
    """Parse and validate `active_states` into a sorted, deduplicated list."""
    if isinstance(raw, str):
        cleaned = raw.strip().strip("[]()")
        if not cleaned:
            raise ValueError("active_states cannot be empty.")
        parsed = [int(tok.strip()) for tok in cleaned.split(",") if tok.strip()]
    else:
        parsed = [int(s) for s in raw]

    unique_sorted = sorted(set(parsed))
    if not unique_sorted:
        raise ValueError("active_states must contain at least one state in {1, 2, 3, 4, 5}.")
    invalid = [s for s in unique_sorted if s not in VALID_MISSION_STATES]
    if invalid:
        raise ValueError(f"Invalid state IDs {invalid}; valid states are {VALID_MISSION_STATES}.")
    return unique_sorted


def is_contiguous_state_chain(active_states: Sequence[int]) -> bool:
    """True if `active_states` forms a contiguous block (e.g., [1,2,3] or [2,3,4])."""
    states = sorted(set(active_states))
    return states == list(range(states[0], states[-1] + 1))


def _t1_staging_positions() -> Dict[str, List[float]]:
    cx, cy = T1_STAGING_CENTER
    out: Dict[str, List[float]] = {}
    for rid, deg in T1_STAGING_ANGLES_DEG.items():
        rad = math.radians(deg)
        out[rid] = [
            round(cx + T1_STAGING_RADIUS * math.cos(rad), 4),
            round(cy + T1_STAGING_RADIUS * math.sin(rad), 4),
        ]
    return out


def _t2_base_staging_positions() -> Dict[str, List[float]]:
    """Collision-free parking arc near BASE for Type 2 scouts during S1."""
    return {
        "T2R1": [1.6, 11.4],
        "T2R2": [2.6, 10.6],
        "T2R3": [1.6,  9.7],
        "T2R4": [1.6,  6.3],
        "T2R5": [2.6,  5.4],
        "T2R6": [1.6,  4.6],
    }


def get_preset_initial_conditions(active_states: Sequence[int] | str) -> Dict[str, Any]:
    """
    Construct physically valid, obstacle-free initial conditions (plain YAML-safe
    lists/dicts) tailored to the selected `active_states`.
    """
    states = parse_active_states(active_states)
    start_state = states[0]

    batteries: Dict[str, float] = {rid: float(TYPE1_SPECS["battery_max"]) for rid in T1_IDS}
    batteries.update({rid: float(TYPE2_SPECS["battery_max"]) for rid in T2_IDS})

    headings: Dict[str, float] = {rid: 0.0 for rid in ALL_ROBOT_IDS}
    velocities: Dict[str, List[float]] = {rid: [0.0, 0.0] for rid in ALL_ROBOT_IDS}
    t1_consensus: Dict[str, float] = {rid: 0.0 for rid in T1_IDS}
    reported_targets: List[Dict[str, Any]] = []
    recall_active: bool = False

    if start_state == STATE_S1:
        positions = {**_t1_staging_positions(), **_t2_base_staging_positions()}
        robot_states = {rid: STATE_S1 for rid in ALL_ROBOT_IDS}
        scenario_note = "S1 start: T1R1-T1R3 in circular staging ring; T2R1-T2R6 staged near BASE."

    elif start_state == STATE_S2:
        positions = {
            **copy.deepcopy(T1_TARGET_TRIANGLE),
            "T2R1": [7.0, 10.6],
            "T2R2": [7.4,  5.6],
            "T2R3": [13.4, 12.2],
            "T2R4": [15.8,  9.0],
            "T2R5": [15.2,  6.8],
            "T2R6": [18.4,  3.6],
        }
        headings.update({
            "T2R1": round(math.radians(115.0), 4),  "T2R2": round(math.radians(-110.0), 4),
            "T2R3": round(math.radians(45.0), 4),   "T2R4": round(math.radians(-20.0), 4),
            "T2R5": round(math.radians(15.0), 4),   "T2R6": round(math.radians(-45.0), 4),
        })
        robot_states = {rid: STATE_S2 for rid in ALL_ROBOT_IDS}
        t1_consensus = {rid: 1.0 for rid in T1_IDS}
        scenario_note = "S2 start: T1R1-T1R3 locked in triangle; T2R1-T2R6 exploring assigned sectors."

    elif start_state == STATE_S3:
        positions = {
            **copy.deepcopy(T1_TARGET_TRIANGLE),
            "T2R1": [6.2, 12.6],
            "T2R2": [9.2,  5.8],
            "T2R3": [13.6, 12.9],
            "T2R4": [10.3, 4.7],
            "T2R5": [19.6, 10.8],
            "T2R6": [21.1,  3.0],
        }
        headings.update({
            "T2R1": round(math.radians(140.0), 4), "T2R2": round(math.radians(-80.0), 4),
            "T2R3": round(math.radians(110.0), 4), "T2R4": round(math.radians(175.0), 4),
            "T2R5": round(math.radians(45.0), 4),  "T2R6": round(math.radians(-45.0), 4),
        })
        robot_states = {rid: STATE_S2 for rid in ALL_ROBOT_IDS}
        t1_consensus = {rid: 1.0 for rid in T1_IDS}
        scenario_note = "S3 standalone start: Scouts positioned near all 4 survivors & 1 weak decoy."

    elif start_state == STATE_S4:
        positions = {
            **copy.deepcopy(T1_TARGET_TRIANGLE),
            "T2R1": [5.2, 10.8],
            "T2R2": [8.5,  3.6],
            "T2R3": [12.8,  9.2],
            "T2R4": [18.4, 10.0],
            "T2R5": [19.8,  7.4],
            "T2R6": [14.4,  2.2],
        }
        bmax2 = float(TYPE2_SPECS["battery_max"])
        batteries.update({
            "T2R1": round(0.34 * bmax2, 3),
            "T2R2": round(0.55 * bmax2, 3),
            "T2R3": round(0.33 * bmax2, 3),
            "T2R4": round(0.35 * bmax2, 3),
            "T2R5": round(0.34 * bmax2, 3),
            "T2R6": round(0.44 * bmax2, 3),
        })
        robot_states = {rid: STATE_S2 for rid in ALL_ROBOT_IDS}
        t1_consensus = {rid: 1.0 for rid in T1_IDS}
        scenario_note = "S4 standalone start: Staggered low scout batteries trigger docking & queueing."

    else:  # STATE_S5
        positions = {
            **copy.deepcopy(T1_TARGET_TRIANGLE),
            "T2R1": [17.5, 10.6],
            "T2R2": [19.6,  9.2],
            "T2R3": [15.4,  8.3],
            "T2R4": [20.2,  3.8],
            "T2R5": [18.0,  6.0],
            "T2R6": [13.8, 11.6],
        }
        init_angs = {
            "T2R1": math.radians(55.0),   "T2R2": math.radians(-40.0),
            "T2R3": math.radians(110.0),  "T2R4": math.radians(-10.0),
            "T2R5": math.radians(-120.0), "T2R6": math.radians(75.0),
        }
        v_cruise = 0.85 * float(TYPE2_SPECS["v_max"])
        for rid, ang in init_angs.items():
            headings[rid] = round(ang, 4)
            velocities[rid] = [round(v_cruise * math.cos(ang), 4), round(v_cruise * math.sin(ang), 4)]
        robot_states = {rid: STATE_S5 for rid in ALL_ROBOT_IDS}
        t1_consensus = {rid: 1.0 for rid in T1_IDS}
        reported_targets = [
            {"id": s["id"], "pos": list(s["pos"]), "peak": float(s["peak"]), "t_reported": 0.0}
            for s in THERMAL_SOURCES if s["is_survivor"]
        ]
        recall_active = True
        scenario_note = "S5 standalone start: 4/4 survivors verified; RECALL triggers Guided Flocking return."

    enable_battery_drain = (STATE_S4 in states) or (states == [STATE_S5])
    max_time = float(STATE_STANDALONE_HORIZON[states[0]]) if len(states) == 1 else float(T_MAX)

    return {
        "active_states":        list(states),
        "start_state":          int(start_state),
        "is_contiguous":        bool(is_contiguous_state_chain(states)),
        "positions":            positions,
        "velocities":           velocities,
        "headings":             headings,
        "batteries":            batteries,
        "states":               robot_states,
        "t1_consensus":         t1_consensus,
        "reported_targets":     reported_targets,
        "recall_active":        bool(recall_active),
        "enable_battery_drain": bool(enable_battery_drain),
        "recommended_max_time": float(max_time),
        "scenario_note":        scenario_note,
    }


# ==============================================================================
# 9. Complete YAML Payload Builder & Safe Writer
# ==============================================================================
def build_yaml_config_dict(
    active_states: Sequence[int] | str = (1, 2, 3, 4, 5),
    max_time: Optional[float] = None,
    seed: int = DEFAULT_SEED,
    log_dir: str = DEFAULT_LOG_DIR,
) -> Dict[str, Any]:
    """
    Build the complete YAML configuration dictionary consumed by all Lab 5
    ROS 2 nodes, libraries, launch file, and replay tool.

    Includes pre-computed `preset_initial_conditions` for all 5 starting states
    (1..5) so students can switch `active_states` at launch time without
    regenerating the YAML file, while also recording the default run settings.
    """
    states = parse_active_states(active_states)
    default_ic = get_preset_initial_conditions(states)
    chosen_horizon = float(max_time) if (max_time is not None and max_time > 0.0) else float(default_ic["recommended_max_time"])

    presets_by_start: Dict[int, Dict[str, Any]] = {
        st: get_preset_initial_conditions([st]) for st in VALID_MISSION_STATES
    }

    return {
        "meta": {
            "lab":          "Lab 5 - Post-Disaster SAR Heterogeneous MARS",
            "package_name": PACKAGE_NAME,
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "schema_ver":   1,
        },
        "mission": {
            "dt":                       DT,
            "consensus_every_n_steps":  CONSENSUS_EVERY_N_STEPS,
            "dt_consensus":             DT_CONSENSUS,
            "t_max":                    T_MAX,
            "default_seed":             int(seed),
            "viz_update_hz":            VIZ_UPDATE_HZ,
            "default_log_dir":          str(log_dir),
            "default_active_states":    states,
            "default_max_time":         chosen_horizon,
            "state_standalone_horizon": dict(STATE_STANDALONE_HORIZON),
        },
        "states": {
            "valid_mission_states": list(VALID_MISSION_STATES),
            "names":                dict(STATE_NAMES),
            "short_names":          dict(STATE_SHORT_NAMES),
            "t2_priority":          dict(T2_STATE_PRIORITY),
        },
        "environment": {
            "arena_w":             ARENA_W,
            "arena_h":             ARENA_H,
            "arena_area":          ARENA_AREA,
            "grid_res":            GRID_RES,
            "grid_nx":             GRID_NX,
            "grid_ny":             GRID_NY,
            "base_pos":            list(BASE_POS),
            "base_dedup_radius":   BASE_DEDUP_RADIUS,
            "base_arrival_radius": BASE_ARRIVAL_RADIUS,
            "base_t1_dock_radius": BASE_T1_DOCK_RADIUS,
            "obstacles":           [list(o) for o in OBSTACLES],
            "thermal_sources":     copy.deepcopy(THERMAL_SOURCES),
            "num_survivors":       NUM_SURVIVORS,
            "num_decoys":          NUM_DECOYS,
        },
        "fleet": {
            "t1_ids":            list(T1_IDS),
            "t2_ids":            list(T2_IDS),
            "all_robot_ids":     list(ALL_ROBOT_IDS),
            "n_type1":           N_TYPE1,
            "n_type2":           N_TYPE2,
            "n_total":           N_TOTAL,
            "pairing_t1_to_t2":  copy.deepcopy(PAIRING_T1_TO_T2),
            "pairing_t2_to_t1":  dict(PAIRING_T2_TO_T1),
            "scout_sector_sign": dict(SCOUT_SECTOR_SIGN),
            "type1_specs":       dict(TYPE1_SPECS),
            "type2_specs":       dict(TYPE2_SPECS),
        },
        "frameworks": {
            "t1_target_triangle":    copy.deepcopy(T1_TARGET_TRIANGLE),
            "t1_staging_center":     list(T1_STAGING_CENTER),
            "t1_staging_radius":     T1_STAGING_RADIUS,
            "t1_staging_angles_deg": dict(T1_STAGING_ANGLES_DEG),
            "s1_formation":          dict(S1_FORMATION_PARAMS),
            "s1_consensus":          dict(S1_CONSENSUS_PARAMS),
            "s2_exploration":        dict(S2_EXPLORATION_PARAMS),
            "s3_verification":       dict(S3_VERIFICATION_PARAMS),
            "s4_recharging":         dict(S4_RECHARGING_PARAMS),
            "s5_flocking":           dict(S5_FLOCKING_PARAMS),
            "transitions":           dict(TRANSITION_CONFIG),
        },
        "ros": {
            "package_name": PACKAGE_NAME,
            "namespace":    ROS_NAMESPACE,
            "topics":       dict(ROS_TOPICS),
        },
        "viz_style": copy.deepcopy(VIZ_STYLE),
        "preset_initial_conditions": presets_by_start,
    }


def _format_yaml_scalar(val: Any) -> str:
    """Fallback scalar formatter when PyYAML is not installed."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    return json.dumps(str(val))


def _dump_yaml_fallback(obj: Any, indent: int = 0) -> str:
    """Minimal pure-Python YAML emitter (used only if PyYAML is absent)."""
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        lines: List[str] = []
        for k, v in obj.items():
            key_str = str(k) if isinstance(k, (int, str)) else json.dumps(str(k))
            if isinstance(v, dict) and v:
                lines.append(f"{pad}{key_str}:")
                lines.append(_dump_yaml_fallback(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{key_str}: []")
                elif all(not isinstance(x, (dict, list)) for x in v):
                    inline = ", ".join(_format_yaml_scalar(x) for x in v)
                    lines.append(f"{pad}{key_str}: [{inline}]")
                elif all(isinstance(x, list) and all(not isinstance(y, (dict, list)) for y in x) for x in v):
                    lines.append(f"{pad}{key_str}:")
                    for row in v:
                        inline = ", ".join(_format_yaml_scalar(y) for y in row)
                        lines.append(f"{pad}  - [{inline}]")
                else:
                    lines.append(f"{pad}{key_str}:")
                    lines.append(_dump_yaml_fallback(v, indent + 2))
            else:
                lines.append(f"{pad}{key_str}: {_format_yaml_scalar(v)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        if not obj:
            return f"{pad}[]"
        lines = []
        for item in obj:
            if isinstance(item, dict) and item:
                items = list(item.items())
                k0, v0 = items[0]
                if isinstance(v0, list) and all(not isinstance(x, (dict, list)) for x in v0):
                    v0_str = "[" + ", ".join(_format_yaml_scalar(x) for x in v0) + "]"
                else:
                    v0_str = _format_yaml_scalar(v0)
                lines.append(f"{pad}- {k0}: {v0_str}")
                for k_rest, v_rest in items[1:]:
                    if isinstance(v_rest, list) and all(not isinstance(x, (dict, list)) for x in v_rest):
                        vr_str = "[" + ", ".join(_format_yaml_scalar(x) for x in v_rest) + "]"
                    else:
                        vr_str = _format_yaml_scalar(v_rest)
                    lines.append(f"{pad}  {k_rest}: {vr_str}")
            else:
                lines.append(f"{pad}- {_format_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_format_yaml_scalar(obj)}"


def generate_yaml_config(
    output_path: Optional[str | Path] = None,
    *,
    active_states: Sequence[int] | str = (1, 2, 3, 4, 5),
    max_time: Optional[float] = None,
    seed: int = DEFAULT_SEED,
    log_dir: str = DEFAULT_LOG_DIR,
    run_checks: bool = True,
) -> Path:
    """Validate all Lab 5 parameters and write `sim_lab5_config.yml`."""
    if run_checks:
        _run_self_checks()

    out = Path(output_path).expanduser().resolve() if output_path is not None else resolve_default_yaml_path()
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg_dict = build_yaml_config_dict(
        active_states=active_states,
        max_time=max_time,
        seed=seed,
        log_dir=log_dir,
    )

    header = (
        "# =============================================================================\n"
        "# Lab 5 Configuration File (Auto-generated by sim_lab5_init.py)\n"
        "# Package: swarm_ros_bridge | COMP4241 Robotics & Autonomous Systems\n"
        "# Re-generate via: python3 src/swarm_ros_bridge/sim_lab5_init.py\n"
        "# =============================================================================\n"
    )

    if yaml is not None:
        body = yaml.safe_dump(cfg_dict, sort_keys=False, default_flow_style=False, width=100)
    else:
        body = _dump_yaml_fallback(cfg_dict) + "\n"

    out.write_text(header + body, encoding="utf-8")
    return out


# ==============================================================================
# 10. Self-Test Verification (Geometry, Consensus Stability & All 5 Presets)
# ==============================================================================
def _run_self_checks() -> None:
    stab = 2.0 * S1_CONSENSUS_PARAMS["alpha"] + S1_CONSENSUS_PARAMS["beta"]
    assert stab < 1.0, f"Consensus stability violated: 2*alpha + beta = {stab:.3f} >= 1"

    base = np.array(BASE_POS, dtype=float)
    p1 = np.array(T1_TARGET_TRIANGLE["T1R1"], dtype=float)
    p2 = np.array(T1_TARGET_TRIANGLE["T1R2"], dtype=float)
    p3 = np.array(T1_TARGET_TRIANGLE["T1R3"], dtype=float)
    links = {
        "BASE-T1R1": float(np.linalg.norm(p1 - base)),
        "T1R1-T1R2": float(np.linalg.norm(p1 - p2)),
        "T1R1-T1R3": float(np.linalg.norm(p1 - p3)),
        "T1R2-T1R3": float(np.linalg.norm(p2 - p3)),
    }
    for name, d in links.items():
        assert d <= float(TYPE1_SPECS["safe_relay_dist"]), f"Link {name}={d:.2f} m > safe_relay_dist"

    for src in THERMAL_SOURCES:
        val = evaluate_thermal_field(np.array(src["pos"], dtype=float))
        if src["is_survivor"]:
            assert val >= S3_VERIFICATION_PARAMS["i_confirm"], f"{src['id']} reading too low: {val}"
        else:
            assert S3_VERIFICATION_PARAMS["i_inspect"] <= val < S3_VERIFICATION_PARAMS["i_confirm"], (
                f"{src['id']} reading {val} not in inspect-but-reject band"
            )

    for st in VALID_MISSION_STATES:
        ic = get_preset_initial_conditions([st])
        pos_map = ic["positions"]
        ids = list(ALL_ROBOT_IDS)
        for rid in ids:
            p = np.array(pos_map[rid], dtype=float)
            r_body = float(TYPE1_SPECS["body_radius"] if rid in T1_IDS else TYPE2_SPECS["body_radius"])
            assert r_body < p[0] < ARENA_W - r_body and r_body < p[1] < ARENA_H - r_body, (
                f"Preset S{st}: {rid} at {p} violates arena bounds"
            )
            for ox, oy, ro in OBSTACLES:
                clr = float(np.linalg.norm(p - np.array([ox, oy]))) - ro - r_body
                assert clr > 0.25, f"Preset S{st}: {rid} too close to obstacle ({ox},{oy}): clr={clr:.2f} m"
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                ri, rj = ids[i], ids[j]
                d = float(np.linalg.norm(np.array(pos_map[ri]) - np.array(pos_map[rj])))
                if ri in T1_IDS and rj in T1_IDS:
                    d_req = float(TYPE1_SPECS["d_min"])
                elif ri in T2_IDS and rj in T2_IDS:
                    d_req = float(TYPE2_SPECS["d_min"])
                else:
                    d_req = 1.0
                assert d >= d_req, f"Preset S{st}: {ri}-{rj} distance {d:.2f} m < {d_req:.2f} m"

    print("sim_lab5_init.py self-checks PASSED.")
    print(f"  Arena: {ARENA_W:.1f} x {ARENA_H:.1f} m ({GRID_NX}x{GRID_NY} grid) | Obstacles: {len(OBSTACLES)} | Survivors: {NUM_SURVIVORS}, Decoys: {NUM_DECOYS}")
    print("  Target triangle links: " + ", ".join(f"{k}={v:.2f} m" for k, v in links.items()))
    print(f"  Consensus stability: 2*alpha + beta = {stab:.2f} < 1.00")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Lab 5 YAML configuration file (`sim_lab5_config.yml`) in swarm_ws/."
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output YAML path (default: <swarm_ws>/sim_lab5_config.yml).",
    )
    parser.add_argument(
        "-s", "--active-states", default="1,2,3,4,5",
        help="Default active states stored in YAML (e.g. '1', '2', '1,2', '1,2,3,4,5').",
    )
    parser.add_argument(
        "--max-time", type=float, default=None,
        help="Optional simulation horizon override in seconds.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help="Default RNG seed for Type 2 scouts.",
    )
    parser.add_argument(
        "--log-dir", default=DEFAULT_LOG_DIR,
        help="Default directory for .npz mission archives.",
    )
    parser.add_argument(
        "--skip-checks", action="store_true",
        help="Skip parameter self-checks before writing YAML.",
    )
    args = parser.parse_args(argv)

    out_path = generate_yaml_config(
        output_path=args.output,
        active_states=args.active_states,
        max_time=args.max_time,
        seed=args.seed,
        log_dir=args.log_dir,
        run_checks=(not args.skip_checks),
    )
    print(f"  Generated YAML config: {out_path}")
    print(f"  Default active_states: {parse_active_states(args.active_states)} | Presets embedded: S1-S5")


if __name__ == "__main__":
    main()
