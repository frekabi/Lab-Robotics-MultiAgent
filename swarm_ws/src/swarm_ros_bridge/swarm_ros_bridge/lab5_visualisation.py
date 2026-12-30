#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               lab5_visualisation.py
Location:           <swarm_ws>/src/swarm_ros_bridge/swarm_ros_bridge/lab5_visualisation.py
Description:        Dedicated light-mode visualisation and performance-plotting
                    library for Lab 5 (Post-Disaster SAR Heterogeneous MARS).

                    Loads arena geometry, fleet specs, and light-mode styling
                    from `<swarm_ws>/sim_lab5_config.yml` via `lab5_config.py`,
                    with automatic fallback to embedded `meta["config_snapshot"]`
                    when inspecting `.npz` archives offline without the YAML.

                    Provides:
                      1. `draw_arena_state`: Shared 2D arena renderer (grid,
                         coverage map, debris, targets, T1R1-T1R3, T2R1-T2R6,
                         communication links, tether/dock rings, trails).
                      2. `LiveMissionVisualizer`: Real-time arena + KPI online
                         control panel used by `sim_node_lab5.py`.
                      3. `replay_mission_animation`: Interactive or GIF-export
                         mission replay from `.npz` archives (single state or
                         continuous multi-state) used by `sim_lab5_replay.py`.
                      4. `plot_s1_analysis` .. `plot_s5_analysis` and
                         `plot_state_analysis`: Dedicated 4-panel performance
                         figures for each operational state (S1-S5).
                      5. `plot_overall_mission_summary`: 4-panel executive
                         summary figure for complete/multi-state missions.

                    Design specifications:
                      - Strict light mode: ALL facecolors white or soft pastel
                      - ALL text strictly dark, high-contrast ink (accessible)
                      - ALL fonts strictly > 12 pt (12.1-15.4 pt) for scaling
                      - Tight framing with minimal blank space and zero overlaps

Author:             Fatemeh Rekabi Bana
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

try:
    from . import lab5_config as cfg
except ImportError:
    import lab5_config as cfg


# ==============================================================================
# 1. Global Strict Light-Mode Typography & Accessible Palette (Safe Defaults)
# ==============================================================================
_DEFAULT_VIZ_STYLE: Dict[str, Any] = {
    "font_family": "DejaVu Sans",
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

_DEFAULT_SHORT_NAMES: Dict[int, str] = {
    1: "S1", 2: "S2", 3: "S3", 4: "S4", 5: "S5", 6: "DONE"
}

# Display DPI kept compact (~1340x720 px) so X11/XQuartz/VcXsrv never clamps
# the GUI window and squashes fonts; saved PNGs still export at high SAVE_DPI.
DISPLAY_DPI: int = 88
SAVE_DPI: int = 220

INK: Dict[str, str] = dict(_DEFAULT_VIZ_STYLE["ink"])
FILL: Dict[str, str] = dict(_DEFAULT_VIZ_STYLE["fill"])
T1_COLORS: List[str] = []
T1_FILLS: List[str] = []
T2_COLORS: List[str] = []
T2_FILLS: List[str] = []
STATE_COLORS: Dict[int, str] = {}
STATE_FILLS: Dict[int, str] = {}


def _refresh_palette() -> None:
    """Sync module palette with `cfg.VIZ_STYLE` if loaded, else keep light-mode defaults."""
    global INK, FILL, T1_COLORS, T1_FILLS, T2_COLORS, T2_FILLS, STATE_COLORS, STATE_FILLS
    style = cfg.VIZ_STYLE if isinstance(cfg.VIZ_STYLE, dict) and "ink" in cfg.VIZ_STYLE else _DEFAULT_VIZ_STYLE
    plt.rcParams["font.sans-serif"] = style.get("font_family", "DejaVu Sans")
    plt.rcParams["font.family"] = "sans-serif"

    INK = {**_DEFAULT_VIZ_STYLE["ink"], **style.get("ink", {})}
    FILL = {**_DEFAULT_VIZ_STYLE["fill"], **style.get("fill", {})}

    T1_COLORS = [INK["blue"], INK["teal"], INK["purple"]]
    T1_FILLS  = [FILL["blue_hdr"], FILL["teal_hdr"], FILL["purple_hdr"]]

    T2_COLORS = [INK["blue"], INK["teal"], INK["green"], INK["amber"], INK["red"], INK["purple"]]
    T2_FILLS  = [FILL["blue_hdr"], FILL["teal_hdr"], FILL["green_hdr"],
                 FILL["amber_hdr"], FILL["red_hdr"], FILL["purple_hdr"]]

    STATE_COLORS = {
        cfg.STATE_S1:   INK["blue"],
        cfg.STATE_S2:   INK["teal"],
        cfg.STATE_S3:   INK["red"],
        cfg.STATE_S4:   INK["amber"],
        cfg.STATE_S5:   INK["green"],
        cfg.STATE_DONE: INK["slate"],
    }
    STATE_FILLS = {
        cfg.STATE_S1:   FILL["blue_hdr"],
        cfg.STATE_S2:   FILL["teal_hdr"],
        cfg.STATE_S3:   FILL["red_hdr"],
        cfg.STATE_S4:   FILL["amber_hdr"],
        cfg.STATE_S5:   FILL["green_hdr"],
        cfg.STATE_DONE: FILL["strip"],
    }


def _hydrate_cfg_from_snapshot(meta: Dict[str, Any]) -> None:
    """
    If `sim_lab5_config.yml` is unavailable during offline `.npz` inspection,
    populate `cfg` attributes from the `config_snapshot` embedded in `meta`.
    """
    if cfg.RAW_CONFIG:
        _refresh_palette()
        return
    try:
        cfg.load_config(None)
        _refresh_palette()
        return
    except FileNotFoundError:
        pass

    snap = meta.get("config_snapshot")
    if not isinstance(snap, dict):
        return

    cfg.DT = float(snap.get("dt", cfg.DT))
    cfg.T_MAX = float(snap.get("t_max", cfg.T_MAX))
    cfg.ARENA_W = float(snap.get("arena_w", cfg.ARENA_W))
    cfg.ARENA_H = float(snap.get("arena_h", cfg.ARENA_H))
    cfg.GRID_RES = float(snap.get("grid_res", cfg.GRID_RES))
    cfg.GRID_NX = int(snap.get("grid_nx", cfg.GRID_NX))
    cfg.GRID_NY = int(snap.get("grid_ny", cfg.GRID_NY))
    if "base_pos" in snap:
        cfg.BASE_POS = np.array(snap["base_pos"], dtype=float)
    if "obstacles" in snap:
        cfg.OBSTACLES = [(float(o[0]), float(o[1]), float(o[2])) for o in snap["obstacles"]]
    if "thermal_sources" in snap:
        cfg.THERMAL_SOURCES = list(snap["thermal_sources"])
        cfg.NUM_SURVIVORS = sum(1 for s in cfg.THERMAL_SOURCES if s.get("is_survivor", False))
        cfg.NUM_DECOYS = sum(1 for s in cfg.THERMAL_SOURCES if not s.get("is_survivor", False))
    if "t1_ids" in snap:
        cfg.T1_IDS = tuple(snap["t1_ids"])
        cfg.N_TYPE1 = len(cfg.T1_IDS)
    if "t2_ids" in snap:
        cfg.T2_IDS = tuple(snap["t2_ids"])
        cfg.N_TYPE2 = len(cfg.T2_IDS)
    cfg.ALL_ROBOT_IDS = cfg.T1_IDS + cfg.T2_IDS
    cfg.N_TOTAL = len(cfg.ALL_ROBOT_IDS)
    if "type1_specs" in snap:
        cfg.TYPE1_SPECS = dict(snap["type1_specs"])
    if "type2_specs" in snap:
        cfg.TYPE2_SPECS = dict(snap["type2_specs"])
    if "t1_target_triangle" in snap:
        cfg.T1_TARGET_TRIANGLE = {k: (float(v[0]), float(v[1])) for k, v in snap["t1_target_triangle"].items()}
    if "s1_formation" in snap:
        cfg.S1_FORMATION_PARAMS = dict(snap["s1_formation"])
    if "s1_consensus" in snap:
        cfg.S1_CONSENSUS_PARAMS = dict(snap["s1_consensus"])
    if "s2_exploration" in snap:
        cfg.S2_EXPLORATION_PARAMS = dict(snap["s2_exploration"])
    if "s3_verification" in snap:
        cfg.S3_VERIFICATION_PARAMS = dict(snap["s3_verification"])
        cfg.BASE_DEDUP_RADIUS = float(cfg.S3_VERIFICATION_PARAMS.get("dedup_radius", cfg.BASE_DEDUP_RADIUS))
    if "s4_recharging" in snap:
        cfg.S4_RECHARGING_PARAMS = dict(snap["s4_recharging"])
    if "s5_flocking" in snap:
        cfg.S5_FLOCKING_PARAMS = dict(snap["s5_flocking"])
        cfg.BASE_ARRIVAL_RADIUS = float(cfg.S5_FLOCKING_PARAMS.get("r_arrive", cfg.BASE_ARRIVAL_RADIUS))
    if not cfg.STATE_SHORT_NAMES:
        cfg.STATE_SHORT_NAMES = dict(_DEFAULT_SHORT_NAMES)
    _refresh_palette()


_refresh_palette()


def style_axes(ax: plt.Axes) -> None:
    """Apply consistent strict light-mode axis formatting (dark ink, >12 pt)."""
    ax.set_facecolor(FILL["white"])
    ax.grid(True, linestyle=":", color=INK["gray"], alpha=0.35, linewidth=0.9)
    ax.tick_params(labelsize=12.2, colors=INK["black"])
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_edgecolor(INK["navy"])
        sp.set_linewidth(1.8)


def load_npz_dict(npz_or_path: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load an `.npz` file path (or pre-loaded dict/NpzFile) and decode `meta_json`."""
    if isinstance(npz_or_path, (str, os.PathLike)):
        with np.load(npz_or_path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
    elif hasattr(npz_or_path, "files"):
        data = {k: npz_or_path[k] for k in npz_or_path.files}
    else:
        data = dict(npz_or_path)
    meta = json.loads(str(data["meta_json"])) if "meta_json" in data else {}
    _hydrate_cfg_from_snapshot(meta)
    return data, meta


def _boolean_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive-exclusive `(start, end)` index spans where `mask` is True."""
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


# ==============================================================================
# 2. Shared 2D Warehouse Arena Frame Renderer
# ==============================================================================
def draw_arena_state(
    ax: plt.Axes,
    positions: Dict[str, np.ndarray],
    velocities: Dict[str, np.ndarray],
    states: Dict[str, int],
    *,
    batteries: Optional[Dict[str, float]] = None,
    cov_grid: Optional[np.ndarray] = None,
    confirmed_targets: Optional[Sequence[Dict[str, Any]]] = None,
    trails: Optional[Dict[str, np.ndarray]] = None,
    show_tethers: bool = False,
    show_target_triangle: bool = True,
    show_arrival_zone: bool = False,
    compact: bool = False,
    footer_pill: Optional[str] = None,
) -> None:
    """
    Draw a single strict light-mode frame of the 24.0 m x 16.0 m SAR warehouse.
    All typography strictly > 12 pt in dark high-contrast ink.
    """
    ax.cla()
    ax.set_facecolor(FILL["bg"])
    ax.set_xlim(0.0, cfg.ARENA_W)
    ax.set_ylim(0.0, cfg.ARENA_H)
    ax.set_aspect("equal")
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel("x (m)", fontsize=12.6, fontweight="bold", color=INK["black"])
    ax.set_ylabel("y (m)", fontsize=12.6, fontweight="bold", color=INK["black"])
    ax.tick_params(labelsize=12.1, colors=INK["black"])
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    for sp in ax.spines.values():
        sp.set_edgecolor(INK["navy"])
        sp.set_linewidth(2.0)

    if cov_grid is not None:
        cov_img = np.zeros((cfg.GRID_NY, cfg.GRID_NX, 4), dtype=float)
        cov_img[cov_grid] = [0.60, 0.96, 0.89, 0.36]
        ax.imshow(
            cov_img,
            origin="lower",
            extent=[0.0, cfg.ARENA_W, 0.0, cfg.ARENA_H],
            interpolation="nearest",
            zorder=0,
        )

    for gx in np.arange(2.0, cfg.ARENA_W, 2.0):
        ax.axvline(gx, color="#CBD5E1", lw=0.6, zorder=1)
    for gy in np.arange(2.0, cfg.ARENA_H, 2.0):
        ax.axhline(gy, color="#CBD5E1", lw=0.6, zorder=1)

    if show_target_triangle and cfg.T1_TARGET_TRIANGLE:
        tri_pts = np.array([cfg.T1_TARGET_TRIANGLE[r] for r in cfg.T1_IDS], dtype=float)
        ax.add_patch(Polygon(
            tri_pts, closed=True, facecolor=FILL["green_soft"], edgecolor=INK["green"],
            lw=1.4, ls=":", alpha=0.35, zorder=1,
        ))

    if show_arrival_zone:
        ax.add_patch(Circle(
            cfg.BASE_POS, cfg.BASE_ARRIVAL_RADIUS, facecolor=FILL["green_soft"],
            edgecolor=INK["green"], lw=1.6, ls="--", alpha=0.55, zorder=1,
        ))

    for ox, oy, r_obs in cfg.OBSTACLES:
        ax.add_patch(Circle(
            (ox, oy), r_obs, facecolor=FILL["obstacle"], edgecolor="#475569",
            lw=1.5, hatch="///", zorder=3,
        ))

    conf_list = list(confirmed_targets or [])
    for src in cfg.THERMAL_SOURCES:
        sx, sy = float(src["pos"][0]), float(src["pos"][1])
        is_surv = bool(src["is_survivor"])
        is_conf = is_surv and any(
            float(np.linalg.norm(np.array([sx, sy]) - np.asarray(ct["pos"], dtype=float))) <= cfg.BASE_DEDUP_RADIUS + 0.5
            for ct in conf_list
        )
        if is_conf:
            ax.add_patch(Circle(
                (sx, sy), 1.38, facecolor=FILL["green_hdr"], edgecolor=INK["green"],
                lw=1.8, alpha=0.88, zorder=3,
            ))
            ax.text(sx, sy, "✓", ha="center", va="center",
                    fontsize=14.0, fontweight="bold", color=INK["green"], zorder=4)
        elif is_surv:
            ax.add_patch(Circle((sx, sy), 1.55, facecolor=FILL["heat_outer"], edgecolor="none", alpha=0.78, zorder=2))
            ax.add_patch(Circle((sx, sy), 0.85, facecolor=FILL["heat_inner"], edgecolor=INK["red"], lw=1.4, alpha=0.90, zorder=3))
        else:
            ax.add_patch(Circle((sx, sy), 1.05, facecolor=FILL["decoy"], edgecolor=INK["amber"],
                                lw=1.4, ls=":", alpha=0.90, zorder=3))

    ax.add_patch(FancyBboxPatch(
        (0.25, 6.20), 1.38, 3.60,
        boxstyle="round,pad=0.05,rounding_size=0.22",
        facecolor=FILL["strip"], edgecolor=INK["navy"], lw=2.0, zorder=5,
    ))
    ax.text(0.94, 8.00, "BASE", ha="center", va="center", rotation=90,
            fontsize=12.2, fontweight="bold", color=INK["navy"], zorder=6)

    if trails is not None:
        for idx, r1 in enumerate(cfg.T1_IDS):
            if r1 in trails and len(trails[r1]) > 1:
                arr = np.asarray(trails[r1], dtype=float)
                ax.plot(arr[:, 0], arr[:, 1], color=T1_COLORS[idx], lw=2.1, alpha=0.75, zorder=4)
        for idx, r2 in enumerate(cfg.T2_IDS):
            if r2 in trails and len(trails[r2]) > 1:
                arr = np.asarray(trails[r2], dtype=float)
                ax.plot(arr[:, 0], arr[:, 1], color=T2_COLORS[idx], lw=1.7, alpha=0.58, zorder=4)

    r_c1 = float(cfg.TYPE1_SPECS["comm_range"])
    r_c2 = float(cfg.TYPE2_SPECS["comm_range"])
    for r1 in cfg.T1_IDS:
        p1 = np.asarray(positions[r1], dtype=float)
        if float(np.linalg.norm(p1 - cfg.BASE_POS)) <= r_c1:
            ax.plot([cfg.BASE_POS[0] + 0.65, p1[0]], [cfg.BASE_POS[1], p1[1]],
                    color=INK["navy"], lw=2.1, ls="--", alpha=0.85, zorder=5)
    for i in range(cfg.N_TYPE1):
        for j in range(i + 1, cfg.N_TYPE1):
            pa = np.asarray(positions[cfg.T1_IDS[i]], dtype=float)
            pb = np.asarray(positions[cfg.T1_IDS[j]], dtype=float)
            if float(np.linalg.norm(pa - pb)) <= r_c1:
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]],
                        color=INK["teal"], lw=2.0, ls="--", alpha=0.85, zorder=5)

    for i in range(cfg.N_TYPE2):
        for j in range(i + 1, cfg.N_TYPE2):
            pa = np.asarray(positions[cfg.T2_IDS[i]], dtype=float)
            pb = np.asarray(positions[cfg.T2_IDS[j]], dtype=float)
            if float(np.linalg.norm(pa - pb)) <= r_c2:
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]],
                        color=INK["purple"], lw=1.2, ls=":", alpha=0.65, zorder=5)

    w1, h1 = (2.70, 1.48) if compact else (2.25, 1.32)
    for r1 in cfg.T1_IDS:
        px, py = float(positions[r1][0]), float(positions[r1][1])
        st = int(states.get(r1, cfg.STATE_S1))
        if show_tethers:
            ax.add_patch(Circle((px, py), float(cfg.TYPE2_SPECS["tether_radius"]), facecolor="none",
                                edgecolor=INK["teal"], lw=1.2, ls=":", alpha=0.65, zorder=2))
        ax.add_patch(Circle((px, py), float(cfg.TYPE1_SPECS["charge_radius"]), facecolor=FILL["amber_soft"],
                            edgecolor=INK["amber"], lw=1.3, ls="--", alpha=0.55, zorder=4))
        ax.add_patch(FancyBboxPatch(
            (px - w1 / 2, py - h1 / 2), w1, h1,
            boxstyle="round,pad=0.05,rounding_size=0.22",
            facecolor=STATE_FILLS.get(st, FILL["blue_hdr"]),
            edgecolor=STATE_COLORS.get(st, INK["navy"]),
            lw=2.2, zorder=7,
        ))
        ax.text(px, py, r1, ha="center", va="center",
                fontsize=12.1, fontweight="bold", color=INK["navy"], zorder=8)

    r_sc = 0.56
    for idx, r2 in enumerate(cfg.T2_IDS):
        px, py = float(positions[r2][0]), float(positions[r2][1])
        vx, vy = float(velocities[r2][0]), float(velocities[r2][1])
        st = int(states.get(r2, cfg.STATE_S1))
        dead = (batteries is not None and float(batteries.get(r2, 30.0)) <= 0.0)
        fc = FILL["obstacle"] if dead else STATE_FILLS.get(st, FILL["teal_hdr"])
        ec = INK["gray"] if dead else STATE_COLORS.get(st, INK["teal"])
        ax.add_patch(Circle((px, py), r_sc, facecolor=fc, edgecolor=ec, lw=2.0, zorder=8))
        spd = float(np.hypot(vx, vy))
        if spd > 0.08 and not dead:
            ux, uy = vx / spd, vy / spd
            ax.plot([px + r_sc * ux, px + (r_sc + 0.55) * ux],
                    [py + r_sc * uy, py + (r_sc + 0.55) * uy],
                    color=INK["black"], lw=2.0, zorder=9)
        ax.text(px, py, "×" if dead else str(idx + 1), ha="center", va="center",
                fontsize=12.1, fontweight="bold", color=INK["red"] if dead else INK["navy"], zorder=10)

    if footer_pill:
        ax.text(
            12.4, 1.05, footer_pill, ha="center", va="center",
            fontsize=12.1, fontweight="bold", color=INK["navy"],
            bbox=dict(boxstyle="round,pad=0.16", facecolor=FILL["white"], edgecolor=INK["gray"], lw=1.3),
            zorder=11,
        )


# ==============================================================================
# 3. Online Control Panel & Real-Time Mission Dashboard (for `sim_node_lab5.py`)
# ==============================================================================
class LiveMissionVisualizer:
    """
    Real-time strict light-mode dashboard combining the 2D SAR warehouse view
    (left) with an online general performance index & fleet telemetry panel
    (right). Safe for both interactive GUI windows and headless Agg captures.
    """

    def __init__(
        self,
        active_states: Sequence[int],
        interactive: bool = True,
        config_file: Optional[str] = None,
    ) -> None:
        cfg.ensure_loaded(config_file)
        _refresh_palette()

        self.active_states = cfg.parse_active_states(active_states)
        self.interactive = bool(interactive)
        if self.interactive:
            plt.ion()

        self.fig = plt.figure(figsize=(15.6, 8.4), dpi=DISPLAY_DPI)
        self.fig.patch.set_facecolor(FILL["white"])

        self.ax_arena = self.fig.add_axes([0.045, 0.085, 0.535, 0.790])
        self.ax_kpi   = self.fig.add_axes([0.602, 0.655, 0.382, 0.220])
        self.ax_batt  = self.fig.add_axes([0.648, 0.345, 0.334, 0.240])
        self.ax_fsm   = self.fig.add_axes([0.602, 0.045, 0.382, 0.175])

        st_label = ",".join(f"S{s}" for s in self.active_states)
        self.title_txt = self.fig.text(
            0.020, 0.948,
            f"Lab 5 Live MARS Control Panel  —  Active States: [{st_label}]",
            ha="left", va="center", fontsize=15.0, fontweight="bold", color=INK["black"],
        )
        self.status_badge = self.fig.text(
            0.982, 0.948, "INITIALISING", ha="right", va="center",
            fontsize=12.6, fontweight="bold", color=INK["blue"],
            bbox=dict(boxstyle="round,pad=0.24", facecolor=FILL["blue_soft"], edgecolor=INK["blue"], lw=1.8),
        )

        self._trails: Dict[str, List[List[float]]] = {r: [] for r in cfg.ALL_ROBOT_IDS}
        self._max_trail: int = 35

    def update(self, snapshot: Dict[str, Any], save_path: Optional[str] = None) -> None:
        """Refresh arena and online KPI control panel from `Lab5SimCoordinator.get_live_snapshot()`."""
        t_now = float(snapshot["t"])
        t_max = float(snapshot["max_time"])
        pos = snapshot["positions"]
        vel = snapshot["velocities"]
        states = snapshot["states"]
        batts = snapshot["batteries"]

        for r in cfg.ALL_ROBOT_IDS:
            self._trails[r].append([float(pos[r][0]), float(pos[r][1])])
            if len(self._trails[r]) > self._max_trail:
                self._trails[r] = self._trails[r][-self._max_trail:]

        if snapshot.get("done", False):
            b_txt = f"COMPLETE  |  t = {t_now:5.1f} s"
            b_col, b_bg = INK["green"], FILL["green_hdr"]
        elif snapshot.get("recall_active", False):
            b_txt = f"RECALL (S5)  |  t = {t_now:5.1f} / {t_max:.0f} s"
            b_col, b_bg = INK["green"], FILL["green_soft"]
        else:
            b_txt = f"RUNNING  |  t = {t_now:5.1f} / {t_max:.0f} s"
            b_col, b_bg = INK["blue"], FILL["blue_soft"]
        self.status_badge.set_text(b_txt)
        self.status_badge.set_color(b_col)
        self.status_badge.set_bbox(dict(boxstyle="round,pad=0.24", facecolor=b_bg, edgecolor=b_col, lw=1.8))

        trails_np = {r: np.asarray(v, dtype=float) for r, v in self._trails.items()}
        draw_arena_state(
            self.ax_arena, pos, vel, states,
            batteries=batts,
            cov_grid=snapshot.get("cov_grid"),
            confirmed_targets=snapshot.get("confirmed_targets"),
            trails=trails_np,
            show_tethers=(cfg.STATE_S2 in self.active_states),
            show_target_triangle=True,
            show_arrival_zone=(cfg.STATE_S5 in self.active_states),
            compact=False,
            footer_pill="Squares: T1R1–T1R3 (12 m)  |  Circles 1–6: T2R1–T2R6 (4 m)",
        )
        self.ax_arena.set_title("24.0 m × 16.0 m Post-Disaster Warehouse (Live Fleet View)",
                                fontsize=13.2, fontweight="bold", color=INK["black"], pad=7)

        self.ax_kpi.cla()
        self.ax_kpi.set_xlim(0.0, 10.0)
        self.ax_kpi.set_ylim(0.0, 6.0)
        self.ax_kpi.axis("off")
        self.ax_kpi.set_title("General Performance Index (Online KPIs)",
                              fontsize=13.2, fontweight="bold", color=INK["black"], pad=4)

        n_tgt = len(snapshot.get("confirmed_targets", []))
        cov_p = float(snapshot.get("cov_pct", 0.0))
        bb_ok = bool(snapshot.get("backbone_connected", False))
        alive = int(snapshot.get("scouts_alive", 6))
        phi_v = float(snapshot.get("s5_phi", 0.0))
        dec_r = int(snapshot.get("decoys_rejected", 0))

        kpi_cards = [
            (0.15, 3.20, 4.70, 2.55, "Area Coverage", f"{cov_p:5.1f} %",
             INK["teal"], FILL["teal_soft"]),
            (5.15, 3.20, 4.70, 2.55, "Verified Survivors", f"{n_tgt} / {cfg.NUM_SURVIVORS}  (Decoy Rej: {dec_r})",
             INK["green"] if n_tgt == cfg.NUM_SURVIVORS else INK["red"],
             FILL["green_soft"] if n_tgt == cfg.NUM_SURVIVORS else FILL["red_soft"]),
            (0.15, 0.25, 4.70, 2.55, "T1 Backbone Link",
             f"{'CONNECTED' if bb_ok else 'BROKEN'}  ({snapshot.get('max_t1_link', 0.0):.1f} m)",
             INK["blue"] if bb_ok else INK["red"],
             FILL["blue_soft"] if bb_ok else FILL["red_soft"]),
            (5.15, 0.25, 4.70, 2.55, "Scout Survival / Align",
             f"{alive}/6 Alive  |  Φ = {phi_v:.2f}",
             INK["purple"] if alive == 6 else INK["red"],
             FILL["purple_soft"] if alive == 6 else FILL["red_soft"]),
        ]
        for x0, y0, w0, h0, title, val, ec, fc in kpi_cards:
            self.ax_kpi.add_patch(FancyBboxPatch(
                (x0, y0), w0, h0, boxstyle="round,pad=0.06,rounding_size=0.22",
                facecolor=fc, edgecolor=ec, lw=1.8, zorder=2,
            ))
            self.ax_kpi.text(x0 + w0 / 2, y0 + h0 * 0.72, title, ha="center", va="center",
                             fontsize=12.2, fontweight="bold", color=ec, zorder=3)
            self.ax_kpi.text(x0 + w0 / 2, y0 + h0 * 0.30, val, ha="center", va="center",
                             fontsize=12.4, fontweight="bold", color=INK["black"], zorder=3)

        self.ax_batt.cla()
        y_pos = np.arange(cfg.N_TYPE2)
        rth_pct = 100.0 * float(cfg.S4_RECHARGING_PARAMS.get("e_rth_pct", 0.35))
        soc_pcts = [100.0 * float(batts[r]) / float(cfg.TYPE2_SPECS["battery_max"]) for r in cfg.T2_IDS]
        bar_fills = [
            FILL["red_hdr"] if s <= rth_pct else (FILL["amber_hdr"] if s <= 55.0 else FILL["green_hdr"])
            for s in soc_pcts
        ]
        bar_edges = [
            INK["red"] if s <= rth_pct else (INK["amber"] if s <= 55.0 else INK["green"])
            for s in soc_pcts
        ]
        short_names = cfg.STATE_SHORT_NAMES or _DEFAULT_SHORT_NAMES
        self.ax_batt.barh(y_pos, soc_pcts, height=0.64, color=bar_fills, edgecolor=bar_edges, lw=1.6, zorder=3)
        self.ax_batt.axvline(rth_pct, color=INK["red"], ls="--", lw=1.9, zorder=4)
        for idx, (val, r2) in enumerate(zip(soc_pcts, cfg.T2_IDS)):
            st_tag = short_names.get(int(states[r2]), "?")
            self.ax_batt.text(val + 2.5, idx, f"{val:3.0f}% [{st_tag}]",
                              va="center", ha="left", fontsize=12.1, fontweight="bold", color=INK["black"], zorder=5)
        self.ax_batt.set_yticks(y_pos)
        self.ax_batt.set_yticklabels(list(cfg.T2_IDS))
        self.ax_batt.invert_yaxis()
        self.ax_batt.set_xlim(0.0, 134.0)
        self.ax_batt.set_xticks([0, int(round(rth_pct)), 70, 100])
        self.ax_batt.set_xlabel(f"Battery SoC (%)   [Red Line = {rth_pct:.0f}% RTH]",
                                fontsize=12.2, fontweight="bold", color=INK["black"])
        self.ax_batt.set_title("Type 2 Scout Battery & Active State",
                               fontsize=13.0, fontweight="bold", color=INK["black"], pad=5)
        style_axes(self.ax_batt)

        self.ax_fsm.cla()
        self.ax_fsm.set_xlim(0.0, 10.0)
        self.ax_fsm.set_ylim(0.0, 3.6)
        self.ax_fsm.axis("off")
        self.ax_fsm.set_title("Type 1 Support Backbone (State, Consensus & Dock)",
                              fontsize=13.0, fontweight="bold", color=INK["black"], pad=5)

        t1_c = snapshot.get("t1_consensus", {})
        t1_busy = snapshot.get("t1_dock_busy", {})
        for idx, r1 in enumerate(cfg.T1_IDS):
            x0 = 0.15 + idx * 3.30
            st = int(states[r1])
            c_val = float(t1_c.get(r1, 0.0))
            busy = bool(t1_busy.get(r1, False))
            ec = STATE_COLORS.get(st, INK["blue"])
            fc = STATE_FILLS.get(st, FILL["blue_soft"])
            self.ax_fsm.add_patch(FancyBboxPatch(
                (x0, 0.25), 3.10, 3.05, boxstyle="round,pad=0.05,rounding_size=0.20",
                facecolor=fc, edgecolor=ec, lw=1.8, zorder=2,
            ))
            self.ax_fsm.text(x0 + 1.55, 2.75, f"{r1}  [{short_names.get(st, '?')}]",
                             ha="center", va="center", fontsize=12.3, fontweight="bold", color=ec, zorder=3)
            self.ax_fsm.text(x0 + 1.55, 1.72, f"c = {c_val:.2f}",
                             ha="center", va="center", fontsize=12.2, fontweight="bold", color=INK["black"], zorder=3)
            dock_str = "DOCK: BUSY" if busy else "DOCK: FREE"
            d_col = INK["amber"] if busy else INK["green"]
            self.ax_fsm.text(x0 + 1.55, 0.78, dock_str,
                             ha="center", va="center", fontsize=12.1, fontweight="bold", color=d_col, zorder=3)

        if save_path:
            self.fig.savefig(save_path, dpi=180, facecolor=FILL["white"])
        elif self.interactive:
            self.fig.canvas.draw_idle()
            plt.pause(0.001)

    def close(self) -> None:
        plt.close(self.fig)


# ==============================================================================
# 4. Offline Mission Replay Animator (Interactive Window or GIF Export)
# ==============================================================================
def replay_mission_animation(
    npz_or_path: Any,
    state_filter: Optional[int] = None,
    *,
    stride: int = 4,
    fps: float = 10.0,
    save_gif_path: Optional[str] = None,
    show: bool = False,
) -> Optional[str]:
    """
    Replay a logged `.npz` mission archive either across the entire continuous
    run (`state_filter=None`) or restricted to a specific state segment
    (`state_filter in {1, 2, 3, 4, 5}`).
    """
    data, meta = load_npz_dict(npz_or_path)
    t_all = np.asarray(data["overall_t"], dtype=float)
    pos_all = np.asarray(data["overall_pos"], dtype=float)
    vel_all = np.asarray(data["overall_vel"], dtype=float)
    st_all = np.asarray(data["overall_state"], dtype=int)
    batt_all = np.asarray(data["overall_battery"], dtype=float)
    cov_all = np.asarray(data["overall_cov_pct"], dtype=float)
    tgt_all = np.asarray(data["overall_targets_count"], dtype=int)
    bb_all = np.asarray(data["overall_backbone_connected"], dtype=bool)
    phi_all = np.asarray(data["overall_s5_phi"], dtype=float)
    c_all = np.asarray(data["overall_t1_consensus"], dtype=float)

    if state_filter is not None:
        idx_key = f"S{int(state_filter)}_idx"
        if idx_key not in data or len(data[idx_key]) == 0:
            raise ValueError(f"State S{state_filter} segment not present in archive.")
        frame_pool = np.asarray(data[idx_key], dtype=int)
        mode_lbl = f"State S{state_filter} Replay"
    else:
        frame_pool = np.arange(len(t_all), dtype=int)
        st_str = ",".join(f"S{s}" for s in meta.get("active_states", []))
        mode_lbl = f"Full Mission Replay [{st_str}]"

    sample_idx = list(frame_pool[::max(1, int(stride))])
    if sample_idx[-1] != int(frame_pool[-1]):
        sample_idx.append(int(frame_pool[-1]))

    reported_list = meta.get("reported_targets", [])
    fig = plt.figure(figsize=(14.4, 7.2), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])

    ax_arena = fig.add_axes([0.045, 0.135, 0.505, 0.740])
    ax_top   = fig.add_axes([0.605, 0.530, 0.375, 0.345])
    ax_bot   = fig.add_axes([0.605, 0.135, 0.375, 0.320])

    fig.text(0.020, 0.945, f"Lab 5 Offline Replay — {mode_lbl}",
             ha="left", va="center", fontsize=15.0, fontweight="bold", color=INK["black"])
    badge = fig.text(
        0.980, 0.945, "", ha="right", va="center", fontsize=12.8, fontweight="bold", color=INK["blue"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=FILL["blue_soft"], edgecolor=INK["blue"], lw=1.8),
    )
    footer = fig.text(
        0.50, 0.040, "", ha="center", va="center", fontsize=12.6, fontweight="bold", color=INK["black"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=FILL["strip"], edgecolor=INK["gray"], lw=1.5),
    )

    t0_seg, t1_seg = float(t_all[frame_pool[0]]), float(t_all[frame_pool[-1]])
    if t1_seg <= t0_seg:
        t1_seg = t0_seg + 1.0

    def render_step(k: int) -> None:
        t_now = float(t_all[k])
        pos_map = {r: pos_all[k, idx] for idx, r in enumerate(cfg.ALL_ROBOT_IDS)}
        vel_map = {r: vel_all[k, idx] for idx, r in enumerate(cfg.ALL_ROBOT_IDS)}
        st_map  = {r: int(st_all[k, idx]) for idx, r in enumerate(cfg.ALL_ROBOT_IDS)}
        b_map   = {r: float(batt_all[k, idx]) for idx, r in enumerate(cfg.ALL_ROBOT_IDS)}

        k_tr0 = max(int(frame_pool[0]), k - 40)
        trails = {r: pos_all[k_tr0:k + 1, idx] for idx, r in enumerate(cfg.ALL_ROBOT_IDS)}
        active_conf = [ct for ct in reported_list if float(ct.get("t_reported", 0.0)) <= t_now]

        draw_arena_state(
            ax_arena, pos_map, vel_map, st_map,
            batteries=b_map,
            confirmed_targets=active_conf,
            trails=trails,
            show_tethers=(state_filter in (None, cfg.STATE_S2)),
            show_arrival_zone=(state_filter in (None, cfg.STATE_S5)),
            compact=False,
        )
        ax_arena.set_title("24.0 m × 16.0 m SAR Warehouse Replay",
                           fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)

        sub_mask = (t_all[frame_pool] <= t_now + 1e-6)
        ks_so_far = frame_pool[sub_mask]
        ts_so_far = t_all[ks_so_far]

        ax_top.cla()
        ax_bot.cla()
        if state_filter == cfg.STATE_S1:
            err_all = np.asarray(data["overall_t1_form_err"], dtype=float)
            for i, r1 in enumerate(cfg.T1_IDS):
                ax_top.plot(ts_so_far, err_all[ks_so_far, i], color=T1_COLORS[i], lw=2.4, label=r1)
                ax_bot.plot(ts_so_far, c_all[ks_so_far, i], color=T1_COLORS[i], lw=2.4, label=r1)
            ax_top.axhline(float(cfg.S1_CONSENSUS_PARAMS["eps_p"]), color=INK["red"], ls="--", lw=1.6)
            ax_top.set_ylim(0.0, max(8.0, float(np.max(err_all[frame_pool])) + 0.5))
            ax_top.set_title("T1 Formation Error (m)", fontsize=12.8, fontweight="bold", color=INK["black"], pad=5)
            ax_top.set_ylabel("Error (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
            ax_top.legend(loc="upper right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

            ax_bot.axhline(float(cfg.S1_CONSENSUS_PARAMS["c_th"]), color=INK["green"], ls="--", lw=1.7)
            ax_bot.set_ylim(-0.05, 1.08)
            ax_bot.set_title("Deployment Consensus $c_i(t)$", fontsize=12.8, fontweight="bold", color=INK["black"], pad=5)
            ax_bot.set_ylabel("Consensus", fontsize=12.4, fontweight="bold", color=INK["black"])

        elif state_filter == cfg.STATE_S5:
            db_all = np.asarray(data["overall_t2_dist_base"], dtype=float)
            ax_top.plot(ts_so_far, phi_all[ks_so_far], color=INK["teal"], lw=2.6, label=r"Alignment $\Phi(t)$")
            ax_top.axhline(0.90, color=INK["green"], ls="--", lw=1.6)
            ax_top.set_ylim(0.0, 1.08)
            ax_top.set_title("Heading Alignment $\\Phi(t)$", fontsize=12.8, fontweight="bold", color=INK["black"], pad=5)
            ax_top.set_ylabel("Order $\\Phi$", fontsize=12.4, fontweight="bold", color=INK["black"])
            ax_top.legend(loc="lower right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

            for i in range(cfg.N_TYPE2):
                ax_bot.plot(ts_so_far, db_all[ks_so_far, i], color=T2_COLORS[i], lw=2.1)
            ax_bot.axhline(cfg.BASE_ARRIVAL_RADIUS, color=INK["green"], ls="--", lw=1.6)
            ax_bot.set_ylim(0.0, 22.0)
            ax_bot.set_title("Scout Distance to BASE (m)", fontsize=12.8, fontweight="bold", color=INK["black"], pad=5)
            ax_bot.set_ylabel("Dist (m)", fontsize=12.4, fontweight="bold", color=INK["black"])

        else:
            rth_pct = 100.0 * float(cfg.S4_RECHARGING_PARAMS.get("e_rth_pct", 0.35))
            ax_top.plot(ts_so_far, cov_all[ks_so_far], color=INK["teal"], lw=2.6, label="Coverage (%)")
            ax_top.plot(ts_so_far, 25.0 * tgt_all[ks_so_far], color=INK["green"], ls="--", lw=2.4, label="Survivors (×25%)")
            ax_top.set_ylim(0.0, 108.0)
            ax_top.set_title("Area Coverage & Target Verification", fontsize=12.8, fontweight="bold", color=INK["black"], pad=5)
            ax_top.set_ylabel("Progress (%)", fontsize=12.4, fontweight="bold", color=INK["black"])
            ax_top.legend(loc="lower right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

            for i in range(cfg.N_TYPE2):
                soc = 100.0 * batt_all[ks_so_far, cfg.N_TYPE1 + i] / float(cfg.TYPE2_SPECS["battery_max"])
                ax_bot.plot(ts_so_far, soc, color=T2_COLORS[i], lw=2.0)
            ax_bot.axhline(rth_pct, color=INK["red"], ls="--", lw=1.6)
            ax_bot.set_ylim(0.0, 106.0)
            ax_bot.set_title("Type 2 Scout Batteries (%)", fontsize=12.8, fontweight="bold", color=INK["black"], pad=5)
            ax_bot.set_ylabel("SoC (%)", fontsize=12.4, fontweight="bold", color=INK["black"])

        ax_top.set_xlim(t0_seg, t1_seg)
        ax_bot.set_xlim(t0_seg, t1_seg)
        ax_bot.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
        style_axes(ax_top)
        style_axes(ax_bot)

        alive_now = int(np.sum(batt_all[k, cfg.N_TYPE1:] > 0.0))
        badge.set_text(f"t = {t_now:5.1f} / {t1_seg:.1f} s  |  {int(tgt_all[k])}/4 Verified")
        footer.set_text(
            f"Coverage: {cov_all[k]:5.1f}%   |   Backbone: {'OK' if bb_all[k] else 'LOST'}   |   "
            f"Alive: {alive_now}/6   |   Alignment Φ: {phi_all[k]:.2f}"
        )

    if save_gif_path is not None:
        from PIL import Image
        frames = []
        durations = []
        frame_ms = int(round(1000.0 / max(fps, 1.0)))
        for idx_f, k in enumerate(sample_idx):
            render_step(int(k))
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            im = Image.fromarray(buf[:, :, :3].copy()).convert("P", palette=Image.ADAPTIVE, colors=96)
            frames.append(im)
            durations.append(700 if idx_f == 0 else (2000 if idx_f == len(sample_idx) - 1 else frame_ms))
        plt.close(fig)
        parent = os.path.dirname(os.path.abspath(save_gif_path))
        os.makedirs(parent, exist_ok=True)
        frames[0].save(save_gif_path, save_all=True, append_images=frames[1:],
                       duration=durations, loop=0, optimize=True)
        return save_gif_path

    anim = FuncAnimation(
        fig, lambda f_i: render_step(int(sample_idx[f_i])),
        frames=len(sample_idx), interval=int(round(1000.0 / max(fps, 1.0))), repeat=True,
    )
    if show:
        plt.show()
    else:
        render_step(int(sample_idx[-1]))
        plt.close(fig)
    _ = anim
    return None


# ==============================================================================
# 5. Per-State Performance Analysis Plotters (S1, S2, S3, S4, S5)
# ==============================================================================
def plot_s1_analysis(
    npz_or_path: Any, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """4-panel S1 analysis: trajectories, tracking error, link bounds, consensus."""
    data, meta = load_npz_dict(npz_or_path)
    if "S1_t" not in data:
        raise ValueError("Archive does not contain S1_t segment.")

    t = np.asarray(data["S1_t"], dtype=float)
    pos = np.asarray(data["S1_pos"], dtype=float)
    vel = np.asarray(data["S1_vel"], dtype=float)
    err = np.asarray(data["S1_t1_form_err"], dtype=float)
    cons = np.asarray(data["S1_t1_consensus"], dtype=float)
    links = np.asarray(data["S1_t1_links"], dtype=float)

    eps_p = float(cfg.S1_CONSENSUS_PARAMS["eps_p"])
    r_c1 = float(cfg.TYPE1_SPECS["comm_range"])
    d_safe = float(cfg.TYPE1_SPECS["safe_relay_dist"])
    d_min1 = float(cfg.TYPE1_SPECS["d_min"])
    c_th = float(cfg.S1_CONSENSUS_PARAMS["c_th"])

    fig = plt.figure(figsize=(15.2, 8.2), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])
    fig.suptitle(f"State S1 Performance — T1R1–T1R3 Formation & Consensus ({meta.get('run_id', '')})",
                 fontsize=15.2, fontweight="bold", color=INK["black"], y=0.968)

    ax1 = fig.add_axes([0.052, 0.525, 0.435, 0.378])
    ax2 = fig.add_axes([0.558, 0.525, 0.422, 0.378])
    ax3 = fig.add_axes([0.052, 0.085, 0.435, 0.345])
    ax4 = fig.add_axes([0.558, 0.085, 0.422, 0.345])

    pos_end = {r: pos[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    vel_end = {r: vel[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    st_end  = {r: cfg.STATE_S1 for r in cfg.ALL_ROBOT_IDS}
    trails  = {r: pos[:, i] for i, r in enumerate(cfg.T1_IDS)}
    draw_arena_state(ax1, pos_end, vel_end, st_end, trails=trails, show_tethers=True, compact=True)
    ax1.set_title("(a) T1R1–T1R3 Deployment Trajectories & Final Triangle",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)

    for i, r1 in enumerate(cfg.T1_IDS):
        ax2.plot(t, err[:, i], color=T1_COLORS[i], lw=2.5, label=r1)
    ax2.axhline(eps_p, color=INK["red"], ls="--", lw=1.7,
                label=rf"Tolerance $\epsilon_p = {eps_p:.2f}$ m")
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(0.0, max(1.0, float(np.max(err)) * 1.12))
    ax2.set_title("(b) Local Formation Tracking Error $e_i^{\\mathrm{loc}}(t)$",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax2.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax2.set_ylabel("Error (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax2)
    ax2.legend(loc="upper right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    l_styles = [
        (0, INK["navy"], "-", "BASE–T1R1"),
        (1, INK["blue"], "--", "T1R1–T1R2"),
        (2, INK["teal"], "-.", "T1R1–T1R3"),
        (3, INK["purple"], ":", "T1R2–T1R3"),
    ]
    for idx, col, ls, lbl in l_styles:
        ax3.plot(t, links[:, idx], color=col, ls=ls, lw=2.4, label=lbl)
    ax3.axhline(r_c1, color=INK["red"], ls="--", lw=1.7)
    ax3.axhline(d_safe, color=INK["amber"], ls=":", lw=1.7)
    ax3.axhline(d_min1, color=INK["red"], ls="-.", lw=1.6)
    ax3.text(t[0] + 0.6, r_c1 + 0.25, f"Max Radio ({r_c1:.0f} m)", fontsize=12.1, fontweight="bold", color=INK["red"])
    ax3.text(t[0] + 0.6, d_safe + 0.25, f"Safe Margin ({d_safe:.0f} m)", fontsize=12.1, fontweight="bold", color=INK["amber"])
    ax3.text(t[0] + 0.6, max(0.35, d_min1 - 1.10), f"Min Safety ({d_min1:.1f} m)", fontsize=12.1, fontweight="bold", color=INK["red"])
    ax3.set_xlim(t[0], t[-1])
    ax3.set_ylim(0.0, max(13.6, r_c1 + 1.6))
    ax3.set_title("(c) Backbone Link Distances & Safety Bounds",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax3.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax3.set_ylabel("Distance (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax3)
    ax3.legend(loc="lower right", bbox_to_anchor=(0.99, 0.14), ncol=2, fontsize=12.1,
               frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.8)

    for i, r1 in enumerate(cfg.T1_IDS):
        ax4.plot(t, cons[:, i], color=T1_COLORS[i], lw=2.5, label=r1)
    ax4.axhline(c_th, color=INK["green"], ls="--", lw=1.8, label=rf"Threshold $c_{{\mathrm{{th}}}} = {c_th:.2f}$")
    t_conf = meta.get("summary_kpis", {}).get("s1_confirm_time_s")
    if t_conf is not None and t[0] <= t_conf <= t[-1]:
        ax4.axvline(t_conf, color=INK["green"], ls=":", lw=2.0)
        ax4.scatter([t_conf], [c_th], s=95, facecolor=FILL["green_hdr"], edgecolor=INK["green"], lw=2.0, zorder=6)
        ax4.text(t_conf - 1.0, 0.18, f"Confirmed\nt = {t_conf:.1f} s", ha="right", va="center",
                 fontsize=12.1, fontweight="bold", color=INK["green"],
                 bbox=dict(boxstyle="round,pad=0.18", facecolor=FILL["green_soft"], edgecolor=INK["green"], lw=1.4))
    ax4.set_xlim(t[0], t[-1])
    ax4.set_ylim(-0.04, 1.08)
    ax4.set_title("(d) Dynamic Average Consensus Readiness $c_i(t)$",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax4.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax4.set_ylabel("Consensus $c_i$", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax4)
    ax4.legend(loc="upper left", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    if save_path:
        fig.savefig(save_path, dpi=SAVE_DPI, facecolor=FILL["white"])
    if show:
        plt.show()
    return fig


def plot_s2_analysis(
    npz_or_path: Any, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """4-panel S2 analysis: coverage heatmap, coverage curve, overlap ratio, tether compliance."""
    data, meta = load_npz_dict(npz_or_path)
    if "S2_t" not in data:
        raise ValueError("Archive does not contain S2_t segment.")

    t = np.asarray(data["S2_t"], dtype=float)
    cov = np.asarray(data["S2_cov_pct"], dtype=float)
    ovl = np.asarray(data["S2_overlap_ratio"], dtype=float) * 100.0
    teth = np.asarray(data["S2_t2_tether_dist"], dtype=float)
    v_grid = np.asarray(data["S2_final_visit_grid"], dtype=float)
    free_mask = np.asarray(data["overall_free_mask"], dtype=bool)
    r_teth = float(cfg.TYPE2_SPECS["tether_radius"])

    fig = plt.figure(figsize=(15.4, 8.2), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])
    fig.suptitle(f"State S2 Performance — Distributed Area Exploration ({meta.get('run_id', '')})",
                 fontsize=15.2, fontweight="bold", color=INK["black"], y=0.968)

    ax1 = fig.add_axes([0.050, 0.525, 0.390, 0.378])
    ax2 = fig.add_axes([0.568, 0.525, 0.412, 0.378])
    ax3 = fig.add_axes([0.050, 0.085, 0.425, 0.345])
    ax4 = fig.add_axes([0.568, 0.085, 0.412, 0.345])

    nonzero = v_grid[free_mask & (v_grid > 0)]
    vmax_vis = max(8.0, float(np.percentile(nonzero, 90))) if len(nonzero) > 0 else 8.0
    display_grid = np.where(free_mask, np.clip(v_grid, 0.0, vmax_vis), np.nan)
    im = ax1.imshow(display_grid, origin="lower", extent=[0, cfg.ARENA_W, 0, cfg.ARENA_H],
                    cmap="YlGnBu", vmin=0.0, vmax=vmax_vis, interpolation="nearest")
    for ox, oy, r_obs in cfg.OBSTACLES:
        ax1.add_patch(Circle((ox, oy), r_obs, facecolor=FILL["obstacle"], edgecolor="#475569", lw=1.4, hatch="///"))
    ax1.set_xticks([0, 6, 12, 18, 24])
    ax1.set_yticks([0, 4, 8, 12, 16])
    ax1.set_xlabel("x (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax1.set_ylabel("y (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax1.set_title(f"(a) Exploration Visit Map (Cov = {cov[-1]:.1f}%)",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    style_axes(ax1)
    cb = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.025)
    cb.set_label("Cell Visits", fontsize=12.2, fontweight="bold", color=INK["black"])
    cb.ax.tick_params(labelsize=12.1, colors=INK["black"])

    ax2.plot(t, cov, color=INK["teal"], lw=2.8, label="Free Area Covered (%)")
    ax2.axhline(90.0, color=INK["green"], ls="--", lw=1.7, label="Target Benchmark (90%)")
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(0.0, 105.0)
    ax2.set_title("(b) Cumulative Free-Area Coverage Rate",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax2.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax2.set_ylabel("Coverage (%)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax2)
    ax2.legend(loc="lower right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    ax3.plot(t, ovl, color=INK["purple"], lw=2.6, label="Redundant Re-Scan Ratio (%)")
    ax3.set_xlim(t[0], t[-1])
    ax3.set_ylim(0.0, max(50.0, float(np.max(ovl)) * 1.12))
    ax3.set_title("(c) Decentralized Search Overlap Ratio",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax3.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax3.set_ylabel("Overlap (%)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax3)
    ax3.legend(loc="lower right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    for i, r2 in enumerate(cfg.T2_IDS):
        ax4.plot(t, teth[:, i], color=T2_COLORS[i], lw=2.0, label=r2)
    ax4.axhline(r_teth, color=INK["red"], ls="--", lw=1.8)
    ax4.text(t[0] + 0.8, r_teth + 0.35, f"Safe Tether ({r_teth:.1f} m)",
             fontsize=12.1, fontweight="bold", color=INK["red"])
    ax4.set_xlim(t[0], t[-1])
    ax4.set_ylim(0.0, max(11.5, float(np.max(teth)) + 1.4))
    ax4.set_title("(d) Scout-to-Anchor Virtual Tether Distance",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax4.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax4.set_ylabel("Distance (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax4)
    ax4.legend(loc="upper right", ncol=3, fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.6)

    if save_path:
        fig.savefig(save_path, dpi=SAVE_DPI, facecolor=FILL["white"])
    if show:
        plt.show()
    return fig


def plot_s3_analysis(
    npz_or_path: Any, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """4-panel S3 analysis: target map, confirmation timeline, thermal peaks, S3 sub-state."""
    data, meta = load_npz_dict(npz_or_path)
    if "S3_t" not in data:
        raise ValueError("Archive does not contain S3_t segment.")

    t = np.asarray(data["S3_t"], dtype=float)
    pos = np.asarray(data["S3_pos"], dtype=float)
    thermal = np.asarray(data["S3_t2_thermal"], dtype=float)
    s3_sub = np.asarray(data["S3_t2_s3_sub"], dtype=int)
    tgts = np.asarray(data["S3_targets_count"], dtype=int)
    decoys = np.asarray(data["S3_decoys_rejected"], dtype=int)
    conf_targets = meta.get("reported_targets", [])
    i_conf = float(cfg.S3_VERIFICATION_PARAMS["i_confirm"])
    i_insp = float(cfg.S3_VERIFICATION_PARAMS["i_inspect"])

    fig = plt.figure(figsize=(15.2, 8.2), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])
    fig.suptitle(f"State S3 Performance — Target Verification & Data-Mule Reporting ({meta.get('run_id', '')})",
                 fontsize=15.0, fontweight="bold", color=INK["black"], y=0.968)

    ax1 = fig.add_axes([0.052, 0.525, 0.435, 0.378])
    ax2 = fig.add_axes([0.558, 0.525, 0.422, 0.378])
    ax3 = fig.add_axes([0.052, 0.085, 0.435, 0.345])
    ax4 = fig.add_axes([0.558, 0.085, 0.422, 0.345])

    pos_end = {r: pos[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    vel_end = {r: np.zeros(2) for r in cfg.ALL_ROBOT_IDS}
    st_end  = {r: cfg.STATE_S3 for r in cfg.ALL_ROBOT_IDS}
    trails  = {r: pos[:, cfg.N_TYPE1 + i] for i, r in enumerate(cfg.T2_IDS)}
    draw_arena_state(ax1, pos_end, vel_end, st_end, confirmed_targets=conf_targets, trails=trails, compact=True)
    ax1.set_title(f"(a) Verified Survivors ({len(conf_targets)}/{cfg.NUM_SURVIVORS}) & Decoy Rejection",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)

    ax2.step(t, tgts, where="post", color=INK["green"], lw=2.8, label="Confirmed Survivors at BASE")
    ax2.step(t, decoys, where="post", color=INK["amber"], ls="--", lw=2.4, label="Weak Decoys Rejected")
    ax2.axhline(cfg.NUM_SURVIVORS, color=INK["blue"], ls=":", lw=1.7)
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(-0.2, max(5.2, float(np.max(decoys)) + 1.0))
    ax2.set_title("(b) Target Reporting & Decoy Discrimination Timeline",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax2.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax2.set_ylabel("Count", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax2)
    ax2.legend(loc="upper left", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    for i, r2 in enumerate(cfg.T2_IDS):
        ax3.plot(t, thermal[:, i], color=T2_COLORS[i], lw=2.0, label=r2)
    ax3.axhline(i_conf, color=INK["red"], ls="--", lw=1.8)
    ax3.axhline(i_insp, color=INK["amber"], ls=":", lw=1.8)
    ax3.text(t[0] + 0.5, i_conf + 0.04, f"Confirm ({i_conf:.2f})",
             fontsize=12.1, fontweight="bold", color=INK["red"])
    ax3.text(t[0] + 0.5, max(0.04, i_insp - 0.11), f"Inspect ({i_insp:.2f})",
             fontsize=12.1, fontweight="bold", color=INK["amber"])
    ax3.set_xlim(t[0], t[-1])
    ax3.set_ylim(-0.04, 1.12)
    ax3.set_title("(c) Scout Thermal Sensor Readings $I_i(t)$",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax3.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax3.set_ylabel("Normalized $I$", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax3)
    ax3.legend(loc="upper right", ncol=3, fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.6)

    n_insp = np.sum(s3_sub == 1, axis=1)
    n_mule = np.sum(s3_sub == 2, axis=1)
    ax4.fill_between(t, 0, n_insp, step="post", facecolor=FILL["amber_hdr"], edgecolor=INK["amber"], lw=1.8, label="INSPECT (Probing)")
    ax4.fill_between(t, n_insp, n_insp + n_mule, step="post", facecolor=FILL["red_hdr"], edgecolor=INK["red"], lw=1.8, label="MULE (Sprint to T1)")
    ax4.set_xlim(t[0], t[-1])
    ax4.set_ylim(0, cfg.N_TYPE2 + 0.5)
    ax4.set_title("(d) Concurrent Scouts in Verification & Data-Mule Modes",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax4.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax4.set_ylabel("Active Scouts", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax4)
    ax4.legend(loc="upper right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    if save_path:
        fig.savefig(save_path, dpi=SAVE_DPI, facecolor=FILL["white"])
    if show:
        plt.show()
    return fig


def plot_s4_analysis(
    npz_or_path: Any, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """4-panel S4 analysis: battery SoC trajectories, dock queue, S4 Gantt, charge summary."""
    data, meta = load_npz_dict(npz_or_path)
    if "S4_t" not in data:
        raise ValueError("Archive does not contain S4_t segment.")

    t = np.asarray(data["S4_t"], dtype=float)
    batt = np.asarray(data["S4_t2_battery"], dtype=float)
    soc = 100.0 * batt / float(cfg.TYPE2_SPECS["battery_max"])
    t2_st = np.asarray(data["S4_t2_state"], dtype=int)
    docked = np.asarray(data["S4_t2_s4_docked"], dtype=bool)
    t1_q = np.asarray(data["S4_t1_dock_queue"], dtype=int)
    charge_events = json.loads(str(data["S4_charge_events_json"])) if "S4_charge_events_json" in data else []

    rth_pct = 100.0 * float(cfg.S4_RECHARGING_PARAMS["e_rth_pct"])
    exit_pct = 100.0 * float(cfg.S4_RECHARGING_PARAMS["e_exit_pct"])

    fig = plt.figure(figsize=(15.2, 8.2), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])
    fig.suptitle(f"State S4 Performance — Mobile Recharging & Safety Loop ({meta.get('run_id', '')})",
                 fontsize=15.0, fontweight="bold", color=INK["black"], y=0.968)

    ax1 = fig.add_axes([0.058, 0.525, 0.430, 0.378])
    ax2 = fig.add_axes([0.558, 0.525, 0.422, 0.378])
    ax3 = fig.add_axes([0.058, 0.085, 0.430, 0.345])
    ax4 = fig.add_axes([0.558, 0.085, 0.422, 0.345])

    for i, r2 in enumerate(cfg.T2_IDS):
        ax1.plot(t, soc[:, i], color=T2_COLORS[i], lw=2.2, label=r2)
    ax1.axhline(rth_pct, color=INK["red"], ls="--", lw=1.8)
    ax1.axhline(exit_pct, color=INK["green"], ls="--", lw=1.7)
    ax1.text(t[0] + 0.8, rth_pct + 2.5, f"RTH Entry ({rth_pct:.0f}%)", fontsize=12.1, fontweight="bold", color=INK["red"])
    ax1.text(t[0] + 0.8, min(102.0, exit_pct + 2.2), f"Exit ({exit_pct:.0f}%)", fontsize=12.1, fontweight="bold", color=INK["green"])
    ax1.set_xlim(t[0], t[-1])
    ax1.set_ylim(0.0, 108.0)
    ax1.set_title(f"(a) Scout Battery SoC (Min = {float(np.min(soc)):.1f}%, Survival = {int(np.sum(batt[-1] > 0))}/6)",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax1.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax1.set_ylabel("Battery SoC (%)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax1)
    ax1.legend(loc="lower right", ncol=3, fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.6)

    for i, r1 in enumerate(cfg.T1_IDS):
        ax2.step(t, t1_q[:, i], where="post", color=T1_COLORS[i], lw=2.4, label=f"{r1} Dock")
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(-0.1, max(3.2, float(np.max(t1_q)) + 0.6))
    ax2.set_title("(b) Type 1 Charging Dock Demand (Load Balancing)",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax2.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax2.set_ylabel("Requesting Scouts", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax2)
    ax2.legend(loc="upper right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    dt_step = float(np.median(np.diff(t))) if len(t) > 1 else cfg.DT
    for i in range(cfg.N_TYPE2):
        in_s4 = (t2_st[:, i] == cfg.STATE_S4)
        on_pad = docked[:, i]
        for s_i, e_i in _boolean_runs(in_s4 & (~on_pad)):
            w_span = max(dt_step, float(t[e_i - 1] - t[s_i]) + dt_step)
            ax3.add_patch(Rectangle((t[s_i], i - 0.30), w_span, 0.60,
                                    facecolor=FILL["amber_hdr"], edgecolor=INK["amber"], lw=0.8))
        for s_i, e_i in _boolean_runs(on_pad):
            w_span = max(dt_step, float(t[e_i - 1] - t[s_i]) + dt_step)
            ax3.add_patch(Rectangle((t[s_i], i - 0.30), w_span, 0.60,
                                    facecolor=FILL["green_hdr"], edgecolor=INK["green"], lw=0.9))
    ax3.add_patch(Rectangle((-10, -10), 1, 1, facecolor=FILL["amber_hdr"], edgecolor=INK["amber"], label="Homing / Queueing"))
    ax3.add_patch(Rectangle((-10, -10), 1, 1, facecolor=FILL["green_hdr"], edgecolor=INK["green"], label="Charging on Pad"))
    ax3.set_yticks(np.arange(cfg.N_TYPE2))
    ax3.set_yticklabels(list(cfg.T2_IDS))
    ax3.invert_yaxis()
    ax3.set_xlim(t[0], t[-1])
    ax3.set_ylim(cfg.N_TYPE2 - 0.5, -0.5)
    ax3.set_title("(c) Scout Recharging & Queueing Timeline",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax3.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax3)
    ax3.legend(loc="upper right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    counts = [sum(1 for ev in charge_events if ev["scout_id"] == r2) for r2 in cfg.T2_IDS]
    x = np.arange(cfg.N_TYPE2)
    bars = ax4.bar(x, counts, width=0.58, color=FILL["teal_hdr"], edgecolor=INK["teal"], lw=1.8, zorder=3)
    for b, cnt in zip(bars, counts):
        ax4.text(b.get_x() + b.get_width() / 2, cnt + 0.12, str(cnt),
                 ha="center", va="bottom", fontsize=12.2, fontweight="bold", color=INK["navy"])
    ax4.set_xticks(x)
    ax4.set_xticklabels(list(cfg.T2_IDS))
    ax4.set_ylim(0, max(4, max(counts) + 1.2))
    ax4.set_title(f"(d) Completed Recharge Cycles (Total = {len(charge_events)})",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax4.set_xlabel("Scout ID", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax4.set_ylabel("Cycles", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax4)

    if save_path:
        fig.savefig(save_path, dpi=SAVE_DPI, facecolor=FILL["white"])
    if show:
        plt.show()
    return fig


def plot_s5_analysis(
    npz_or_path: Any, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """4-panel S5 analysis: return trajectories, alignment Phi(t), safety margins, distance to BASE."""
    data, meta = load_npz_dict(npz_or_path)
    if "S5_t" not in data:
        raise ValueError("Archive does not contain S5_t segment.")

    t = np.asarray(data["S5_t"], dtype=float)
    pos = np.asarray(data["S5_pos"], dtype=float)
    vel = np.asarray(data["S5_vel"], dtype=float)
    phi = np.asarray(data["S5_phi"], dtype=float)
    dbase = np.asarray(data["S5_t2_dist_base"], dtype=float)
    dmin2 = np.asarray(data["S5_min_t2_dist"], dtype=float)
    obs_clr = np.asarray(data["S5_min_obs_clr"], dtype=float)
    arrived = np.asarray(data["S5_t2_arrived"], dtype=bool)
    d_min2 = float(cfg.TYPE2_SPECS["d_min"])

    fig = plt.figure(figsize=(15.2, 8.2), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])
    fig.suptitle(f"State S5 Performance — Guided Flocking Return-to-Base ({meta.get('run_id', '')})",
                 fontsize=15.0, fontweight="bold", color=INK["black"], y=0.968)

    ax1 = fig.add_axes([0.052, 0.525, 0.435, 0.378])
    ax2 = fig.add_axes([0.558, 0.525, 0.422, 0.378])
    ax3 = fig.add_axes([0.052, 0.085, 0.435, 0.345])
    ax4 = fig.add_axes([0.558, 0.085, 0.422, 0.345])

    pos_end = {r: pos[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    vel_end = {r: vel[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    st_end  = {r: cfg.STATE_S5 for r in cfg.ALL_ROBOT_IDS}
    trails  = {r: pos[:, cfg.N_TYPE1 + i] for i, r in enumerate(cfg.T2_IDS)}
    draw_arena_state(ax1, pos_end, vel_end, st_end, trails=trails,
                     confirmed_targets=meta.get("reported_targets", []),
                     show_arrival_zone=True, compact=True)
    ax1.set_title(f"(a) Return Trajectories (Docked: {int(np.sum(arrived[-1]))}/6)",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)

    ax2.plot(t, phi, color=INK["teal"], lw=2.8, label=r"Order Parameter $\Phi(t)$")
    ax2.axhline(0.90, color=INK["green"], ls="--", lw=1.8, label=r"Aligned ($\Phi = 0.90$)")
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(0.0, 1.08)
    ax2.set_title("(b) Collective Heading Alignment $\\Phi(t)$",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax2.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax2.set_ylabel(r"Alignment $\Phi$", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax2)
    ax2.legend(loc="lower right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    ax3.plot(t, dmin2, color=INK["purple"], lw=2.5, label="Min Inter-Scout Distance")
    ax3.plot(t, obs_clr, color=INK["blue"], ls="--", lw=2.3, label="Min Debris Clearance")
    ax3.axhline(d_min2, color=INK["red"], ls="-.", lw=1.8)
    ax3.text(t[0] + 0.5, max(0.15, d_min2 - 0.36), f"Collision Limit ({d_min2:.2f} m)",
             fontsize=12.1, fontweight="bold", color=INK["red"])
    ax3.set_xlim(t[0], t[-1])
    ax3.set_ylim(0.0, max(3.6, float(np.max(dmin2)) + 0.5))
    ax3.set_title("(c) Collision & Debris Safety Margins",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax3.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax3.set_ylabel("Distance (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax3)
    ax3.legend(loc="upper right", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    for i, r2 in enumerate(cfg.T2_IDS):
        ax4.plot(t, dbase[:, i], color=T2_COLORS[i], lw=2.2, label=r2)
    ax4.axhline(cfg.BASE_ARRIVAL_RADIUS, color=INK["green"], ls="--", lw=1.8)
    ax4.text(t[0] + 0.5, cfg.BASE_ARRIVAL_RADIUS + 0.65, f"Arrival Zone ({cfg.BASE_ARRIVAL_RADIUS:.1f} m)",
             fontsize=12.1, fontweight="bold", color=INK["green"])
    ax4.set_xlim(t[0], t[-1])
    ax4.set_ylim(0.0, max(22.0, float(np.max(dbase)) + 1.5))
    ax4.set_title("(d) Distance to BASE Station",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax4.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax4.set_ylabel("Distance (m)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax4)
    ax4.legend(loc="upper right", ncol=2, fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.8)

    if save_path:
        fig.savefig(save_path, dpi=SAVE_DPI, facecolor=FILL["white"])
    if show:
        plt.show()
    return fig


def plot_state_analysis(
    npz_or_path: Any, state_id: int, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """Dispatcher calling the dedicated performance plotter for state `state_id` in {1..5}."""
    dispatch = {
        cfg.STATE_S1: plot_s1_analysis,
        cfg.STATE_S2: plot_s2_analysis,
        cfg.STATE_S3: plot_s3_analysis,
        cfg.STATE_S4: plot_s4_analysis,
        cfg.STATE_S5: plot_s5_analysis,
    }
    if int(state_id) not in dispatch:
        raise ValueError(f"Unsupported state_id={state_id}; expected one of {list(dispatch.keys())}.")
    return dispatch[int(state_id)](npz_or_path, save_path=save_path, show=show)


# ==============================================================================
# 6. Overall Mission Completion & Performance Summary Plotter
# ==============================================================================
def plot_overall_mission_summary(
    npz_or_path: Any, save_path: Optional[str] = None, show: bool = False
) -> plt.Figure:
    """
    4-panel executive summary figure for a complete or multi-state Lab 5 mission:
      (a) Final arena coverage, confirmed targets, and robot poses
      (b) Mission KPI timeline (coverage %, targets %, milestones)
      (c) Type 2 battery SoC envelope (min/mean/max) & safety margins
      (d) Fleet FSM state distribution over time (stacked area S1-S5)
    """
    data, meta = load_npz_dict(npz_or_path)
    t = np.asarray(data["overall_t"], dtype=float)
    pos = np.asarray(data["overall_pos"], dtype=float)
    vel = np.asarray(data["overall_vel"], dtype=float)
    st = np.asarray(data["overall_state"], dtype=int)
    batt = np.asarray(data["overall_battery"], dtype=float)
    cov = np.asarray(data["overall_cov_pct"], dtype=float)
    tgts = np.asarray(data["overall_targets_count"], dtype=int)
    cov_grid = np.asarray(data["overall_final_cov_grid"], dtype=bool)
    kpis = meta.get("summary_kpis", {})
    rth_pct = 100.0 * float(cfg.S4_RECHARGING_PARAMS.get("e_rth_pct", 0.35))

    fig = plt.figure(figsize=(15.4, 8.3), dpi=DISPLAY_DPI)
    fig.patch.set_facecolor(FILL["white"])
    st_str = ",".join(f"S{s}" for s in meta.get("active_states", []))
    fig.suptitle(
        f"Overall SAR Mission Performance [{st_str}]  |  "
        f"Cov: {kpis.get('final_coverage_pct', cov[-1]):.1f}%  |  "
        f"Targets: {kpis.get('targets_confirmed', int(tgts[-1]))}/{cfg.NUM_SURVIVORS}  |  "
        f"Survival: {kpis.get('scouts_survived', 6)}/{cfg.N_TYPE2}",
        fontsize=14.8, fontweight="bold", color=INK["black"], y=0.968,
    )

    ax1 = fig.add_axes([0.052, 0.525, 0.435, 0.378])
    ax2 = fig.add_axes([0.558, 0.525, 0.422, 0.378])
    ax3 = fig.add_axes([0.052, 0.085, 0.435, 0.345])
    ax4 = fig.add_axes([0.558, 0.085, 0.422, 0.345])

    pos_end = {r: pos[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    vel_end = {r: vel[-1, i] for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    st_end  = {r: int(st[-1, i]) for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    b_end   = {r: float(batt[-1, i]) for i, r in enumerate(cfg.ALL_ROBOT_IDS)}
    draw_arena_state(
        ax1, pos_end, vel_end, st_end,
        batteries=b_end, cov_grid=cov_grid,
        confirmed_targets=meta.get("reported_targets", []),
        show_arrival_zone=(cfg.STATE_S5 in meta.get("active_states", [])),
        compact=True,
    )
    ax1.set_title("(a) Final Arena Coverage & Fleet Configuration",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)

    ax2.plot(t, cov, color=INK["teal"], lw=2.8, label="Area Coverage (%)")
    ax2.plot(t, 25.0 * tgts, color=INK["green"], ls="--", lw=2.6, label="Verified Survivors (×25%)")
    t_s1 = kpis.get("s1_confirm_time_s")
    t_4  = kpis.get("t_all_targets_s")
    t_rc = kpis.get("t_recall_s")
    if t_s1 is not None and t[0] < t_s1 < t[-1]:
        ax2.axvline(t_s1, color=INK["blue"], ls=":", lw=1.8)
        ax2.text(t_s1 - 1.5, 42.0, f"S1→S2\n{t_s1:.0f}s", ha="right", va="center",
                 fontsize=12.1, fontweight="bold", color=INK["blue"],
                 bbox=dict(boxstyle="round,pad=0.14", facecolor=FILL["blue_soft"], edgecolor=INK["blue"], lw=1.1))
    if t_rc is not None and t[0] < t_rc < t[-1]:
        ax2.axvline(t_rc, color=INK["amber"], ls=":", lw=1.8)
        lbl_rc = f"4/4 & Recall\n{t_rc:.0f}s" if (t_4 is not None and abs(t_rc - t_4) < 2.0) else f"Recall\n{t_rc:.0f}s"
        ax2.text(t_rc + 1.5, 36.0, lbl_rc, ha="left", va="center",
                 fontsize=12.1, fontweight="bold", color=INK["amber"],
                 bbox=dict(boxstyle="round,pad=0.14", facecolor=FILL["amber_soft"], edgecolor=INK["amber"], lw=1.1))
    elif t_4 is not None and t[0] < t_4 < t[-1]:
        ax2.axvline(t_4, color=INK["green"], ls=":", lw=1.8)
        ax2.text(t_4 + 1.5, 36.0, f"4/4 Found\n{t_4:.0f}s", ha="left", va="center",
                 fontsize=12.1, fontweight="bold", color=INK["green"],
                 bbox=dict(boxstyle="round,pad=0.14", facecolor=FILL["green_soft"], edgecolor=INK["green"], lw=1.1))
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(0.0, 108.0)
    ax2.set_title("(b) Mission Progress & Key Phase Milestones",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax2.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax2.set_ylabel("Completion (%)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax2)
    ax2.legend(loc="upper left", fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"])

    t2_soc = 100.0 * batt[:, cfg.N_TYPE1:] / float(cfg.TYPE2_SPECS["battery_max"])
    soc_min = np.min(t2_soc, axis=1)
    soc_mean = np.mean(t2_soc, axis=1)
    soc_max = np.max(t2_soc, axis=1)
    ax3.fill_between(t, soc_min, soc_max, facecolor=FILL["blue_hdr"], alpha=0.55, label="Min–Max Range")
    ax3.plot(t, soc_mean, color=INK["blue"], lw=2.6, label="Mean Scout SoC")
    ax3.plot(t, soc_min, color=INK["red"], ls="--", lw=2.1, label="Lowest Scout SoC")
    ax3.axhline(rth_pct, color=INK["amber"], ls=":", lw=1.8, label=f"RTH Entry ({rth_pct:.0f}%)")
    ax3.set_xlim(t[0], t[-1])
    ax3.set_ylim(0.0, 108.0)
    ax3.set_title(f"(c) Scout Energy Safety (Min = {float(np.min(soc_min)):.1f}%, Charges = {kpis.get('charge_cycles_done', 0)})",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax3.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax3.set_ylabel("Battery SoC (%)", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax3)
    ax3.legend(loc="lower left", ncol=2, fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.8)

    counts = np.vstack([np.sum(st == s_id, axis=1) for s_id in cfg.VALID_MISSION_STATES])
    ax4.stackplot(
        t, counts,
        labels=["S1", "S2", "S3", "S4", "S5"],
        colors=[FILL["blue_hdr"], FILL["teal_hdr"], FILL["red_hdr"], FILL["amber_hdr"], FILL["green_hdr"]],
        edgecolor=INK["navy"], linewidth=0.7,
    )
    ax4.set_xlim(t[0], t[-1])
    ax4.set_ylim(0, cfg.N_TOTAL)
    ax4.set_yticks([0, 3, 6, 9])
    ax4.set_title("(d) Fleet Operational State Distribution (9 Agents)",
                  fontsize=13.0, fontweight="bold", color=INK["black"], pad=6)
    ax4.set_xlabel("Time t (s)", fontsize=12.4, fontweight="bold", color=INK["black"])
    ax4.set_ylabel("Agent Count", fontsize=12.4, fontweight="bold", color=INK["black"])
    style_axes(ax4)
    ax4.legend(loc="upper right", ncol=5, fontsize=12.1, frameon=True, facecolor=FILL["white"], edgecolor=INK["navy"], columnspacing=0.7, handlelength=1.2)

    if save_path:
        fig.savefig(save_path, dpi=SAVE_DPI, facecolor=FILL["white"])
    if show:
        plt.show()
    return fig


# ==============================================================================
# 7. Headless Self-Test (Generates & Verifies All Visualisation Outputs)
# ==============================================================================
if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    try:
        from . import lab5_coordinator as coord_lib
    except ImportError:
        import lab5_coordinator as coord_lib

    parser = argparse.ArgumentParser(description="Headless visual verification for lab5_visualisation.py")
    parser.add_argument("--config", default=None, help="Path to sim_lab5_config.yml (auto-discovered by default).")
    parser.add_argument("--out-dir", default="_test_lab5_viz", help="Directory for test PNG/GIF outputs.")
    args = parser.parse_args()

    cfg.ensure_loaded(args.config)
    _refresh_palette()
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loaded YAML config: {cfg.LOADED_CONFIG_PATH}")
    print("Running full [1,2,3,4,5] headless episode to verify lab5_visualisation.py...")
    coord, npz_path = coord_lib.run_headless_episode([1, 2, 3, 4, 5], save_dir=args.out_dir, config_file=args.config)

    live_viz = LiveMissionVisualizer([1, 2, 3, 4, 5], interactive=False, config_file=args.config)
    live_png = os.path.join(args.out_dir, "test_live_dashboard.png")
    live_viz.update(coord.get_live_snapshot(), save_path=live_png)
    live_viz.close()
    print(f"  Saved live dashboard snapshot : {live_png}")

    for s_id in cfg.VALID_MISSION_STATES:
        sp = os.path.join(args.out_dir, f"test_S{s_id}_analysis.png")
        fig = plot_state_analysis(npz_path, s_id, save_path=sp, show=False)
        plt.close(fig)
        print(f"  Saved S{s_id} analysis plot      : {sp}")

    ov_png = os.path.join(args.out_dir, "test_overall_summary.png")
    fig = plot_overall_mission_summary(npz_path, save_path=ov_png, show=False)
    plt.close(fig)
    print(f"  Saved overall summary plot   : {ov_png}")

    gif_path = os.path.join(args.out_dir, "test_replay_full.gif")
    replay_mission_animation(npz_path, state_filter=None, stride=18, fps=8.0, save_gif_path=gif_path)
    print(f"  Saved offline replay GIF     : {gif_path} ({os.path.getsize(gif_path)/1024:.1f} KB)")
    print("lab5_visualisation.py self-test PASSED.")
