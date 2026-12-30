#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               sim_lab4_init.py
Location:           <swarm_ws>/src/swarm_ros_bridge/sim_lab4_init.py
Description:        Environment Initialisation & Arena Diagnostics Script for
                    Lab 4: Swarm Aggregation & Obstacle Avoidance (COMP4241,
                    Durham University).

                    Extends the coursework `sim_aggr_init.py` with:
                      1. Full backward compatibility with the coursework YAML
                         schema (`arena_params` and `initial_conditions`),
                         writing `<swarm_ws>/sim_lab4_params.yml`.
                      2. Two Lab 4 scenarios bridging Coursework Session 04 and
                         Lecture 7 (Bio-Inspired Swarm & Aggregation):
                           - 'obstacle_aggregation' : Coursework Tasks 1-3
                             (18 m x 18 m arena with geometric obstacle and
                              boundary wall for APF vs. Density-BEECLUST).
                           - 'cue_aggregation'      : Lecture 7 Cue-Modulated
                             BEECLUST over a bimodal Gaussian scalar field
                             (Global Peak I_G=1.00 vs. Local Peak I_L=0.42)
                             with optional obstacle/wall between peaks.
                      3. Deterministic RNG seeding (`--seed`) and minimum
                         inter-agent spawn clearance so APF, Density-BEECLUST,
                         and Cue-BEECLUST runs start from identical, collision-
                         free initial conditions for fair sensitivity sweeps.
                      4. Quantitative arena & cue-field diagnostics (free area,
                         swarm density, initial dispersion D(0), and predicted
                         Hill waiting times tau(I_G) vs. tau(I_L)).
                      5. Headless high-DPI environment preview PNG saved to
                         `<swarm_ws>/results/lab4_env_preview_<scenario>.png`
                         (with optional `--show` X11 popup).

Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      COMP4241 Robotics & Autonomous Systems
Date Created:       September 2026 (Updated December 2026 for Lab 4)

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

# ANSI styling for student-facing terminal notices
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
    # Expected layout: <swarm_ws>/src/swarm_ros_bridge/sim_lab4_init.py
    if here.parent.name == "src":
        return here.parent.parent
    return Path.cwd().resolve()


def is_free_space(
    x: float,
    y: float,
    env_size: float,
    has_obstacle: bool,
    wall_type: str,
    obs_x: float,
    obs_y: float,
    obs_radius: float,
    margin: float = 1.0,
) -> bool:
    """Return True if (x, y) is safely clear of outer walls, internal walls, and obstacle."""
    if x < margin or x > env_size - margin or y < margin or y > env_size - margin:
        return False

    map_center = env_size / 2.0

    if has_obstacle:
        # Conservative bounding-box clearance (safe for circular, square, and triangle)
        if abs(x - obs_x) < (obs_radius + margin) and abs(y - obs_y) < (obs_radius + margin):
            return False

    if wall_type == "vertical":
        if abs(x - map_center) < margin and y < map_center + margin:
            return False

    if wall_type == "s_curve":
        stem1 = (abs(x - env_size * 0.4) < margin) and (y < env_size * 0.4 + margin)
        arm1 = (abs(y - env_size * 0.4) < margin) and (env_size * 0.4 - margin < x < env_size * 0.6 + margin)
        if stem1 or arm1:
            return False

        stem2 = (abs(x - env_size * 0.6) < margin) and (y > env_size * 0.6 - margin)
        arm2 = (abs(y - env_size * 0.6) < margin) and (env_size * 0.4 - margin < x < env_size * 0.6 + margin)
        if stem2 or arm2:
            return False

    return True


def evaluate_cue_field(
    points: np.ndarray,
    cue_cfg: Dict[str, Any],
) -> np.ndarray:
    """
    Evaluate Lecture 7 bimodal Gaussian scalar cue field I(p) in [0, 1]:
      I(p) = clip(I_G * exp(-||p - c_G||^2 / (2*sigma_G^2))
                + I_L * exp(-||p - c_L||^2 / (2*sigma_L^2)), 0, 1)
    """
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    if not cue_cfg.get("enabled", False):
        return np.zeros(pts.shape[0], dtype=float)

    g = cue_cfg["global_peak"]
    l = cue_cfg["local_peak"]
    cg = np.asarray(g["center"], dtype=float)
    cl = np.asarray(l["center"], dtype=float)
    dg2 = np.sum((pts - cg) ** 2, axis=1)
    dl2 = np.sum((pts - cl) ** 2, axis=1)

    val = (
        float(g["intensity"]) * np.exp(-dg2 / (2.0 * float(g["sigma"]) ** 2))
        + float(l["intensity"]) * np.exp(-dl2 / (2.0 * float(l["sigma"]) ** 2))
    )
    return np.clip(val, 0.0, 1.0)


def hill_wait_time(intensity: float, tau_max: float = 40.0, k_half: float = 0.60, hill_n: float = 3.0) -> float:
    """Lecture 7 BEECLUST Hill waiting-time law: tau(I) = tau_max * I^n / (I^n + K^n)."""
    val = max(0.0, float(intensity))
    if val <= 0.0:
        return 0.0
    num = (val ** hill_n)
    den = num + (float(k_half) ** hill_n)
    return float(tau_max) * (num / den) if den > 1e-12 else 0.0


def compute_arena_diagnostics(
    env_size: float,
    initial_positions: np.ndarray,
    has_obstacle: bool,
    wall_type: str,
    obs_x: float,
    obs_y: float,
    obs_radius: float,
    cue_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute free-space ratio, swarm density, initial dispersion, and cue diagnostics."""
    n = int(len(initial_positions))
    centroid = np.mean(initial_positions, axis=0)
    radii = np.linalg.norm(initial_positions - centroid, axis=1)
    init_dispersion = float(np.mean(radii))  # Lecture 7 D(t) = (1/N) sum ||p_i - p_bar||

    if n > 1:
        diff = initial_positions[:, None, :] - initial_positions[None, :, :]
        dmat = np.linalg.norm(diff, axis=2)
        mean_pairwise = float(np.sum(dmat) / (n * (n - 1)))
        np.fill_diagonal(dmat, np.inf)
        min_pairwise = float(np.min(dmat))
    else:
        mean_pairwise = 0.0
        min_pairwise = 0.0

    # Estimate navigable free-space area on a 36x36 grid (0.5 m spacing)
    grid = np.linspace(0.25, env_size - 0.25, 36)
    free_cells = 0
    for gx in grid:
        for gy in grid:
            if is_free_space(float(gx), float(gy), env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=0.45):
                free_cells += 1
    free_ratio = free_cells / float(len(grid) ** 2)
    free_area_m2 = free_ratio * (env_size ** 2)
    density = n / max(free_area_m2, 1e-6)

    # Check whether obstacle overlaps wall or cue peak centers
    obstacle_wall_warning = False
    if has_obstacle and wall_type != "none":
        if not is_free_space(obs_x, obs_y, env_size, False, wall_type, 0.0, 0.0, 0.0, margin=obs_radius + 0.5):
            obstacle_wall_warning = True

    cue_diag: Dict[str, Any] = {"enabled": bool(cue_cfg.get("enabled", False))}
    if cue_cfg.get("enabled", False):
        g = cue_cfg["global_peak"]
        l = cue_cfg["local_peak"]
        cg = np.asarray(g["center"], dtype=float)
        cl = np.asarray(l["center"], dtype=float)
        d_g = np.linalg.norm(initial_positions - cg, axis=1)
        d_l = np.linalg.norm(initial_positions - cl, axis=1)
        init_in_global = int(np.sum(d_g <= float(g["zone_radius"])))
        init_in_local = int(np.sum(d_l <= float(l["zone_radius"])))
        hill_ref = cue_cfg["hill_reference"]
        tau_g = hill_wait_time(g["intensity"], hill_ref["tau_max"], hill_ref["K"], hill_ref["n"])
        tau_l = hill_wait_time(l["intensity"], hill_ref["tau_max"], hill_ref["K"], hill_ref["n"])
        peak_blocked = (
            not is_free_space(float(cg[0]), float(cg[1]), env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=0.8)
            or not is_free_space(float(cl[0]), float(cl[1]), env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=0.8)
        )
        cue_diag.update({
            "peak_separation_m": round(float(np.linalg.norm(cg - cl)), 2),
            "init_global_count": init_in_global,
            "init_local_count":  init_in_local,
            "tau_global_ref_s":  round(tau_g, 2),
            "tau_local_ref_s":   round(tau_l, 2),
            "contrast_ratio":    round(tau_g / max(tau_l, 1e-6), 2),
            "peak_blocked":      bool(peak_blocked),
        })

    return {
        "free_area_ratio":       round(free_ratio, 3),
        "free_area_m2":          round(free_area_m2, 1),
        "agent_density_per_m2":  round(density, 4),
        "initial_dispersion_m":  round(init_dispersion, 3),
        "initial_mean_dist_m":   round(mean_pairwise, 3),
        "initial_min_dist_m":    round(min_pairwise, 3),
        "obstacle_wall_warning": bool(obstacle_wall_warning),
        "cue_diagnostics":       cue_diag,
    }


def preview_environment(
    env_size: float,
    initial_positions: np.ndarray,
    initial_headings: np.ndarray,
    has_obstacle: bool,
    wall_type: str,
    obs_x: float,
    obs_y: float,
    obs_radius: float,
    obs_shape: str,
    scenario: str,
    cue_cfg: Dict[str, Any],
    diag: Dict[str, Any],
    save_path: Path,
    show: bool = False,
) -> Path:
    """
    Save a high-DPI light-mode preview of the Lab 4 arena showing obstacles,
    walls, optional bimodal Lecture 7 cue field, and initial agent spawns.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(0.0, env_size)
    ax.set_ylim(0.0, env_size)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", color="#94A3B8", alpha=0.50, zorder=0)

    # 1. Optional Lecture 7 bimodal Gaussian scalar cue field background
    if cue_cfg.get("enabled", False):
        xs = np.linspace(0.0, env_size, 140)
        ys = np.linspace(0.0, env_size, 140)
        XX, YY = np.meshgrid(xs, ys)
        grid_pts = np.column_stack((XX.ravel(), YY.ravel()))
        ZZ = evaluate_cue_field(grid_pts, cue_cfg).reshape(XX.shape)
        levels = np.linspace(0.05, 1.0, 14)
        cf = ax.contourf(XX, YY, ZZ, levels=levels, cmap="YlOrBr", alpha=0.55, zorder=1)
        cbar = fig.colorbar(cf, ax=ax, fraction=0.042, pad=0.02)
        cbar.set_label("Normalized Cue Intensity $I(x,y)$", fontsize=9.5, fontweight="bold", color="#0F172A")

        g = cue_cfg["global_peak"]
        l = cue_cfg["local_peak"]
        ax.add_patch(patches.Circle(
            tuple(g["center"]), float(g["zone_radius"]),
            fill=False, edgecolor="#047857", linestyle="--", linewidth=2.0,
            label=f"Global Peak Zone ($I_G={g['intensity']:.2f}, R_G={g['zone_radius']:.1f}$ m)",
            zorder=2,
        ))
        ax.add_patch(patches.Circle(
            tuple(l["center"]), float(l["zone_radius"]),
            fill=False, edgecolor="#92400E", linestyle=":", linewidth=2.0,
            label=f"Local Peak Zone ($I_L={l['intensity']:.2f}, R_L={l['zone_radius']:.1f}$ m)",
            zorder=2,
        ))
        ax.text(
            g["center"][0], g["center"][1] + float(g["zone_radius"]) + 0.45,
            f"Global Peak ($I_G={g['intensity']:.2f}$)",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#047857", lw=1.0),
            zorder=7,
        )
        ax.text(
            l["center"][0], l["center"][1] + float(l["zone_radius"]) + 0.45,
            f"Local Peak ($I_L={l['intensity']:.2f}$)",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#78350F",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor="#B45309", lw=1.0),
            zorder=7,
        )

    # 2. Internal boundary walls
    map_center = env_size / 2.0
    wall_width = 0.03 * env_size
    if wall_type == "vertical":
        ax.add_patch(patches.Rectangle(
            (map_center - wall_width / 2.0, 0.0), wall_width, map_center,
            facecolor="#475569", edgecolor="#0F172A", linewidth=1.2, alpha=0.80,
            label="Internal Wall (Vertical)", zorder=3,
        ))
    elif wall_type == "s_curve":
        w_thick = wall_width * 1.5
        ax.add_patch(patches.Rectangle(
            (env_size * 0.4 - w_thick / 2.0, 0.0), w_thick, env_size * 0.4,
            facecolor="#475569", edgecolor="#0F172A", linewidth=1.1, alpha=0.80,
            label="Internal Wall (S-Curve)", zorder=3,
        ))
        ax.add_patch(patches.Rectangle(
            (env_size * 0.4 - w_thick / 2.0, env_size * 0.4 - w_thick / 2.0),
            env_size * 0.2 + w_thick, w_thick,
            facecolor="#475569", edgecolor="#0F172A", linewidth=1.1, alpha=0.80, zorder=3,
        ))
        ax.add_patch(patches.Rectangle(
            (env_size * 0.6 - w_thick / 2.0, env_size * 0.6), w_thick, env_size * 0.4,
            facecolor="#475569", edgecolor="#0F172A", linewidth=1.1, alpha=0.80, zorder=3,
        ))
        ax.add_patch(patches.Rectangle(
            (env_size * 0.4 - w_thick / 2.0, env_size * 0.6 - w_thick / 2.0),
            env_size * 0.2 + w_thick, w_thick,
            facecolor="#475569", edgecolor="#0F172A", linewidth=1.1, alpha=0.80, zorder=3,
        ))

    # 3. Geometric obstacle + Khatib influence margin
    if has_obstacle:
        if obs_shape == "circular":
            ax.add_patch(patches.Circle(
                (obs_x, obs_y), obs_radius,
                facecolor="#DC2626", edgecolor="#7F1D1D", linewidth=1.4, alpha=0.65,
                label=f"Obstacle ({obs_shape}, r={obs_radius:.1f} m)", zorder=4,
            ))
        elif obs_shape == "square":
            ax.add_patch(patches.Rectangle(
                (obs_x - obs_radius, obs_y - obs_radius), obs_radius * 2.0, obs_radius * 2.0,
                facecolor="#DC2626", edgecolor="#7F1D1D", linewidth=1.4, alpha=0.65,
                label=f"Obstacle ({obs_shape}, half-w={obs_radius:.1f} m)", zorder=4,
            ))
        elif obs_shape == "triangle":
            polygon = patches.Polygon(
                [
                    [obs_x - obs_radius, obs_y - obs_radius],
                    [obs_x + obs_radius, obs_y - obs_radius],
                    [obs_x, obs_y + obs_radius],
                ],
                facecolor="#DC2626", edgecolor="#7F1D1D", linewidth=1.4, alpha=0.65,
                label=f"Obstacle ({obs_shape}, r={obs_radius:.1f} m)", zorder=4,
            )
            ax.add_patch(polygon)
        # Repulsive influence boundary (obs_radius + 1.5 m default Khatib safe_margin)
        ax.add_patch(patches.Circle(
            (obs_x, obs_y), obs_radius + 1.5,
            fill=False, edgecolor="#DC2626", linestyle=":", linewidth=1.2, alpha=0.65,
            label="APF Obstacle Margin ($d_0 = r + 1.5$ m)", zorder=3,
        ))

    # 4. Initial agent spawn positions, headings, and initial swarm centroid
    ax.scatter(
        initial_positions[:, 0], initial_positions[:, 1],
        c="#6D28D9", edgecolors="#FFFFFF", linewidths=0.8,
        marker="o", s=68, alpha=0.92, label="Initial Agent Spawns", zorder=5,
    )
    ax.quiver(
        initial_positions[:, 0], initial_positions[:, 1],
        np.cos(initial_headings), np.sin(initial_headings),
        color="#312E81", alpha=0.75, scale=24, width=0.0045, headwidth=3.8, zorder=5,
    )
    for idx, pos in enumerate(initial_positions):
        ax.text(
            pos[0] + 0.25, pos[1] + 0.25, f"A{idx}",
            fontsize=8.2, fontweight="bold", color="#0F172A", zorder=6,
        )

    centroid = np.mean(initial_positions, axis=0)
    ax.scatter(
        centroid[0], centroid[1],
        marker="D", s=95, facecolor="#FEF08A", edgecolor="#0F172A", linewidths=1.3,
        label=f"Initial Centroid ($D_0={diag['initial_dispersion_m']:.2f}$ m)", zorder=6,
    )

    obs_desc = f"{obs_shape} (r={obs_radius:.1f}m)" if has_obstacle else "none"
    title_str = (
        f"Lab 4 Environment Preview: {scenario.replace('_', ' ').title()} (N={len(initial_positions)})\n"
        f"Wall: {wall_type} | Obstacle: {obs_desc} | "
        f"Init Dispersion D(0)={diag['initial_dispersion_m']:.2f} m | Free Area={diag['free_area_ratio']*100:.0f}%"
    )
    ax.set_title(title_str, fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlabel("x (m)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("y (m)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2,
        frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8,
    )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220, facecolor="#FFFFFF", bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return save_path


def generate_lab4_params(
    scenario: str = "obstacle_aggregation",
    num_agents: int = 15,
    has_obstacle: bool = True,
    wall_type: str = "vertical",
    obs_shape: str = "square",
    num_obstacles: int = 1,
    obs_size: float = 1.2,
    obs_pos: Optional[Sequence[float]] = None,
    enable_cue_field: Optional[bool] = None,
    global_peak: Optional[Sequence[float]] = None,
    local_peak: Optional[Sequence[float]] = None,
    sensing_radius: float = 5.0,
    min_spawn_dist: float = 1.2,
    seed: int = 42,
    allow_extended_n: bool = False,
    output_yaml: Optional[str] = None,
    preview_out: Optional[str] = None,
    show_preview: bool = False,
) -> Tuple[Path, Path]:
    """
    Validate parameters, generate collision-free initial positions/headings and
    interaction graph, write `<swarm_ws>/sim_lab4_params.yml`, and save the
    preview figure under `<swarm_ws>/results/`.
    """
    if scenario not in ("obstacle_aggregation", "cue_aggregation"):
        print(f"\n[ERROR] Unknown scenario '{scenario}'. Use 'obstacle_aggregation' or 'cue_aggregation'.")
        sys.exit(1)

    max_n = 35 if allow_extended_n else 20
    if not (8 <= num_agents <= max_n):
        print(f"\n[ERROR] Requested {num_agents} agents; allowed range is 8 to {max_n}.")
        if not allow_extended_n and num_agents > 20:
            print("        (Pass --allow-extended-n for large-swarm sensitivity studies up to 35 agents.)")
        sys.exit(1)

    valid_walls = ("none", "vertical", "s_curve")
    if wall_type not in valid_walls:
        print(f"\n[WARNING] Invalid wall_type '{wall_type}'. Must be one of {valid_walls}. Overriding to 'vertical'.")
        wall_type = "vertical"

    env_size = 18.0  # Fixed 18 m x 18 m arena matching coursework sim_aggr_init.py
    rng = np.random.default_rng(int(seed))

    # =========================================================
    # VALIDATION: Obstacle rules (backward-compatible with coursework)
    # =========================================================
    if has_obstacle:
        if num_obstacles > 1:
            print(f"\n[WARNING] Standard simulation supports 1 obstacle. Overriding num_obstacles={num_obstacles} -> 1.")
            num_obstacles = 1
        elif num_obstacles < 1:
            num_obstacles = 1

        if not (1.0 <= obs_size <= 3.5):
            print(f"\n[WARNING] Obstacle size {obs_size} is out of bounds (1.0 to 3.5). Overriding to 1.8.")
            obs_size = 1.8

        valid_shapes = ("circular", "square", "triangle")
        if obs_shape not in valid_shapes:
            print(f"\n[WARNING] Invalid shape '{obs_shape}'. Must be one of {valid_shapes}. Overriding to 'circular'.")
            obs_shape = "circular"

        obs_radius = float(obs_size)
        safe_margin = obs_radius + 1.0
        if obs_pos is not None and len(obs_pos) == 2:
            obs_x = max(safe_margin, min(env_size - safe_margin, float(obs_pos[0])))
            obs_y = max(safe_margin, min(env_size - safe_margin, float(obs_pos[1])))
        else:
            obs_x, obs_y = env_size / 2.0, env_size / 2.0
    else:
        num_obstacles = 0
        obs_radius = 0.0
        obs_x, obs_y = env_size / 2.0, env_size / 2.0
        obs_shape = "none"

    # =========================================================
    # LECTURE 7 BIMODAL SCALAR CUE FIELD (for Cue-Modulated BEECLUST)
    # =========================================================
    cue_on = (scenario == "cue_aggregation") if enable_cue_field is None else bool(enable_cue_field)
    g_center = [float(global_peak[0]), float(global_peak[1])] if (global_peak is not None and len(global_peak) == 2) else [13.2, 9.0]
    l_center = [float(local_peak[0]), float(local_peak[1])] if (local_peak is not None and len(local_peak) == 2) else [4.8, 9.0]

    cue_cfg: Dict[str, Any] = {
        "enabled": cue_on,
        "global_peak": {
            "center":      [round(g_center[0], 3), round(g_center[1], 3)],
            "intensity":   1.00,
            "sigma":       2.60,   # Scaled proportionally to Lecture 7 (0.24 / 2.0 * 18 ~ 2.2-2.6 m)
            "zone_radius": 3.60,   # Evaluation radius R_G (Lecture 7: 0.36 / 2.0 * 18 ~ 3.2-3.6 m)
        },
        "local_peak": {
            "center":      [round(l_center[0], 3), round(l_center[1], 3)],
            "intensity":   0.42,   # Lecture 7 exact local-to-global intensity contrast
            "sigma":       2.00,
            "zone_radius": 2.80,   # Evaluation radius R_L
        },
        "hill_reference": {
            "tau_max": 40.0,
            "K":       0.60,
            "n":       3.0,
        },
    }

    # =========================================================
    # RANDOM INITIAL SCATTER (Collision-Free, Dispersed, Reproducible)
    # =========================================================
    initial_positions_list: List[List[float]] = []
    cur_min_dist = max(0.3, float(min_spawn_dist))
    attempts = 0
    max_attempts = 20000

    while len(initial_positions_list) < num_agents:
        attempts += 1
        if attempts > max_attempts and cur_min_dist > 0.3:
            cur_min_dist = max(0.3, cur_min_dist * 0.75)
            attempts = 0
        elif attempts > max_attempts * 2:
            print("\n[ERROR] Could not place collision-free agents; reduce obstacle size or agent count.")
            sys.exit(1)

        px = float(rng.uniform(1.0, env_size - 1.0))
        py = float(rng.uniform(1.0, env_size - 1.0))
        if not is_free_space(px, py, env_size, has_obstacle, wall_type, obs_x, obs_y, obs_radius, margin=1.5):
            continue
        if initial_positions_list:
            dists = [math.hypot(px - q[0], py - q[1]) for q in initial_positions_list]
            if min(dists) < cur_min_dist:
                continue
        initial_positions_list.append([round(px, 4), round(py, 4)])

    initial_positions = np.array(initial_positions_list, dtype=float)
    initial_headings = np.round(rng.uniform(0.0, 2.0 * math.pi, size=num_agents), 4)

    # Fully Connected Network (preserves coursework schema) + Initial Proximity Graph
    A_fully = np.ones((num_agents, num_agents), dtype=int)
    np.fill_diagonal(A_fully, 0)

    A_prox = np.zeros((num_agents, num_agents), dtype=int)
    for i in range(num_agents):
        for j in range(i + 1, num_agents):
            if float(np.linalg.norm(initial_positions[i] - initial_positions[j])) <= float(sensing_radius):
                A_prox[i, j] = 1
                A_prox[j, i] = 1

    diag = compute_arena_diagnostics(
        env_size=env_size,
        initial_positions=initial_positions,
        has_obstacle=has_obstacle,
        wall_type=wall_type,
        obs_x=obs_x,
        obs_y=obs_y,
        obs_radius=obs_radius,
        cue_cfg=cue_cfg,
    )

    # =========================================================
    # WRITE YAML CONFIGURATION (100% compatible with coursework schema)
    # =========================================================
    ws_root = _default_workspace_root()
    yaml_path = Path(output_yaml).resolve() if output_yaml else (ws_root / "sim_lab4_params.yml")
    if preview_out:
        preview_path = Path(preview_out).resolve()
    else:
        preview_path = ws_root / "results" / f"lab4_env_preview_{scenario}.png"

    params: Dict[str, Any] = {
        "scenario_type": scenario,
        "arena_params": {
            "num_agents":      int(num_agents),
            "env_size_x":      float(env_size),
            "env_size_y":      float(env_size),
            "num_obstacles":   int(num_obstacles),
            "obstacle_pos":    [round(float(obs_x), 4), round(float(obs_y), 4)],
            "obstacle_radius": float(obs_radius),
            "obstacle_shape":  str(obs_shape),
            "wall_type":       str(wall_type),
        },
        "initial_conditions": {
            "positions":        initial_positions.tolist(),
            "headings":         initial_headings.tolist(),
            "adjacency_matrix": A_fully.tolist(),
        },
        "cue_field": cue_cfg,
        "lab4_metadata": {
            "seed":                  int(seed),
            "min_spawn_dist":        round(float(cur_min_dist), 3),
            "sensing_radius":        float(sensing_radius),
            "adjacency_matrix_prox": A_prox.tolist(),
            "arena_diagnostics":     diag,
        },
    }

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(params, fh, default_flow_style=False, sort_keys=False)

    saved_preview = preview_environment(
        env_size=env_size,
        initial_positions=initial_positions,
        initial_headings=initial_headings,
        has_obstacle=has_obstacle,
        wall_type=wall_type,
        obs_x=obs_x,
        obs_y=obs_y,
        obs_radius=obs_radius,
        obs_shape=obs_shape,
        scenario=scenario,
        cue_cfg=cue_cfg,
        diag=diag,
        save_path=preview_path,
        show=show_preview,
    )

    # =========================================================
    # CONSOLE SUMMARY & ARENA / CUE DIAGNOSTICS
    # =========================================================
    print("\n" + "=" * 74)
    print("  LAB 4: SWARM AGGREGATION & OBSTACLE AVOIDANCE — INITIALISATION SUMMARY")
    print("=" * 74)
    print(f"  Scenario         : {scenario.replace('_', ' ').title()}")
    print(f"  Total Agents (N) : {num_agents}  (Random Seed: {seed} — keep fixed for fair sweeps)")
    print(f"  Arena Size       : {env_size:.1f} m x {env_size:.1f} m  |  Walls: {wall_type}")
    print(f"  Obstacle         : {has_obstacle}  |  Shape: {obs_shape}  |  Size: {obs_radius:.2f} m  |  Pos: [{obs_x:.1f}, {obs_y:.1f}]")
    print("-" * 74)
    print("  Arena & Initial Swarm Diagnostics:")
    print(
        f"    Free Space     : {diag['free_area_m2']:.1f} m^2 ({diag['free_area_ratio']*100:.1f}%)  |  "
        f"Swarm Density = {diag['agent_density_per_m2']:.4f} agents/m^2"
    )
    print(
        f"    Initial Spread : Dispersion D(0) = {diag['initial_dispersion_m']:.2f} m  |  "
        f"Mean Dist = {diag['initial_mean_dist_m']:.2f} m  |  Min Sep = {diag['initial_min_dist_m']:.2f} m"
    )
    if cue_cfg["enabled"]:
        cd = diag["cue_diagnostics"]
        print("-" * 74)
        print("  Lecture 7 Bimodal Cue Field Diagnostics (Hill Law Ref: tau_max=40s, K=0.60, n=3):")
        print(
            f"    Global Peak c_G: {cue_cfg['global_peak']['center']}  "
            f"(I_G={cue_cfg['global_peak']['intensity']:.2f}, R_G={cue_cfg['global_peak']['zone_radius']:.1f} m, "
            f"tau_ref={cd['tau_global_ref_s']:.1f} s, init={cd['init_global_count']}/{num_agents})"
        )
        print(
            f"    Local Peak  c_L: {cue_cfg['local_peak']['center']}  "
            f"(I_L={cue_cfg['local_peak']['intensity']:.2f}, R_L={cue_cfg['local_peak']['zone_radius']:.1f} m, "
            f"tau_ref={cd['tau_local_ref_s']:.1f} s, init={cd['init_local_count']}/{num_agents})"
        )
        print(
            f"    Peak Separation: {cd['peak_separation_m']:.2f} m  |  "
            f"Waiting-Time Contrast tau(I_G)/tau(I_L) = {cd['contrast_ratio']:.2f}x"
        )
        if cd["peak_blocked"]:
            print(_color(
                "  [WARNING] One of the cue peak centers overlaps an obstacle or wall! Adjust --obs-pos or --wall-type.",
                _ANSI_AMBER_BOLD,
            ))
    if diag["obstacle_wall_warning"]:
        print(_color(
            "  [WARNING] Obstacle sits very close to an internal wall; APF agents may encounter a local minimum trap!",
            _ANSI_AMBER_BOLD,
        ))
    print("=" * 74)

    rel_yaml = os.path.relpath(yaml_path, os.getcwd())
    rel_png = os.path.relpath(saved_preview, os.getcwd())
    print("\n" + _color("-" * 74, _ANSI_GREEN_BOLD))
    print(_color("  SAVED LAB 4 INITIALISATION FILES:", _ANSI_GREEN_BOLD))
    print(_color(f"    ✓ Parameter YAML   : {rel_yaml}", _ANSI_GREEN_BOLD))
    print(_color(f"    ✓ Preview Figure   : {rel_png}", _ANSI_GREEN_BOLD))
    print(_color("  Tip: Keep sim_lab4_params.yml unchanged across APF and BEECLUST runs for fair comparison.", _ANSI_GREEN))
    print(_color("       For coursework submission, copy the YAML as <student_ID>_AggrConfig_tsk1.yml.", _ANSI_GREEN))
    print(_color("-" * 74, _ANSI_GREEN_BOLD) + "\n")

    return yaml_path, saved_preview


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Lab 4 Environment Initialiser (Swarm Aggregation, Obstacle Avoidance & Lecture 7 BEECLUST)."
    )
    p.add_argument("--scenario", choices=["obstacle_aggregation", "cue_aggregation"], default=None,
                   help="Override scenario ('obstacle_aggregation' for Coursework Tasks 1-3, 'cue_aggregation' for Lecture 7).")
    p.add_argument("--num-agents", type=int, default=None, help="Override total number of agents (coursework: 8-20).")
    p.add_argument("--wall-type", choices=["none", "vertical", "s_curve"], default=None,
                   help="Override internal wall layout.")
    p.add_argument("--no-obstacle", action="store_true", help="Disable the geometric obstacle.")
    p.add_argument("--has-obstacle", action="store_true", help="Explicitly enable the geometric obstacle.")
    p.add_argument("--obs-shape", choices=["circular", "square", "triangle"], default=None,
                   help="Override geometric obstacle shape.")
    p.add_argument("--obs-size", type=float, default=None, help="Override obstacle radius/half-width (1.0-3.5 m).")
    p.add_argument("--obs-pos", type=float, nargs=2, metavar=("X", "Y"), default=None,
                   help="Override obstacle [x, y] position in 18x18 m arena.")
    p.add_argument("--enable-cue", action="store_true", help="Force-enable bimodal Lecture 7 cue field even in obstacle_aggregation.")
    p.add_argument("--disable-cue", action="store_true", help="Force-disable cue field.")
    p.add_argument("--global-peak", type=float, nargs=2, metavar=("XG", "YG"), default=None,
                   help="Override Global Peak center c_G (default: 13.2 9.0).")
    p.add_argument("--local-peak", type=float, nargs=2, metavar=("XL", "YL"), default=None,
                   help="Override Local Peak center c_L (default: 4.8 9.0).")
    p.add_argument("--sensing-radius", type=float, default=None, help="Initial proximity sensing radius metadata (m).")
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducible sensitivity sweeps.")
    p.add_argument("--allow-extended-n", action="store_true", help="Allow up to 35 agents for swarm-size sensitivity sweeps.")
    p.add_argument("--out-yaml", default=None, help="Custom output YAML path (default: <swarm_ws>/sim_lab4_params.yml).")
    p.add_argument("--preview-out", default=None, help="Custom preview PNG path.")
    p.add_argument("--show", action="store_true", help="Optionally open an X11 preview window in addition to saving PNG.")
    return p


if __name__ == "__main__":
    # =========================================================================
    # STUDENT TASK 1: Environment Configuration (Lab 4 & Aggregation Coursework)
    #   Step 1: Choose your scenario by uncommenting ONE line below:
    #             'obstacle_aggregation' -> Coursework Tasks 1-3 (APF vs Density-BEECLUST)
    #             'cue_aggregation'      -> Lecture 7 Cue-Modulated BEECLUST (Global vs Local peak)
    #   Step 2: Configure the arena parameters (or override via CLI flags during sweeps).
    #   Step 3: Run from `/workspace/swarm_ws`:
    #             python3 src/swarm_ros_bridge/sim_lab4_init.py
    # =========================================================================
    active_scenario_setting = "obstacle_aggregation"
    # active_scenario_setting = "cue_aggregation"

    seed_setting = 42  # Keep constant across APF and BEECLUST runs for fair comparison!

    # 1. Swarm size (Coursework valid range: 8 to 20; Lecture 7 sweep: try 8, 12, 16, 20)
    num_agents_setting = 15

    # 2. Boundary wall configuration ('none', 'vertical', 's_curve')
    wall_type_setting = "vertical"

    # 3. Geometric obstacle configuration
    has_obs_setting = True
    obs_shape_setting = "square"     # Options: 'circular', 'square', 'triangle'
    obs_size_setting = 1.2           # Half-width / radius (1.0 to 3.5 m)
    obs_pos_setting = [5.0, 9.0]     # [x, y] coordinates in the 18 m x 18 m arena

    # Defaults specifically tailored for Lecture 7 'cue_aggregation' (clean bimodal arena)
    cue_defaults = {
        "wall_type":    "none",
        "has_obstacle": False,
        "obs_shape":    "circular",
        "obs_size":     1.2,
        "obs_pos":      [9.0, 9.0],
    }

    args = _build_arg_parser().parse_args()
    scenario = args.scenario if args.scenario is not None else active_scenario_setting
    seed = args.seed if args.seed is not None else seed_setting
    num_agents = args.num_agents if args.num_agents is not None else num_agents_setting

    if scenario == "cue_aggregation":
        default_wall = cue_defaults["wall_type"]
        default_has_obs = cue_defaults["has_obstacle"]
        default_shape = cue_defaults["obs_shape"]
        default_size = cue_defaults["obs_size"]
        default_pos = cue_defaults["obs_pos"]
    else:
        default_wall = wall_type_setting
        default_has_obs = has_obs_setting
        default_shape = obs_shape_setting
        default_size = obs_size_setting
        default_pos = obs_pos_setting

    if args.no_obstacle:
        has_obs = False
    elif args.has_obstacle:
        has_obs = True
    else:
        has_obs = default_has_obs

    enable_cue: Optional[bool] = None
    if args.enable_cue:
        enable_cue = True
    elif args.disable_cue:
        enable_cue = False

    generate_lab4_params(
        scenario=scenario,
        num_agents=num_agents,
        has_obstacle=has_obs,
        wall_type=args.wall_type if args.wall_type is not None else default_wall,
        obs_shape=args.obs_shape if args.obs_shape is not None else default_shape,
        num_obstacles=1 if has_obs else 0,
        obs_size=args.obs_size if args.obs_size is not None else default_size,
        obs_pos=args.obs_pos if args.obs_pos is not None else default_pos,
        enable_cue_field=enable_cue,
        global_peak=args.global_peak,
        local_peak=args.local_peak,
        sensing_radius=args.sensing_radius if args.sensing_radius is not None else 5.0,
        seed=seed,
        allow_extended_n=args.allow_extended_n,
        output_yaml=args.out_yaml,
        preview_out=args.preview_out,
        show_preview=args.show,
    )
