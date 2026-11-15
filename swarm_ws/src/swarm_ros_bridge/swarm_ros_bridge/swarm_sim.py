#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               simulation.py
Description:        Swarm kinematic simulation manager supporting 1st-order
                    (single-integrator), 2nd-order (double-integrator), and
                    3-DoF nonholonomic unicycle dynamics for consensus,
                    aggregation, and leader-follower formation control.
                    
Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      Multi-Agent Systems
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import numpy as np


class SwarmSimulation:
    def __init__(self, env, num_agents: int = 5, kinematics_order: int = 1, dt: float = 0.1):
        """
        env: The multi-agent Gymnasium arena instance.
        num_agents: 1 to 25.
        kinematics_order: 1 for single-integrator, 2 for double-integrator, 3 for 3-DoF unicycle.
        dt: Simulation time step.
        """
        self.env = env
        self.num_agents = max(1, min(num_agents, 25))
        self.kinematics_order = kinematics_order
        self.dt = dt

        # Default state: [x, y, vx, vy] (or [x, y, theta, 0] for 3-DoF)
        self.states = np.zeros((self.num_agents, 4), dtype=np.float32)

        # Placeholders for history tracking
        self.state_history = []
        self.command_history = []
        self.network_graph = None

    def initialize(
        self,
        start_positions: np.ndarray,
        initial_velocities: np.ndarray = None,
        initial_headings: np.ndarray = None
    ):
        """Initializes the environment, states, and network graph."""
        self.env.reset()

        start_positions = np.asarray(start_positions, dtype=np.float32)

        # Support passing either (N, 2) [x, y] or (N, 3) [x, y, theta] directly
        if start_positions.ndim == 2 and start_positions.shape[1] == 3:
            self.states = np.zeros((self.num_agents, 3), dtype=np.float32)
            self.states[:, 0:3] = start_positions
        else:
            self.states = np.zeros((self.num_agents, 4), dtype=np.float32)
            self.states[:, 0:2] = start_positions[:, 0:2]

            if initial_velocities is not None:
                self.states[:, 2:4] = initial_velocities
            elif initial_headings is not None:
                self.states[:, 2] = initial_headings
            else:
                self.states[:, 2:4] = 0.0

        self.state_history = [self.states.copy()]
        self.command_history = []

        # TODO: Initialize interaction network graph based on Network Topology class
        self.network_graph = None

    def update_states(self, commands: np.ndarray):
        """
        Updates agent states based on the selected kinematic model (vectorized).
        commands: (N, 2) array of control inputs [ux, uy].
        """
        commands = np.asarray(commands, dtype=np.float32)
        self.command_history.append(commands.copy())

        if self.kinematics_order == 1:
            # Single Integrator: Command is velocity (\dot{p}_i = u_i)
            self.states[:, 2:4] = commands
            self.states[:, 0:2] += self.states[:, 2:4] * self.dt

        elif self.kinematics_order == 2:
            # Double Integrator: Command is acceleration (\dot{p}_i = v_i, \dot{v}_i = u_i)
            self.states[:, 0:2] += self.states[:, 2:4] * self.dt
            self.states[:, 2:4] += commands * self.dt

        self.state_history.append(self.states.copy())

    def update_states_3dof(self, commands: np.ndarray, dt: float = None):
        """
        Updates the 3-DoF state array [x, y, theta] using nonholonomic unicycle kinematics.
        commands array shape: (num_agents, 2) where col 0 is v, col 1 is omega.
        """
        if dt is None:
            dt = self.dt

        commands = np.asarray(commands, dtype=np.float32)
        self.command_history.append(commands.copy())

        v = commands[:, 0]
        omega = commands[:, 1]

        # Extract current headings
        theta = self.states[:, 2]

        # Apply kinematics: x_dot = v*sin(theta), y_dot = v*cos(theta)
        self.states[:, 0] += v * np.sin(theta) * dt
        self.states[:, 1] += v * np.cos(theta) * dt
        self.states[:, 2] += omega * dt

        # Keep theta bounded between -pi and pi
        self.states[:, 2] = np.arctan2(np.sin(self.states[:, 2]), np.cos(self.states[:, 2]))

        self.state_history.append(self.states.copy())

    def finalize(
        self,
        visualizer,
        scenario_type: str,
        target_points: np.ndarray = None,
        log_filename: str = "simulation_log.npz"
    ):
        """
        Finalizes the simulation, invokes plotting functions, and saves a log file.
        """
        state_history_np = np.array(self.state_history)
        command_history_np = np.array(self.command_history)

        # 1. Save Log File
        np.savez(
            log_filename,
            states=state_history_np,
            commands=command_history_np,
            dt=self.dt,
            kinematics_order=self.kinematics_order,
            env_map=getattr(self.env, 'occupancy_map', None)
        )
        print(f"Simulation data saved to {log_filename}")

        # 2. Call Visualizations
        t_data = np.arange(len(state_history_np)) * self.dt
        scenario = scenario_type.lower().strip()

        if scenario == 'consensus':
            visualizer.plot_consensus_metrics(
                t_data=t_data,
                state_history=state_history_np,
                target_points=target_points,
                save_prompt=True
            )
        elif scenario == 'aggregation':
            visualizer.plot_aggregation_metrics(
                state_history=state_history_np,
                dt=self.dt
            )
        elif scenario == 'formation':
            visualizer.plot_formation_metrics(
                state_history=state_history_np,
                dt=self.dt
            )
        else:
            visualizer.plot_states_6_subplots(
                t_data=t_data,
                state_history=state_history_np,
                target_points=target_points,
                scenario=scenario,
                save_prompt=True
            )