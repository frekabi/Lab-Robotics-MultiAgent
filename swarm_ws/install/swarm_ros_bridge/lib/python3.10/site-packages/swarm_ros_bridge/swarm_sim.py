#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               [Insert Filename Here, e.g., agent_node.py]
Description:        [Briefly describe what this script does, e.g., ROS 2 Agent 
                    Node for simulating average consensus and leader-follower 
                    formation control.]
                    
Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      [Insert Module Name/Code, e.g., Multi-Agent Systems]
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import os

class SwarmSimulation:
    def __init__(self, env, num_agents: int = 5, kinematics_order: int = 1, dt: float = 0.1):
        """
        env: The multi-agent Gymnasium arena instance.
        num_agents: 1 to 25.
        kinematics_order: 1 for single-integrator, 2 for double-integrator.
        dt: Simulation time step.
        """
        self.env = env
        self.num_agents = max(1, min(num_agents, 25))
        self.kinematics_order = kinematics_order
        self.dt = dt
        
        # State: [x, y, vx, vy]
        self.states = np.zeros((self.num_agents, 4), dtype=np.float32)
        
        # Placeholders for history tracking
        self.state_history = []
        self.command_history = []

    def initialize(self, start_positions: np.ndarray, initial_velocities: np.ndarray = None):
        """Initializes the environment, states, and network graph."""
        self.env.reset()
        
        self.states[:, 0:2] = start_positions
        if initial_velocities is not None:
            self.states[:, 2:4] = initial_velocities
        else:
            self.states[:, 2:4] = 0.0
            
        self.state_history = [self.states.copy()]
        self.command_history = []
        
        # TODO: Initialize interaction network graph based on Network Topology class
        self.network_graph = None 

    def update_states(self, commands: np.ndarray):
        """
        Updates agent states based on the selected kinematic model.
        commands: (N, 2) array of control inputs [ux, uy].
        """
        self.command_history.append(commands.copy())
        
        for i in range(self.num_agents):
            if self.kinematics_order == 1:
                # Single Integrator: Command is velocity
                # $\dot{\mathbf{p}}_i = \mathbf{u}_i$
                self.states[i, 2:4] = commands[i] # Update velocity directly
                self.states[i, 0:2] += self.states[i, 2:4] * self.dt # Update position
                
            elif self.kinematics_order == 2:
                # Double Integrator: Command is acceleration
                # $\dot{\mathbf{p}}_i = \mathbf{v}_i, \quad \dot{\mathbf{v}}_i = \mathbf{u}_i$
                self.states[i, 0:2] += self.states[i, 2:4] * self.dt # Update position
                self.states[i, 2:4] += commands[i] * self.dt         # Update velocity

        self.state_history.append(self.states.copy())

    def update_states_3dof(self, commands, dt):
        """
        Updates the 3-DoF state array [x, y, theta] using nonholonomic unicycle kinematics.
        commands array shape: (num_agents, 2) where col 0 is v, col 1 is omega.
        """
        # states shape is (num_agents, 3)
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

    def finalize(self, visualizer, scenario_type: str, target_points: np.ndarray, log_filename: str = "simulation_log.npz"):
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
            env_map=self.env.occupancy_map
        )
        print(f"Simulation data saved to {log_filename}")

        # 2. Call Visualizations
        t_data = np.arange(0, len(state_history_np) * self.dt, self.dt)
        
        visualizer.plot_states_6_subplots(t_data, state_history_np, target_points)
        if scenario_type == 'consensus':
            visualizer.plot_consensus_metrics(np.array(self.state_history), target_points)
        elif scenario_type == 'aggregation':
            visualizer.plot_aggregation_metrics(np.array(self.state_history))