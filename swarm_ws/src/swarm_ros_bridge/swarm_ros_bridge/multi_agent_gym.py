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
import gymnasium as gym
from gymnasium import spaces

class MultiAgentArena(gym.Env):
    """
    A Gymnasium-compatible environment for multi-agent robotic simulations.
    Handles continuous physical states and a discrete occupancy map for obstacles.
    """
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, 
                 num_agents: int = 5,
                 num_obstacles: int = 1,
                 obstacle_shape: str = 'square',
                 obstacle_pos: tuple = (5.0, 5.0),
                 obstacle_radius: float = 1.0,
                 obstacle_angle: float = 0.0,
                 env_size_x: float = 10.0,
                 env_size_y: float = 10.0,
                 resolution: float = 0.1):
        super().__init__()
        
        # --- Environment & Agent Parameters ---
        self.num_agents = max(1, min(num_agents, 25))
        self.num_obstacles = max(0, min(num_obstacles, 3))
        self.env_size_x = env_size_x
        self.env_size_y = env_size_y
        self.resolution = resolution
        
        # --- Obstacle Definitions ---
        self.base_obstacles = []
        if self.num_obstacles > 0:
            for i in range(self.num_obstacles):
                # Using the default parameters for the first obstacle, randomize subsequent ones if needed
                self.base_obstacles.append({
                    'shape': obstacle_shape if obstacle_shape in ['circular', 'square', 'triangle'] else 'square',
                    'center': obstacle_pos,
                    'radius': obstacle_radius,
                    'angle': obstacle_angle
                })
        
        # --- Occupancy Map ---
        self.grid_x = int(np.ceil(self.env_size_x / self.resolution))
        self.grid_y = int(np.ceil(self.env_size_y / self.resolution))
        # 0 = free space, 1 = obstacle
        self.occupancy_map = np.zeros((self.grid_y, self.grid_x), dtype=np.int8)
        
        # Burn base obstacles into the occupancy map based on their shape
        if self.num_obstacles > 0:
            for obs in self.base_obstacles:
                shape = obs['shape']
                cx, cy = obs['center']
                r = obs['radius']
                
                for gy in range(self.grid_y):
                    for gx in range(self.grid_x):
                        wx = gx * self.resolution
                        wy = gy * self.resolution
                        
                        if shape == 'circular':
                            if (wx - cx)**2 + (wy - cy)**2 <= r**2:
                                self.occupancy_map[gy, gx] = 1
                                
                        elif shape == 'square':
                            if abs(wx - cx) <= r and abs(wy - cy) <= r:
                                self.occupancy_map[gy, gx] = 1
                                
                        elif shape == 'triangle':
                            # Simple upright triangle: base at cy-r, peak at cy+r
                            if (cy - r) <= wy <= (cy + r):
                                half_width = r * (1.0 - (wy - (cy - r)) / (2 * r))
                                if abs(wx - cx) <= half_width:
                                    self.occupancy_map[gy, gx] = 1
        
        # --- Gymnasium Spaces ---
        # State: [x, y, vx, vy] for each agent
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.num_agents, 4), dtype=np.float32
        )
        # Action: [ux, uy] for each agent
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, 
            shape=(self.num_agents, 2), dtype=np.float32
        )

    # --- Wall Generation Methods ---

    def create_vertical_wall(self, x_pct: float, from_bottom: bool = True):
        """
        Creates a vertical wall spanning 50% of the Y axis.
        x_pct: float between 0.4 and 0.65.
        from_bottom: If True, wall starts at y=0. Else, starts at y=max.
        """
        x_pct = np.clip(x_pct, 0.4, 0.65)
        
        col_start = int(x_pct * self.grid_x)
        col_end = col_start + 3 # 3 steps thickness
        row_len = int(0.5 * self.grid_y)
        
        if from_bottom:
            self.occupancy_map[0:row_len, col_start:col_end] = 1
        else:
            self.occupancy_map[self.grid_y - row_len : self.grid_y, col_start:col_end] = 1

    def create_L_shape_wall(self, from_bottom: bool = True, rightward: bool = True, x_center_pct: float = 0.5):
        """
        Creates an L-shaped wall. 
        Vertical stem length: 40% of Y. Horizontal arm length: 20% of X.
        """
        col_start = int(x_center_pct * self.grid_x)
        col_end = col_start + 3
        
        y_len = int(0.4 * self.grid_y)
        x_len = int(0.2 * self.grid_x)
        
        # 1. Draw the vertical stem
        if from_bottom:
            self.occupancy_map[0:y_len, col_start:col_end] = 1
            arm_row_start = y_len - 3
            arm_row_end = y_len
        else:
            self.occupancy_map[self.grid_y - y_len : self.grid_y, col_start:col_end] = 1
            arm_row_start = self.grid_y - y_len
            arm_row_end = self.grid_y - y_len + 3
            
        # 2. Draw the horizontal arm
        if rightward:
            self.occupancy_map[arm_row_start:arm_row_end, col_start:col_start + x_len] = 1
        else:
            self.occupancy_map[arm_row_start:arm_row_end, col_start - x_len:col_end] = 1

    def create_two_L_shape_walls(self):
        """
        Creates two offset L-shaped walls to form a navigable S-curve/corridor.
        One starts from the bottom left, one from the top right.
        """
        # Wall 1: 40% across X, starting from bottom, facing right
        self.create_L_shape_wall(from_bottom=True, rightward=True, x_center_pct=0.4)
        
        # Wall 2: 60% across X, starting from top, facing left
        self.create_L_shape_wall(from_bottom=False, rightward=False, x_center_pct=0.6)

    # --- Gymnasium Core Methods ---
    
    def reset(self, seed=None, options=None):
        """Resets the environment to an initial state."""
        super().reset(seed=seed)
        # For the ROS 2 simulation, initialization is handled by SwarmSimulation.
        # This returns a blank state array to satisfy the Gymnasium API.
        states = np.zeros((self.num_agents, 4), dtype=np.float32)
        return states, {}
        
    def step(self, action):
        """Takes a step in the environment."""
        # For the ROS 2 simulation, stepping is handled by SwarmSimulation.
        # This returns blank data to satisfy the Gymnasium API.
        states = np.zeros((self.num_agents, 4), dtype=np.float32)
        rewards = np.zeros(self.num_agents, dtype=np.float32)
        terminated = False
        truncated = False
        info = {}
        return states, rewards, terminated, truncated, info