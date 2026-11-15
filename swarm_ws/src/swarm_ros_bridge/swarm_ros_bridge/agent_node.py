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

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
import numpy as np
import yaml
import os

from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm

class AgentNode(Node):
    def __init__(self):
        super().__init__('agent_controller')
        self.declare_parameter('agent_id', 0)
        self.agent_id = self.get_parameter('agent_id').value
        
        yaml_file = 'coursework_cs_params.yml'
        if not os.path.exists(yaml_file):
            self.get_logger().error(f"Cannot find {yaml_file}")
            raise FileNotFoundError
            
        with open(yaml_file, 'r') as file:
            config = yaml.safe_load(file)
            
        self.num_agents = config['arena_params']['num_agents']
        
        # =========================================================
        # STUDENT TASK 2 & 3: Select Network Topology & Tune Gains
        # 
        # 1. Topology Selection (Task 2 & 3): 
        #    Change the string below to evaluate different graph structures.
        #    Valid options: 'star_network', 'fully_connected', 'hamiltonian'
        # 
        # 2. Controller Gains (Task 2 & 3):
        #    - consensus_gain: Tunes peer-to-peer attraction (Tasks 1 & 2). 
        #    - leader_gain: Tunes how strongly followers track their leader (Task 3).
        #    - nav_gain: Tunes how fast leaders drive to the global target (Task 3).
        #    Note: Start with low values (e.g., 0.01 to 0.1) and increase gradually. 
        #    High gains may cause severe oscillations or system instability.
        # =========================================================
        selected_topology = 'star_network'  # Change this to 'fully_connected' or 'hamiltonian' as needed
        self.adjacency_row = config['initial_conditions']['adjacency_matrices'][selected_topology][self.agent_id]
        
        self.controller = CoordinationAlgorithm(dt=0.1)
        
        # Adjust these values based on your experimental observations
        self.controller.consensus_gain = 0.01 
        self.controller.leader_gain = 0.1 
        self.controller.nav_gain = 1.0  

        # =========================================================
        
        self.absolute_targets = np.array(config['initial_conditions']['targets'])
        self.my_target = self.absolute_targets[self.agent_id]
        self.leader_ids = config['agents']['leader_ids']
        self.formation_center = np.mean(self.absolute_targets[self.leader_ids], axis=0)
        
        self.is_leader = self.agent_id in self.leader_ids
        
        if self.is_leader:
            self.assigned_leader_id = self.agent_id
            self.relative_target = np.array([0.0, 0.0])
        else:
            for lid in self.leader_ids:
                if self.adjacency_row[lid] == 1:
                    self.assigned_leader_id = lid
                    break
            self.relative_target = self.absolute_targets[self.agent_id] - self.absolute_targets[self.assigned_leader_id]
            
        self.positions = np.zeros((self.num_agents, 2))
        self.pos_received = np.zeros(self.num_agents, dtype=bool)
        
        self.subs = []
        for i in range(self.num_agents):
            sub = self.create_subscription(
                Point, f'/agent_{i}/state', 
                lambda msg, aid=i: self.state_callback(msg, aid), 10
            )
            self.subs.append(sub)
            
        self.cmd_pub = self.create_publisher(Twist, f'/agent_{self.agent_id}/cmd_vel', 10)
        self.coord_pub = self.create_publisher(Point, f'/agent_{self.agent_id}/absolute_coordinate', 10)
        
        self.create_timer(0.1, self.control_loop)
        self.get_logger().info(f"Agent {self.agent_id} initialized | Role: {'Leader' if self.is_leader else 'Follower'} | Topology: {selected_topology}")

    def state_callback(self, msg, agent_id):
        self.positions[agent_id] = [msg.x, msg.y]
        self.pos_received[agent_id] = True

    def control_loop(self):
        if not self.pos_received[self.agent_id]:
            return
            
        for j, connected in enumerate(self.adjacency_row):
            if connected == 1 and not self.pos_received[j]:
                return

        my_error_state = self.positions[self.agent_id] - self.my_target
        
        neighbor_error_states = np.zeros_like(self.positions)
        for j in range(self.num_agents):
            if self.pos_received[j]:
                neighbor_error_states[j] = self.positions[j] - self.absolute_targets[j]

        # =========================================================
        # STUDENT TASK 1 & 2: Average Consensus Scenario
        # For Tasks 1 and 2, ensure the block below is UNCOMMENTED.
        # It executes peer-to-peer consensus in the error space.
        # COMMENT OUT the Leader-Follower block below TASK3 (If it is active) for these tasks.
        # =========================================================
        # u = self.controller.consensus_average(
        #     agent_id=self.agent_id, 
        #     current_pos=my_error_state, 
        #     neighbor_positions=neighbor_error_states, 
        #     adjacency_row=self.adjacency_row
        # )

        # =========================================================
        # STUDENT TASK 3: Leader-Follower Scenario
        # To simulate the Leader-Follower algorithm:
        # 1. COMMENT OUT the 'u = self.controller.consensus_average(...)' block above.
        # 2. UNCOMMENT the block below.
        # 
        # This routes physical coordinates instead of error states and 
        # applies the distinct leader/follower attraction rules.
        # =========================================================
        if self.is_leader:
            c_pos = self.positions[self.agent_id]
            n_pos = self.positions
            ref_pos = np.array([0.0, 0.0])
            rel_tgt = np.array([0.0, 0.0])
            tgt_pos = self.my_target
        else:
            c_pos = self.positions[self.agent_id] 
            n_pos = self.positions 
            ref_pos = self.positions[self.assigned_leader_id]
            rel_tgt = self.relative_target
            tgt_pos = None
        
        u = self.controller.consensus_leader_follower(
            agent_id=self.agent_id,
            current_pos=c_pos,
            neighbor_positions=n_pos,
            adjacency_row=self.adjacency_row,
            is_leader=self.is_leader,
            target_pos=tgt_pos,
            leader_pos=ref_pos,
            relative_target=rel_tgt
        )
        # =========================================================
        
        cmd_msg = Twist()
        speed = np.linalg.norm(u)
        if speed > 2.0:
            u = (u / speed) * 2.0
            
        cmd_msg.linear.x, cmd_msg.linear.y = float(u[0]), float(u[1])
        self.cmd_pub.publish(cmd_msg)
        
        coord_msg = Point()
        coord_msg.x = float(self.positions[self.agent_id][0])
        coord_msg.y = float(self.positions[self.agent_id][1])
        self.coord_pub.publish(coord_msg)

def main():
    rclpy.init()
    node = AgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass

if __name__ == '__main__':
    main()