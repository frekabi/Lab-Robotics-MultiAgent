#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               agent_form_node.py
Description:        ROS 2 Agent Node for simulating Olfati-Saber flocking and 
                    viscoelastic leader-follower formation control with 3-DoF 
                    unicycle dynamics.
                    
Author:             Fatemeh Rekabi Bana
Email:              fatemeh.rekabi-bana@durham.ac.uk
Institution:        Durham University, Computer Science Department
Course/Module:      Multi-Agent Systems
Date Created:       September 2026

License:            MIT License (Free for educational and academic use)
                    Copyright (c) 2026 Fatemeh Rekabi Bana
===============================================================================
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose
import numpy as np
import yaml
import math
import os
from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm

class FormAgentNode(Node):
    def __init__(self):
        super().__init__('form_agent_controller')
        self.declare_parameter('agent_id', 0)
        self.declare_parameter('config_file', 'sim_form_params.yml')
        
        self.agent_id = self.get_parameter('agent_id').value
        yaml_file = self.get_parameter('config_file').get_parameter_value().string_value
        
        if not os.path.exists(yaml_file):
            self.get_logger().error(f"Cannot find '{yaml_file}'. Please run sim_form_init.py first.")
            raise FileNotFoundError(f"Missing {yaml_file}")
            
        with open(yaml_file, 'r') as file:
            config = yaml.safe_load(file)
            
        self.num_agents = config['arena_params']['num_agents']
        self.leader_ids = config['agents']['leader_ids']
        self.is_leader = self.agent_id in self.leader_ids
        
        # Load targets and both network graphs
        targets = config['initial_conditions'].get('target_positions', [])
        self.all_targets = np.array(targets) if len(targets) > 0 else None
        self.target_pos = self.all_targets[self.agent_id] if self.all_targets is not None else None
        
        self.adj_full = config['initial_conditions']['adjacency_matrix_full']
        self.adj_prox = config['initial_conditions']['adjacency_matrix_prox']
        
        self.dt = 0.1
        self.controller = CoordinationAlgorithm(dt=self.dt)
        
        self.poses = np.zeros((self.num_agents, 3)) # [x, y, theta]
        self.vels = np.zeros((self.num_agents, 2))  # [vx, vy]
        self.data_received = np.zeros(self.num_agents, dtype=bool)
        
        self.subs = []
        self.subs_v = []
        for i in range(self.num_agents):
            sub_p = self.create_subscription(Pose, f'/agent_{i}/pose', lambda msg, aid=i: self.pose_callback(msg, aid), 10)
            sub_v = self.create_subscription(Twist, f'/agent_{i}/vel', lambda msg, aid=i: self.vel_callback(msg, aid), 10)
            self.subs.append(sub_p)
            self.subs_v.append(sub_v)
            
        self.cmd_pub = self.create_publisher(Twist, f'/agent_{self.agent_id}/cmd_vel', 10)
        self.create_timer(self.dt, self.control_loop)
        
        self.get_logger().info(f"Formation Agent {self.agent_id} initialized (Leader: {self.is_leader}).")

    def pose_callback(self, msg, agent_id):
        self.poses[agent_id] = [msg.position.x, msg.position.y, msg.orientation.z]
        self.data_received[agent_id] = True

    def vel_callback(self, msg, agent_id):
        self.vels[agent_id] = [msg.linear.x, msg.linear.y]

    def control_loop(self):
        if not self.data_received[self.agent_id]: 
            return
            
        my_pos = self.poses[self.agent_id][:2]
        my_theta = self.poses[self.agent_id][2]
        my_vel = self.vels[self.agent_id]
        
        # =====================================================================
        # STUDENT TASK: Configure Network and Algorithm
        # =====================================================================
        
        # 1. Select Network Topology 
        # Options: 'fully_connected' or 'proximity_conditioned'
        network_type_setting = 'fully_connected'  # Change to 'fully_connected' for full graph
        
        active_adj = self.adj_full if network_type_setting == 'fully_connected' else self.adj_prox
        my_neighbors = [i for i, connected in enumerate(active_adj[self.agent_id]) if connected == 1]
        
        neighbors = []
        for neighbor_idx in my_neighbors:
            if self.data_received[neighbor_idx]:
                # l_ij = l_j - l_i (Relative vector in the target formation)
                if self.all_targets is not None:
                    l_ij = self.all_targets[neighbor_idx] - self.target_pos
                else:
                    l_ij = np.zeros(2)
                    
                neighbors.append({
                    'pos': self.poses[neighbor_idx][:2], 
                    'vel': self.vels[neighbor_idx], 
                    'l_ij': l_ij
                })
                
        # Safety fallback in case all student tasks are commented out
        u_cartesian = np.zeros(2)

        # -----------------------------------------------------------------
        # TASK 1: Leaderless Flocking (Olfati-Saber) - flocking olfati saber Block
        # Uncomment the block below and tune the parameters to achieve a 
        # highly cohesive, aligned flock moving in a consensus direction.
        # -----------------------------------------------------------------
        # u_cartesian = self.controller.flocking_olfati_saber(
        #     current_pos=my_pos,
        #     current_vel=my_vel,
        #     neighbor_states=neighbors,         # Fixed keyword argument
        #     target_heading=math.radians(45.0), # Global target direction
        #     k_cohesion=0.5,    # Attraction/repulsion gain (maintains agent spacing)
        #     k_alignment=0.8,   # Velocity consensus gain (aligns headings)
        #     k_nav=0.1          # Navigational pull towards the global target heading
        # )

        # -----------------------------------------------------------------
        # TASK 2: Viscoelastic Leader-Follower Formation -- viscoelastic formation block
        # 1. Comment out the flocking block above.
        # 2. Uncomment the block below.
        # 3. Tune the parameters to minimise the formation tracking error.
        # -----------------------------------------------------------------
        u_cartesian = self.controller.viscoelastic_formation(
            current_pos=my_pos,
            current_vel=my_vel,
            neighbor_states=neighbors,         # Fixed keyword argument
            target_pos=self.target_pos,
            target_vel=np.zeros(2), 
            is_leader=self.is_leader,
            k=0.5,        # Virtual spring stiffness (corrects relative position errors)
            c=0.8,        # Virtual damping coefficient (dissipates velocity errors)
            gamma=0.1,    # Leader's gravitational pull toward the global target
            max_vel=0.5   # Velocity saturation limit
        )

        # Map 2D Cartesian force to 3-DoF Unicycle commands (v, omega)
        v, omega = self.controller.unicycle_mapping(
            u_x=u_cartesian[0], 
            u_y=u_cartesian[1], 
            current_theta=my_theta             # Fixed keyword argument for consistency
        )
        
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(omega)
        self.cmd_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = FormAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()