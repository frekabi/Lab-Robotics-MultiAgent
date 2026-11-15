#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
File:               agent_aggr_node.py
Description:        ROS 2 Agent Node for simulating Artificial Potential Fields 
                    and BEECLUST aggregation algorithms with obstacle avoidance.
                    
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
from geometry_msgs.msg import Twist, Point
import numpy as np
import yaml
import os

from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm

class AggrAgentNode(Node):
    def __init__(self):
        super().__init__('aggr_agent_controller')
        self.declare_parameter('agent_id', 0)
        self.declare_parameter('config_file', 'coursework_aggr_params.yml')
        
        self.agent_id = self.get_parameter('agent_id').value
        yaml_file = self.get_parameter('config_file').get_parameter_value().string_value
        
        if not os.path.exists(yaml_file):
            self.get_logger().error(f"Cannot find '{yaml_file}'. Please run coursework_aggr_init.py first.")
            raise FileNotFoundError(f"Missing {yaml_file}")
            
        with open(yaml_file, 'r') as file:
            config = yaml.safe_load(file)
            
        self.num_agents = config['arena_params']['num_agents']
        self.dt = 0.1
        self.controller = CoordinationAlgorithm(dt=self.dt)
        
        # Environment Data for Obstacle Avoidance
        self.has_obstacle = config['arena_params']['num_obstacles'] > 0
        self.obs_pos = np.array(config['arena_params']['obstacle_pos'])
        self.obs_radius = config['arena_params']['obstacle_radius']
        self.env_size = config['arena_params']['env_size_x']
        self.wall_type = config['arena_params']['wall_type']

        # BEECLUST specific state variables
        self.beeclust_state = 'moving'
        self.beeclust_timer = 0.0
        
        self.positions = np.zeros((self.num_agents, 2))
        self.pos_received = np.zeros(self.num_agents, dtype=bool)
        
        self.subs = []
        for i in range(self.num_agents):
            sub = self.create_subscription(
                Point, 
                f'/agent_{i}/state', 
                lambda msg, aid=i: self.state_callback(msg, aid), 
                10
            )
            self.subs.append(sub)
            
        self.cmd_pub = self.create_publisher(Twist, f'/agent_{self.agent_id}/cmd_vel', 10)
        self.coord_pub = self.create_publisher(Point, f'/agent_{self.agent_id}/absolute_coordinate', 10)
        
        self.create_timer(self.dt, self.control_loop)
        self.get_logger().info(f"Aggregation Agent {self.agent_id} initialized.")

    def state_callback(self, msg, agent_id):
        self.positions[agent_id] = [msg.x, msg.y]
        self.pos_received[agent_id] = True

    def control_loop(self):
        if not self.pos_received[self.agent_id]:
            return
            
        my_pos = self.positions[self.agent_id]
        neighbors = [self.positions[i] for i in range(self.num_agents) if i != self.agent_id and self.pos_received[i]]
        
        # Safety fallback in case all student tasks are commented out
        u_agg = np.zeros(2)

        # =========================================================
        # STUDENT TASK 2: Potential Fields Aggregation
        # Tune the parameters below to achieve the fastest, tightest swarm.
        # =========================================================
        # u_agg = self.controller.aggregation_potential_field(
        #     current_pos=my_pos,
        #     neighbor_positions=neighbors,
        #     k_att=0.2,       # Attraction gain (pulls agents together)
        #     k_rep=1.5,       # Peer repulsion gain (prevents physical overlap)
        #     rep_dist=1.5     # Distance at which agents push away instead of pull
        # )

        # =========================================================
        # STUDENT TASK 3: BEECLUST Aggregation
        # 1. Comment out the 'u_agg = ...' potential field block above.
        # 2. Uncomment the block below.
        # 3. Tune the threshold and timers to observe density-based clustering.
        # =========================================================
        u_agg, self.beeclust_state, self.beeclust_timer = self.controller.aggregation_beeclust(
            current_pos=my_pos,
            current_state=self.beeclust_state,
            timer=self.beeclust_timer,
            neighbor_positions=neighbors,
            stop_threshold=0.2,      # Detection radius to trigger a collision event
            base_stop_time=0.50,      # Base seconds to remain stationary upon clustering
            density_multiplier=1.5,  # Additional stationary time added per local peer
            dt=self.dt
        )

        # Add Environmental Obstacle Avoidance to whichever method is active
        u_obs = np.zeros(2)
        if self.has_obstacle:
            u_obs += self.controller.obstacle_avoidance(
                current_pos=my_pos, 
                obs_pos=self.obs_pos, 
                obs_radius=self.obs_radius, 
                k_rep=2.0,       # Lower this gain slightly to reduce chattering
                safe_margin=1.5
            )
            
        # Add Boundary Wall Avoidance
        u_wall = self.controller.wall_avoidance(
            current_pos=my_pos,
            env_size=self.env_size,
            wall_type=self.wall_type,
            k_rep=20.0,
            safe_margin=3.0
        )
            
        # Final control vector summation
        u_total = u_agg + u_obs + u_wall
        
        # Velocity Saturation (Cap maximum speed to realistic limits)
        speed = np.linalg.norm(u_total)
        if speed > 2.0:
            u_total = (u_total / speed) * 2.0
            
        # Publish velocity commands
        cmd_msg = Twist()
        cmd_msg.linear.x, cmd_msg.linear.y = float(u_total[0]), float(u_total[1])
        self.cmd_pub.publish(cmd_msg)
        
        # Publish coordinate for logging
        coord_msg = Point()
        coord_msg.x, coord_msg.y = float(my_pos[0]), float(my_pos[1])
        self.coord_pub.publish(coord_msg)

def main(args=None):
    rclpy.init(args=args)
    node = AggrAgentNode()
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