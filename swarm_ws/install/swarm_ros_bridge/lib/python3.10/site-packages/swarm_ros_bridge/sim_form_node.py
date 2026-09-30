import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose
import numpy as np
import yaml
import os

from swarm_ros_bridge.multi_agent_gym import MultiAgentArena
from swarm_ros_bridge.swarm_sim import SwarmSimulation
from swarm_ros_bridge.visualizer import EnvironmentVisualizer

class FormSimNode(Node):
    def __init__(self):
        super().__init__('form_sim_node')
        
        yaml_file = 'coursework_form_params.yml'
        if not os.path.exists(yaml_file):
            self.get_logger().error(f"Missing {yaml_file}")
            raise FileNotFoundError
            
        with open(yaml_file, 'r') as file:
            config = yaml.safe_load(file)

        arena_params = config['arena_params']
        init_states = np.array(config['initial_conditions']['states_3dof'])
        self.target_positions = np.array(config['initial_conditions']['target_positions'])
        leader_ids = config['agents']['leader_ids']
        
        self.num_agents = arena_params['num_agents']
        self.dt = 0.1
        self.time_steps = 400
        self.current_step = 0
        
        self.env = MultiAgentArena(**arena_params)
        
        self.sim = SwarmSimulation(env=self.env, num_agents=self.num_agents, kinematics_order=1, dt=self.dt)
        self.sim.states = init_states
        
        # Two separate histories: 
        # 1. Native 3-DoF [x, y, theta] for the alignment metrics
        # 2. 4-Variable [x, y, vx, vy] for the 6-subplots
        self.sim.state_history = []
        self.full_state_history = [] 
        
        self.vis = EnvironmentVisualizer(
            env_size_x=self.env.env_size_x, env_size_y=self.env.env_size_y,
            occupancy_map=self.env.occupancy_map, num_agents=self.num_agents,
            obstacles=[], leader_indices=leader_ids
        )
        
        self.pose_pubs = []
        self.vel_pubs = []
        self.latest_commands = np.zeros((self.num_agents, 2))
        
        for i in range(self.num_agents):
            self.pose_pubs.append(self.create_publisher(Pose, f'/agent_{i}/pose', 10))
            self.vel_pubs.append(self.create_publisher(Twist, f'/agent_{i}/vel', 10))
            self.create_subscription(Twist, f'/agent_{i}/cmd_vel', lambda msg, aid=i: self.cmd_callback(msg, aid), 10)
            
        self.timer = self.create_timer(self.dt, self.timer_callback)

    def cmd_callback(self, msg, agent_id):
        # Extract Unicycle Commands (v, omega)
        self.latest_commands[agent_id] = [msg.linear.x, msg.angular.z]

    def timer_callback(self):
        if self.current_step < self.time_steps:
            # 1. Update Kinematics
            self.sim.update_states_3dof(self.latest_commands, self.dt)
            
            # Record 3-DoF state
            self.sim.state_history.append(self.sim.states.copy())
            
            # Calculate and record 4-Variable Cartesian states (x, y, vx, vy)
            v = self.latest_commands[:, 0]
            theta = self.sim.states[:, 2]
            vx = v * np.sin(theta)
            vy = v * np.cos(theta)
            
            full_state = np.column_stack((self.sim.states[:, 0:2], vx, vy))
            self.full_state_history.append(full_state)
            
            # 2. Publish updated states
            for i in range(self.num_agents):
                pose_msg = Pose()
                pose_msg.position.x = float(self.sim.states[i, 0])
                pose_msg.position.y = float(self.sim.states[i, 1])
                pose_msg.orientation.z = float(self.sim.states[i, 2])
                self.pose_pubs[i].publish(pose_msg)

                vel_msg = Twist()
                vel_msg.linear.x = float(vx[i])
                vel_msg.linear.y = float(vy[i])
                self.vel_pubs[i].publish(vel_msg)
                
            # 3. Update Visuals
            self.vis.update_quiver_animation(self.sim.states, v)
            self.current_step += 1
            
        elif self.current_step == self.time_steps:
            self.get_logger().info("Simulation complete. Generating Final Plots...")
            self.timer.cancel()
            
            t_data = np.arange(self.time_steps) * self.dt
            
            # Fallback for leaderless flocking so the distance subplot doesn't crash on empty targets
            if len(self.target_positions) == 0:
                targets = np.zeros((self.num_agents, 2))
            else:
                targets = self.target_positions
                
            # 1. Plot 6-Subplots
            self.vis.plot_states_6_subplots(t_data, np.array(self.full_state_history), targets)
            
            # 2. Plot Formation Metrics (Alignment & Cohesiveness)
            self.vis.plot_formation_metrics(np.array(self.sim.state_history))
            
            self.current_step += 1
            raise SystemExit

def main():
    rclpy.init()
    node = FormSimNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()