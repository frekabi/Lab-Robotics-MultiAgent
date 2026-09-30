import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
import numpy as np
import yaml
import os

from swarm_ros_bridge.multi_agent_gym import MultiAgentArena
from swarm_ros_bridge.swarm_sim import SwarmSimulation
from swarm_ros_bridge.visualizer import EnvironmentVisualizer

class SwarmAggrSimNode(Node):
    def __init__(self):
        super().__init__('swarm_aggr_sim_node')
        
        yaml_file = 'coursework_aggr_params.yml'
        if not os.path.exists(yaml_file):
            self.get_logger().error(f"Missing {yaml_file}")
            raise FileNotFoundError
            
        with open(yaml_file, 'r') as file:
            config = yaml.safe_load(file)

        arena_params = config['arena_params']
        init_positions = np.array(config['initial_conditions']['positions'])
        
        self.num_agents = arena_params['num_agents']
        self.dt = 0.1
        self.time_steps = 500  # Longer simulation for aggregation
        self.current_step = 0
        
        wall_type = arena_params.pop('wall_type', 'none')
        self.env = MultiAgentArena(**arena_params)
        
        if wall_type == 'vertical':
            self.env.create_vertical_wall(x_pct=0.5, from_bottom=True)
        elif wall_type == 's_curve':
            self.env.create_two_L_shape_walls()

        self.sim = SwarmSimulation(env=self.env, num_agents=self.num_agents, kinematics_order=1, dt=self.dt)
        self.sim.initialize(start_positions=init_positions)

        self.vis = EnvironmentVisualizer(
            env_size_x=self.env.env_size_x, env_size_y=self.env.env_size_y,
            occupancy_map=self.env.occupancy_map, num_agents=self.num_agents,
            obstacles=self.env.base_obstacles, leader_indices=[]
        )
        
        self.publishers_ = []
        self.latest_commands = np.zeros((self.num_agents, 2))
        
        for i in range(self.num_agents):
            self.publishers_.append(self.create_publisher(Point, f'/agent_{i}/state', 10))
            self.create_subscription(Twist, f'/agent_{i}/cmd_vel', lambda msg, aid=i: self.cmd_callback(msg, aid), 10)
            
        self.timer = self.create_timer(self.dt, self.timer_callback)

    def cmd_callback(self, msg, agent_id):
        self.latest_commands[agent_id] = [msg.linear.x, msg.linear.y]

    def timer_callback(self):
        if self.current_step < self.time_steps:
            self.sim.update_states(self.latest_commands)
            
            for i in range(self.num_agents):
                msg = Point(x=float(self.sim.states[i, 0]), y=float(self.sim.states[i, 1]), z=0.0)
                self.publishers_[i].publish(msg)
                
            self.vis.update_animation_step(self.sim.states, np.array(self.sim.state_history))
            self.current_step += 1
            
        elif self.current_step == self.time_steps:
            self.get_logger().info("Simulation complete. Generating Aggregation Metric Plots...")
            self.timer.cancel() 
            # Note: We pass 'aggregation' here to trigger the Average Inter-Agent Distance plot in visualizer
            self.sim.finalize(
                visualizer=self.vis, scenario_type='aggregation', 
                target_points=np.zeros(2), log_filename="aggr_ros_sim_log.npz" 
            )
            self.current_step += 1

def main():
    rclpy.init()
    node = SwarmAggrSimNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()