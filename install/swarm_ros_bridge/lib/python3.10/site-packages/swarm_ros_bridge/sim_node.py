import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
import numpy as np

# Import your core classes directly from the local ROS 2 package
from swarm_ros_bridge.multi_agent_gym import MultiAgentArena
from swarm_ros_bridge.swarm_sim import SwarmSimulation
from swarm_ros_bridge.visualizer import EnvironmentVisualizer

class SwarmSimNode(Node):
    def __init__(self):
        super().__init__('swarm_sim_node')
        
        self.num_agents = 3
        self.dt = 0.1
        self.time_steps = 150
        self.current_step = 0
        
        # 1. Initialize Gymnasium Arena
        self.env = MultiAgentArena(
            num_agents=self.num_agents, num_obstacles=1,
            obstacle_shape='circular', obstacle_pos=(5.0, 5.0),
            obstacle_radius=1.0, env_size_x=10.0, env_size_y=10.0, resolution=0.1
        )
        self.env.create_vertical_wall(x_pct=0.5, from_bottom=True)
        
        # 2. Initialize Core Simulation & Initial Conditions
        self.sim = SwarmSimulation(env=self.env, num_agents=self.num_agents, kinematics_order=1, dt=self.dt)
        start_pos = np.array([[1.0, 9.0], [1.0, 8.5], [1.5, 9.0]])
        self.goal_pos = np.array([[9.0, 1.0], [9.0, 1.5], [8.5, 1.0]])
        self.sim.initialize(start_positions=start_pos)
        
        # 3. Initialize Visualizer
        self.vis = EnvironmentVisualizer(
            env_size_x=self.env.env_size_x, env_size_y=self.env.env_size_y,
            occupancy_map=self.env.occupancy_map, num_agents=self.num_agents,
            obstacles=self.env.base_obstacles
        )
        
        # 4. ROS 2 Communication Setup
        self.publishers_ = []
        self.latest_commands = np.zeros((self.num_agents, 2))
        
        for i in range(self.num_agents):
            self.publishers_.append(self.create_publisher(Point, f'/agent_{i}/state', 10))
            self.create_subscription(
                Twist, f'/agent_{i}/cmd_vel', 
                lambda msg, aid=i: self.cmd_callback(msg, aid), 10
            )
            
        self.timer = self.create_timer(self.dt, self.timer_callback)
        self.get_logger().info("Simulation Node Started. Live Animation Running...")

    def cmd_callback(self, msg, agent_id):
        self.latest_commands[agent_id] = [msg.linear.x, msg.linear.y]

    def timer_callback(self):
        if self.current_step < self.time_steps:
            # Update physics
            self.sim.update_states(self.latest_commands)
            
            # Publish states for the agent nodes to read
            for i in range(self.num_agents):
                msg = Point(x=float(self.sim.states[i, 0]), y=float(self.sim.states[i, 1]), z=0.0)
                self.publishers_[i].publish(msg)
                
            # Update Matplotlib visualization
            self.vis.update_animation_step(
                current_states=self.sim.states, 
                state_history=np.array(self.sim.state_history)
            )
            self.current_step += 1
            
        elif self.current_step == self.time_steps:
            self.get_logger().info("Simulation complete. Generating final metric plots...")
            self.timer.cancel() 
            self.sim.finalize(
                visualizer=self.vis, scenario_type='aggregation', 
                target_points=self.goal_pos, log_filename="ros_sim_log.npz"
            )
            self.current_step += 1

def main():
    rclpy.init()
    node = SwarmSimNode()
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