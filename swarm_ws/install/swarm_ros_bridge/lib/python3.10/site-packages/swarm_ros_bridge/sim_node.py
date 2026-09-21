import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
import numpy as np

# Import your existing core classes
from swarm_env.envs.multi_agent_gym import MultiAgentArena 
from swarm_env.core.swarm_sim import SwarmSimulation

class SwarmSimNode(Node):
    def __init__(self):
        super().__init__('swarm_sim_node')
        
        self.num_agents = 3
        self.dt = 0.1
        
        env = MultiAgentArena(num_agents=self.num_agents, num_obstacles=1, resolution=0.1)
        self.sim = SwarmSimulation(env=env, num_agents=self.num_agents, kinematics_order=1, dt=self.dt)
        self.sim.initialize(start_positions=np.array([[1.0, 9.0], [1.0, 8.5], [1.5, 9.0]]))
        
        self.publishers_ = []
        self.latest_commands = np.zeros((self.num_agents, 2))
        
        for i in range(self.num_agents):
            self.publishers_.append(self.create_publisher(Point, f'/agent_{i}/state', 10))
            self.create_subscription(
                Twist, f'/agent_{i}/cmd_vel', 
                lambda msg, agent_id=i: self.cmd_callback(msg, agent_id), 10
            )
            
        self.create_timer(self.dt, self.timer_callback)
        self.get_logger().info("Simulation Node Started.")

    def cmd_callback(self, msg, agent_id):
        self.latest_commands[agent_id] = [msg.linear.x, msg.linear.y]

    def timer_callback(self):
        self.sim.update_states(self.latest_commands)
        for i in range(self.num_agents):
            msg = Point(x=float(self.sim.states[i, 0]), y=float(self.sim.states[i, 1]), z=0.0)
            self.publishers_[i].publish(msg)

def main():
    rclpy.init()
    rclpy.spin(SwarmSimNode())
    rclpy.shutdown()

if __name__ == '__main__':
    main()