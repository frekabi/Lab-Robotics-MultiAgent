import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
import numpy as np

class AgentNode(Node):
    def __init__(self):
        super().__init__('agent_controller')
        
        # Declare parameters to be passed by the launch file
        self.declare_parameter('agent_id', 0)
        self.declare_parameter('target_x', 9.0)
        self.declare_parameter('target_y', 1.0)
        
        self.agent_id = self.get_parameter('agent_id').value
        self.target = np.array([
            self.get_parameter('target_x').value, 
            self.get_parameter('target_y').value
        ])
        
        self.current_pos = None
        self.create_subscription(Point, f'/agent_{self.agent_id}/state', self.state_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, f'/agent_{self.agent_id}/cmd_vel', 10)
        self.create_timer(0.05, self.control_loop)

    def state_callback(self, msg):
        self.current_pos = np.array([msg.x, msg.y])

    def control_loop(self):
        if self.current_pos is None:
            return
            
        error = self.target - self.current_pos
        dist = np.linalg.norm(error)
        
        msg = Twist()
        if dist > 0.1:
            vel = 2.0 * (error / dist)
            msg.linear.x, msg.linear.y = float(vel[0]), float(vel[1])
            
        self.cmd_pub.publish(msg)

def main():
    rclpy.init()
    rclpy.spin(AgentNode())
    rclpy.shutdown()

if __name__ == '__main__':
    main()