import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Point
import numpy as np

class AgentNode(Node):
    def __init__(self):
        super().__init__('agent_controller')
        self.declare_parameter('agent_id', 0)
        self.agent_id = self.get_parameter('agent_id').value
        
        # Coursework waypoint logic embedded in the node
        goal_array = np.array([[9.0, 1.0], [9.0, 1.5], [8.5, 1.0]])
        waypoint_array = np.array([[9.0, 9.0], [9.0, 8.5], [8.5, 9.0]])
        
        self.goal = goal_array[self.agent_id]
        self.waypoint = waypoint_array[self.agent_id]
        self.current_pos = None
        
        self.create_subscription(Point, f'/agent_{self.agent_id}/state', self.state_callback, 10)
        self.cmd_pub = self.create_publisher(Twist, f'/agent_{self.agent_id}/cmd_vel', 10)
        self.create_timer(0.05, self.control_loop)

    def state_callback(self, msg):
        self.current_pos = np.array([msg.x, msg.y])

    def control_loop(self):
        if self.current_pos is None:
            return
            
        dist_to_waypoint = self.waypoint - self.current_pos
        target = self.goal if dist_to_waypoint[0] < 0.1 else self.waypoint
        
        error = target - self.current_pos
        distance = np.linalg.norm(error)
        
        msg = Twist()
        if distance > 0.1:
            vel = 2.0 * (error / distance)
            msg.linear.x, msg.linear.y = float(vel[0]), float(vel[1])
            
        self.cmd_pub.publish(msg)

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