import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, Pose
import numpy as np
import yaml
import math
from swarm_ros_bridge.coordination_lib import CoordinationAlgorithm

class FormAgentNode(Node):
    def __init__(self):
        super().__init__('form_agent_controller')
        self.declare_parameter('agent_id', 0)
        self.agent_id = self.get_parameter('agent_id').value
        
        with open('coursework_form_params.yml', 'r') as file:
            config = yaml.safe_load(file)
            
        self.num_agents = config['arena_params']['num_agents']
        self.leader_ids = config['agents']['leader_ids']
        self.is_leader = self.agent_id in self.leader_ids
        
        # Load targets and both network graphs
        targets = config['initial_conditions']['target_positions']
        self.all_targets = np.array(targets) if targets else None
        self.target_pos = self.all_targets[self.agent_id] if self.all_targets is not None else None
        
        self.adj_full = config['initial_conditions']['adjacency_matrix_full']
        self.adj_prox = config['initial_conditions']['adjacency_matrix_prox']
        
        self.dt = 0.1
        self.controller = CoordinationAlgorithm(dt=self.dt)
        
        self.poses = np.zeros((self.num_agents, 3)) # x, y, theta
        self.vels = np.zeros((self.num_agents, 2))
        self.data_received = np.zeros(self.num_agents, dtype=bool)
        
        self.subs = [self.create_subscription(Pose, f'/agent_{i}/pose', lambda msg, aid=i: self.pose_callback(msg, aid), 10) for i in range(self.num_agents)]
        self.subs_v = [self.create_subscription(Twist, f'/agent_{i}/vel', lambda msg, aid=i: self.vel_callback(msg, aid), 10) for i in range(self.num_agents)]
        
        self.cmd_pub = self.create_publisher(Twist, f'/agent_{self.agent_id}/cmd_vel', 10)
        self.create_timer(self.dt, self.control_loop)

    def pose_callback(self, msg, agent_id):
        self.poses[agent_id] = [msg.position.x, msg.position.y, msg.orientation.z]
        self.data_received[agent_id] = True

    def vel_callback(self, msg, agent_id):
        self.vels[agent_id] = [msg.linear.x, msg.linear.y]

    def control_loop(self):
        if not self.data_received[self.agent_id]: return
            
        my_pos = self.poses[self.agent_id][:2]
        my_theta = self.poses[self.agent_id][2]
        my_vel = self.vels[self.agent_id]
        
        # =========================================================
        # STUDENT TASK: Configure Network and Algorithm
        # =========================================================
        
        # 1. Select Network Topology (Options: 'fully_connected' or 'proximity_conditioned')
        network_type = 'proximity_conditioned'  # Change to 'fully_connected' for full graph
        
        active_adj = self.adj_full if network_type == 'fully_connected' else self.adj_prox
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
        # 2. Select and Tune Coordination Algorithm 
        # (Uncomment the active scenario block below and tune parameters)

        # --- TASK 1: Olfati-Saber Flocking ---
        u_cartesian = self.controller.flocking_olfati_saber(
            my_pos, my_vel, neighbors, target_heading=math.radians(45),
            k_cohesion=0.5, k_alignment=0.8, k_nav=0.1
        )

        # --- TASK 2: Viscoelastic Formation ---
        # u_cartesian = self.controller.viscoelastic_formation(
        #     my_pos, my_vel, neighbors, self.target_pos, target_vel=[0,0],
        #     is_leader=self.is_leader, k=0.5, c=0.8, gamma=0.1, max_vel=0.5
        # )

        # Map 2D Cartesian force to 3-DoF Unicycle commands
        v, omega = self.controller.unicycle_mapping(u_cartesian[0], u_cartesian[1], my_theta)
        
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(omega)
        self.cmd_pub.publish(cmd)

def main():
    rclpy.init()
    node = FormAgentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()