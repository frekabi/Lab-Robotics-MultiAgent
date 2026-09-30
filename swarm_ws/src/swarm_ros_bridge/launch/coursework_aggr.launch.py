import os
import yaml
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    yaml_file = 'coursework_aggr_params.yml'
    
    if not os.path.exists(yaml_file):
        raise FileNotFoundError(f"Configuration file {yaml_file} not found. Run coursework_aggr_init.py first.")
        
    with open(yaml_file, 'r') as file:
        config = yaml.safe_load(file)
        
    num_agents = config['arena_params']['num_agents']
    nodes = []
    
    # 1. Launch the Simulation Physics Node
    nodes.append(
        Node(
            package='swarm_ros_bridge',
            executable='sim_aggr_node',
            name='sim_aggr_node',
            output='screen'
        )
    )
    
    # 2. Launch the dynamic number of Agent Control Nodes
    for i in range(num_agents):
        nodes.append(
            Node(
                package='swarm_ros_bridge',
                executable='agent_aggr_node',
                name=f'aggr_agent_{i}',
                parameters=[{'agent_id': i}],
                output='log'
            )
        )
        
    return LaunchDescription(nodes)