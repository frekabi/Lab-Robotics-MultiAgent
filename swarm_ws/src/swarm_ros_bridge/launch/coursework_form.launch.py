import os
import yaml
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    yaml_file = 'coursework_form_params.yml'
    
    if not os.path.exists(yaml_file):
        raise FileNotFoundError(f"Configuration file {yaml_file} not found. Run coursework_form_init.py first.")
        
    with open(yaml_file, 'r') as file:
        config = yaml.safe_load(file)
        
    num_agents = config['arena_params']['num_agents']
    nodes = []
    
    # 1. Launch the 3-DoF Simulation Physics Node
    nodes.append(
        Node(
            package='swarm_ros_bridge',
            executable='sim_form_node',
            name='sim_form_node',
            output='screen'
        )
    )
    
    # 2. Launch the dynamic number of Agent Control Nodes
    for i in range(num_agents):
        nodes.append(
            Node(
                package='swarm_ros_bridge',
                executable='agent_form_node',
                name=f'form_agent_{i}',
                parameters=[{'agent_id': i}],
                output='log' # Keeps the terminal clean by logging agent outputs to file
            )
        )
        
    return LaunchDescription(nodes)