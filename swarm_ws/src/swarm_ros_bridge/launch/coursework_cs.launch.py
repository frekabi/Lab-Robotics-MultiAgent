import os
import yaml
import time
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import ExecuteProcess

def generate_launch_description():
    # 1. Load parameters from the generated YAML file
    yaml_file = 'coursework_cs_params.yml'
    
    if not os.path.exists(yaml_file):
        raise FileNotFoundError(f"Cannot find {yaml_file}. Please run coursework_cs_init.py first.")

    with open(yaml_file, 'r') as f:
        config = yaml.safe_load(f)
        
    num_agents = config['arena_params']['num_agents']
    
    # We will store all the nodes and processes to launch in this list
    launch_entities = []
    
    # 2. Add the main Simulation Node
    sim_node = Node(
        package='swarm_ros_bridge',
        executable='sim_node',
        name='swarm_sim_node',
        output='screen'
    )
    launch_entities.append(sim_node)
    
    # 3. Dynamically generate Agent Nodes based on the YAML count
    for i in range(num_agents):
        agent_node = Node(
            package='swarm_ros_bridge',
            executable='agent_node',
            name=f'agent_{i}',
            parameters=[{'agent_id': i}],
            output='screen'
        )
        launch_entities.append(agent_node)
        
    # 4. Add rosbag recording process
    # Generate a unique bag name using a timestamp to prevent overwriting errors
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    bag_name = f'coursework_cs_bag_{timestamp}'
    
    # Use a regex (-e) to record state, cmd_vel, and tracking_error for ALL agents dynamically
    rosbag_process = ExecuteProcess(
        cmd=[
            'ros2', 'bag', 'record', 
            '-o', bag_name, 
            '-e', '^/agent_[0-9]+/(state|cmd_vel|tracking_error)$'
        ],
        output='screen'
    )
    launch_entities.append(rosbag_process)

    return LaunchDescription(launch_entities)