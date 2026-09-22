from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        # Central Simulation Node
        Node(
            package='swarm_ros_bridge',
            executable='sim_node',
            name='sim_node',
            output='screen'
        ),
        
        # Agent 0
        Node(
            package='swarm_ros_bridge',
            executable='agent_node',
            name='agent_node_0',
            output='screen',
            parameters=[{'agent_id': 0, 'target_x': 9.0, 'target_y': 1.0}]
        ),
        
        # Agent 1
        Node(
            package='swarm_ros_bridge',
            executable='agent_node',
            name='agent_node_1',
            output='screen',
            parameters=[{'agent_id': 1, 'target_x': 9.0, 'target_y': 1.5}]
        ),
        
        # Agent 2
        Node(
            package='swarm_ros_bridge',
            executable='agent_node',
            name='agent_node_2',
            output='screen',
            parameters=[{'agent_id': 2, 'target_x': 8.5, 'target_y': 1.0}]
        )
    ])