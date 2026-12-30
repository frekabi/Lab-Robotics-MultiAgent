from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'swarm_ros_bridge'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Installs all *launch.py files (including sim_lab5.launch.py)
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Fatemeh Rekabi Bana',
    maintainer_email='fatemeh.rekabi-bana@durham.ac.uk',
    description='ROS 2 package for Multi-Agent Systems simulation, including consensus and aggregation scenarios.',
    license='MIT License',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Register your executable nodes here:
            'sim_node = swarm_ros_bridge.sim_node:main',
            'agent_node = swarm_ros_bridge.agent_node:main',

            # New aggregation nodes:
            'sim_aggr_node = swarm_ros_bridge.sim_aggr_node:main',
            'agent_aggr_node = swarm_ros_bridge.agent_aggr_node:main',

            # New formation nodes:
            'sim_form_node = swarm_ros_bridge.sim_form_node:main',
            'agent_form_node = swarm_ros_bridge.agent_form_node:main',

            'sim_node_lab1 = swarm_ros_bridge.sim_node_lab1:main',
            'agent_node_lab1 = swarm_ros_bridge.agent_node_lab1:main',

            'sim_node_lab2 = swarm_ros_bridge.sim_node_lab2:main',
            'agent_node_lab2 = swarm_ros_bridge.agent_node_lab2:main',

            'sim_node_lab5 = swarm_ros_bridge.sim_node_lab5:main',
            'agent_node_lab5 = swarm_ros_bridge.agent_node_lab5:main',
            'sim_lab5_replay = swarm_ros_bridge.sim_lab5_replay:main',

            'sim_node_lab3 = swarm_ros_bridge.sim_node_lab3:main',
            'agent_node_lab3 = swarm_ros_bridge.agent_node_lab3:main',
            'sim_lab3_replay = swarm_ros_bridge.sim_lab3_replay:main',

            'sim_node_lab4 = swarm_ros_bridge.sim_node_lab4:main',
            'agent_node_lab4 = swarm_ros_bridge.agent_node_lab4:main',
            'sim_lab4_replay = swarm_ros_bridge.sim_lab4_replay:main',
        ],
    },
)
