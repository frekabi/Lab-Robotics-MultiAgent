#!/bin/bash
set -e

echo "=== Building ROS 2 Workspace ==="

# 1. Source the base ROS 2 installation
source /opt/ros/humble/setup.bash

cd /workspace
mkdir -p swarm_ws/src
cd swarm_ws/src

# 2. Create the Python package if it doesn't exist
if [ ! -d "swarm_ros_bridge" ]; then
    ros2 pkg create --build-type ament_python swarm_ros_bridge --dependencies rclpy geometry_msgs std_msgs
    echo "Created swarm_ros_bridge package."
fi

# 3. Create a launch directory
mkdir -p swarm_ros_bridge/launch

# 4. Build the workspace
cd /workspace/swarm_ws
colcon build

# 5. Automate workspace sourcing for future terminal sessions
if ! grep -q "source /workspace/swarm_ws/install/setup.bash" ~/.bashrc; then
    echo "source /workspace/swarm_ws/install/setup.bash" >> ~/.bashrc
fi

echo "=== ✅ Workspace Built & Environment Configured ==="
echo "Your terminals will now load ROS 2 automatically."
echo "You can launch the simulation with: ros2 launch swarm_ros_bridge swarm.launch.py"