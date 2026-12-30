#!/usr/bin/env bash
# ===============================================================================
# File:               setup.bash
# Description:        Container-side ROS 2 workspace setup: verifies Python/ABI
#                     dependencies (NumPy < 2, Matplotlib, PyYAML, Pillow),
#                     builds `swarm_ws` with `--symlink-install`, generates Lab 5
#                     YAML configuration if present, and configures `~/.bashrc`.
#
# Author:             Fatemeh Rekabi Bana
# Email:              fatemeh.rekabi-bana@durham.ac.uk
# Institution:        Durham University, Computer Science Department
# Course/Module:      COMP4241 Robotics & Autonomous Systems
# Date Created:       September 2026
#
# License:            MIT License (Free for educational and academic use)
#                     Copyright (c) 2026 Fatemeh Rekabi Bana
# ===============================================================================
set -e

echo "=== Building ROS 2 Workspace ==="

# 1. Source the base ROS 2 installation
source /opt/ros/humble/setup.bash

# 2. Guard against NumPy 2.x vs. Ubuntu 22.04/ROS 2 Humble Matplotlib ABI mismatch
echo "🔎 Checking Python/Matplotlib/YAML dependencies..."
if [ -w "/etc" ]; then
    printf "numpy<2\n" > /etc/pip-constraints.txt
    export PIP_CONSTRAINT=/etc/pip-constraints.txt
fi

if ! python3 -c "import numpy, matplotlib.pyplot, yaml, PIL.Image; assert int(numpy.__version__.split('.')[0]) < 2" > /dev/null 2>&1; then
    echo "⚙️ Fixing Python dependency compatibility (pinning numpy<2, pyyaml, pillow)..."
    pip3 install --no-cache-dir --force-reinstall "numpy<2" pyyaml pillow
fi
python3 -c "import numpy, matplotlib.pyplot, yaml, PIL.Image; print(f'✅ Python stack OK | NumPy {numpy.__version__}')"

# 3. Create workspace & package skeleton if missing
cd /workspace
mkdir -p swarm_ws/src
cd swarm_ws/src

if [ ! -d "swarm_ros_bridge" ]; then
    ros2 pkg create --build-type ament_python swarm_ros_bridge --dependencies rclpy geometry_msgs std_msgs
    echo "Created swarm_ros_bridge package."
fi

mkdir -p swarm_ros_bridge/launch

# 4. Build the workspace (`--symlink-install` lets Python # TODO edits apply immediately)
cd /workspace/swarm_ws
colcon build --packages-select swarm_ros_bridge --symlink-install
source /workspace/swarm_ws/install/setup.bash

# 5. Generate Lab 5 YAML configuration if `sim_lab5_init.py` is present
if [ -f "/workspace/swarm_ws/src/swarm_ros_bridge/sim_lab5_init.py" ]; then
    echo "⚙️ Generating Lab 5 configuration (/workspace/swarm_ws/sim_lab5_config.yml)..."
    python3 /workspace/swarm_ws/src/swarm_ros_bridge/sim_lab5_init.py
fi

# 6. Automate ROS 2 + workspace sourcing + pip constraint for future terminals
touch ~/.bashrc
if ! grep -q "source /opt/ros/humble/setup.bash" ~/.bashrc; then
    echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
fi
if ! grep -q "source /workspace/swarm_ws/install/setup.bash" ~/.bashrc; then
    echo "source /workspace/swarm_ws/install/setup.bash" >> ~/.bashrc
fi
if [ -f "/etc/pip-constraints.txt" ] && ! grep -q "PIP_CONSTRAINT=/etc/pip-constraints.txt" ~/.bashrc; then
    echo "export PIP_CONSTRAINT=/etc/pip-constraints.txt" >> ~/.bashrc
fi

echo ""
echo "=== ✅ Workspace Built & Environment Configured ==="
echo "Future terminals will load ROS 2 Humble and swarm_ws automatically."
echo "For this terminal, run:  source /workspace/swarm_ws/install/setup.bash"
echo "Launch Lab 5 with:       ros2 launch swarm_ros_bridge sim_lab5.launch.py active_states:=\"1\""
echo "Replay / analyze with:   ros2 run swarm_ros_bridge sim_lab5_replay"
