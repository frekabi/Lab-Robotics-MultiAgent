#!/bin/bash
set -e

# Source the ROS 2 setup file
source /opt/ros/humble/setup.bash

# Execute the command passed into the container
exec "$@"