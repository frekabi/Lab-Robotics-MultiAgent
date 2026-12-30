#!/usr/bin/env bash
# ===============================================================================
# File:               setup.bash
# Description:        Host-side environment setup: verifies Docker, builds and
#                     starts the ROS 2 Humble simulation container, and enables
#                     X11 display forwarding (macOS XQuartz / Linux).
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

echo "=== Multi-Agent Robotics Environment Setup ==="

# 1. Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "⚠️ Docker is not installed."

    if [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macOS detected. Checking for Homebrew..."
        if command -v brew &> /dev/null; then
            echo "Installing Docker Desktop via Homebrew..."
            brew install --cask docker
            echo "Opening Docker Desktop..."
            open -a Docker
            echo "❗️ ACTION REQUIRED: Please complete the Docker Desktop installation wizard on your screen."
        else
            echo "❌ Homebrew not found. Please download Docker Desktop manually:"
            echo "https://www.docker.com/products/docker-desktop/"
            exit 1
        fi
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "Linux detected. Installing Docker..."
        curl -fsSL https://get.docker.com -o get-docker.sh
        sudo sh get-docker.sh
        rm get-docker.sh
    else
        echo "❌ Unsupported OS for automatic installation. Please install Docker manually."
        exit 1
    fi
fi

# 2. Wait for Docker Engine to be ready
echo "⏳ Waiting for Docker engine to be ready..."
while ! docker info > /dev/null 2>&1; do
    echo "Waiting for Docker to start... (If you just installed it, make sure the application is open and running!)"
    sleep 5
done
echo "✅ Docker is running!"

# 3. Build and Start the Container
echo "⚙️ Building and starting the ROS 2 simulation container..."
if [ ! -d "docker" ]; then
    echo "❌ Error: 'docker' directory not found. Please run this script from the repository root."
    exit 1
fi

cd docker
docker compose build
docker compose up -d

# 4. Configure X11 Display Forwarding (safe under `set -e`)
echo ""
echo "=== Configuring Display Settings ==="
XHOST_BIN="$(command -v xhost || true)"
if [ -z "$XHOST_BIN" ] && [ -x "/opt/X11/bin/xhost" ]; then
    XHOST_BIN="/opt/X11/bin/xhost"
fi

if [ -n "$XHOST_BIN" ]; then
    if [[ "$OSTYPE" == "darwin"* ]]; then
        "$XHOST_BIN" +localhost > /dev/null 2>&1 \
            && echo "✅ X11 display forwarding authorized (macOS XQuartz: localhost)." \
            || echo "⚠️ XQuartz is not open yet. Open XQuartz and run: $XHOST_BIN +localhost"
    else
        "$XHOST_BIN" +local:docker > /dev/null 2>&1 \
            && echo "✅ X11 display forwarding authorized (Linux: local:docker)." \
            || echo "⚠️ Could not authorize X11 (headless session or DISPLAY unset). Skipping."
    fi
else
    echo "ℹ️ xhost not found. Skipping X11 authorization (install XQuartz on macOS or VcXsrv on Windows for live plots)."
fi

echo ""
echo "=== ✅ Setup Complete! ==="
echo "The simulation container is now running in the background."
echo "To enter the environment and build/run your workspace, execute:"
echo ""
echo "    docker exec -it swarm_ros2_env bash"
echo ""
