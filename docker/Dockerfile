FROM osrf/ros:humble-desktop

# Avoid user interaction during apt installations
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies and Python tools
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-venv \
    git \
    nano \
    x11-apps \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements for the Gymnasium environment
RUN pip3 install --no-cache-dir \
    gymnasium>=0.29.0 \
    numpy>=1.24.0 \
    scipy>=1.10.0 \
    matplotlib>=3.7.0 \
    pygame>=2.5.0 \
    pyyaml>=6.0

# Set up the workspace directory
WORKDIR /workspace

# Copy the entrypoint script
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]