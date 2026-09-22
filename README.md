# Multi-Agent Robotic Systems

Welcome to the multi-agent robotics simulation framework. This environment is built on top of [OpenAI/Farama Gymnasium](https://gymnasium.farama.org/) and provides a modular testbed for distributed multi-agent algorithms, including consensus, aggregation, and formation control.

---

## Prerequisites

**For Local Python Setup (Standard):**
* **Python 3.10, 3.11, or 3.12** installed ([python.org](https://www.python.org/)).  
  *(Windows users: Ensure you tick **"Add Python to PATH"** during setup).*
* **Visual Studio Code** installed ([code.visualstudio.com](https://code.visualstudio.com/)).
* The official **Python Extension for VS Code** (by Microsoft) installed via the Extensions tab (`Ctrl+Shift+X` or `Cmd+Shift+X`).

**For ROS 2 Docker Setup (Advanced):**
* **Docker Desktop** installed and running ([docker.com](https://www.docker.com/products/docker-desktop/)).
* **Mac Users:** Install [XQuartz](https://www.xquartz.org/). 
* **Windows Users:** Install [VcXsrv](https://sourceforge.net/projects/vcxsrv/). Launch "XLaunch", select "Multiple windows", check "Disable access control", and proceed to finish.

---

## Getting Started: Local Python Setup

### 1. Clone the Repository and Open VS Code
Clone the coursework repository to your local machine and open it:

    git clone https://github.com/frekabi/Coursworks-Robotics-MultiAgent.git
    cd Coursworks-Robotics-MultiAgent
    code .

### 2. Set Up the Virtual Environment
Open the integrated terminal in VS Code (`Ctrl + \`` or `Cmd + \``) and run:

**macOS / Linux:**

    python3 -m venv .venv
    source .venv/bin/activate

**Windows (PowerShell):**

    python -m venv .venv
    .venv\Scripts\Activate.ps1

> **Windows Note:** If you see an execution policy error, run PowerShell as Administrator once and execute:  
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 3. Install the Environment in Editable Mode
Upgrade `pip` and install the package dependencies with development links:

    python -m pip install --upgrade pip
    pip install -e .

This command automatically installs all core libraries (`gymnasium`, `numpy`, `scipy`, `pygame`, `matplotlib`, `pyyaml`) and links the `swarm_env` package so it can be imported anywhere.

### 4. Configure the VS Code Interpreter
1. Press `Ctrl + Shift + P` (or `Cmd + Shift + P` on macOS) to open the Command Palette.
2. Search for and select **Python: Select Interpreter**.
3. Choose the interpreter marked with `('.venv': venv)`:
   * **Linux/macOS:** `./.venv/bin/python`
   * **Windows:** `.\.venv\Scripts\python.exe`

### 5. Verify the Setup
Run the starter smoke test to ensure all dependencies and rendering components load correctly:

    python coursework/run_assignment.py

Alternatively, press **F5** in VS Code to run in debug mode.

---

## Getting Started: Docker Container (ROS 2)

For students utilizing ROS 2, a Docker container standardizes the Ubuntu 22.04 and ROS 2 Humble environment.

### 1. Automated Setup & Booting the Container
We provide an automated script that checks for Docker, configures the X11 display bridge, and builds the container for you. Open your terminal in the repository root and run:

    chmod +x setup_environment.sh
    ./setup_environment.sh

*(Note: Mac users may be prompted to complete the Docker Desktop installation wizard if it is not already installed).*

### 2. Enter the Docker Workspace
Once the setup script finishes and the container is running in the background, attach a terminal to execute your code:

    docker exec -it swarm_ros2_env bash

### 3. Build the ROS 2 Package
Inside the container terminal, navigate to the ROS 2 workspace, compile the packages, and source the installation:

    cd /workspace/swarm_ws
    colcon build
    source install/setup.bash

### 4. Launch the Simulation
Test the environment to ensure the Matplotlib GUI correctly bridges to your host machine:

    ros2 launch swarm_ros_bridge swarm.launch.py

---

## XQuartz Diagnosis & Setup (macOS)

Docker operates in an isolated network, meaning it requires explicit permission to draw windows on your Mac's screen. If the live Matplotlib animation fails to appear, follow these steps to clear the security barrier.

### Step 1: Initial XQuartz Configuration (One-Time Setup)
1. Open **XQuartz**.
2. Navigate to **Preferences > Security** in the top menu bar.
3. Check the box for **"Allow connections from network clients"**.
4. Completely quit and restart XQuartz for this setting to take effect.

### Step 2: Authorize the Docker Display Bridge
If you run the launch file and receive an `Authorization required, but no authorization protocol specified` error, or a warning that `Matplotlib is currently using agg`, XQuartz is actively rejecting Docker's graphics request.

1. Leave your Docker terminal open.
2. Open a **new, standard Mac terminal** (outside of Docker).
3. Run the following command to drop the access control barrier:
   ```bash
   xhost +

You should see a confirmation message: access control disabled, clients can connect from any host.

Return to your Docker terminal and run ros2 launch swarm_ros_bridge swarm.launch.py again.

(Note: The xhost + authorization resets every time you restart your Mac or XQuartz, so you will need to run it at the start of a new working session).

### Repository Architecture
    swarm-coursework-env/
    ├── docker/                    # Dockerfile and compose configurations for ROS 2 setup
    ├── docs/                      # Coursework instructions, API docs, and tasks
    ├── swarm_env/                 # Core framework package
    │   ├── core/                  # Dynamics (agents), interaction topologies, arena
    │   ├── envs/                  # Multi-agent Gymnasium environment wrapper
    │   ├── algorithms/            # Reference and baseline controllers
    │   └── visualizer/            # Pygame engine and Matplotlib trajectory plots
    ├── coursework/                # Student-facing assignment scripts and configs
    │   ├── config_template.yaml   # Configurable simulation parameters
    │   └── run_assignment.py      # Main entry point to test your controllers
    ├── setup_environment.sh       # Automated Docker setup script
    ├── pyproject.toml             # Package setup and dependencies
    └── README.md

### Troubleshooting
ModuleNotFoundError: Ensure your virtual environment is active in your terminal ((.venv) should appear in your prompt) and that you ran pip install -e ..

Pygame Window Not Appearing (Linux): If working over SSH or WSL2 without an X-server, ensure an X11 client (such as VcXsrv on Windows) is active, or use render_mode="rgb_array" for headless logging.