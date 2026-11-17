# Multi-Agent Robotic Systems

Welcome to the multi-agent robotics simulation framework. This environment is built on top of [OpenAI/Farama Gymnasium](https://gymnasium.farama.org/) and provides a modular testbed for distributed multi-agent algorithms, including consensus, aggregation, and formation control.

---

## Prerequisites

**For Local Python Setup (Standard):**
- **Python 3.10, 3.11, or 3.12** installed ([python.org](https://www.python.org/)).  
  *(Windows users: Ensure you tick **"Add Python to PATH"** during setup).*
- **Visual Studio Code** installed ([code.visualstudio.com](https://code.visualstudio.com/)).
- The official **Python Extension for VS Code** (by Microsoft) installed via the Extensions tab (`Ctrl+Shift+X` or `Cmd+Shift+X`).

**For ROS 2 Docker Setup (Advanced):**
- **Docker Desktop** installed and running ([docker.com](https://www.docker.com/products/docker-desktop/)).
- **Mac Users:** Install [XQuartz](https://www.xquartz.org/). 
- **Windows Users:** Install [VcXsrv](https://sourceforge.net/projects/vcxsrv/). Launch "XLaunch", select "Multiple windows", check "Disable access control", and proceed to finish.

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

This command automatically installs all core libraries (`gymnasium`, `numpy`, `scipy`, `pygame`, `matplotlib`, `pyyaml`) and links the package so it can be imported anywhere.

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
Inside the container terminal, navigate to the ROS 2 workspace, compile the packages using symlinks so code edits take effect immediately, and source the installation:

    cd /workspace/swarm_ws
    colcon build --symlink-install
    source /opt/ros/humble/setup.bash
    source install/setup.bash

### 4. Step-by-Step Guide to Running Simulations
To run any of the coursework modules inside the container, follow this two-step workflow:

1. **Initialize the Scenario & Generate Parameters:**
   Navigate into the source package directory and run the initialization script corresponding to your assignment:
   - **Coursework 1 (Consensus):**
     `python3 src/swarm_ros_bridge/coursework_cs_init.py`
   - **Coursework 2 (Aggregation):**
     `python3 src/swarm_ros_bridge/coursework_aggr_init.py`
   - **Coursework 3 (Flocking & Formation):**
     `python3 src/swarm_ros_bridge/coursework_form_init.py`
     
   *(Inspect the environment preview plot, then close the figure window to finalize parameter generation).*

2. **Launch the Simulation:**
   After the configuration file (`.yml`) is generated, launch the corresponding ROS 2 launch file:
   - **Consensus Simulation:**
     `ros2 launch swarm_ros_bridge coursework_cs.launch.py`
   - **Aggregation Simulation:**
     `ros2 launch swarm_ros_bridge coursework_aggr.launch.py`
   - **Flocking & Formation Simulation:**
     `ros2 launch swarm_ros_bridge coursework_form.launch.py`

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

       xhost +

You should see a confirmation message: `access control disabled, clients can connect from any host`.

Return to your Docker terminal and run your `ros2 launch` command again.

*(Note: The `xhost +` authorization resets every time you restart your Mac or XQuartz, so you will need to run it at the start of a new working session).*

---

## Repository Architecture

The repository is structured to separate the core simulation modules from the ROS 2 workspace package.

    Coursworks-Robotics-MultiAgent/
    ├── docker/                           # Dockerfile and compose configurations for ROS 2 setup
    ├── docs/                             # Coursework instructions, API docs, and tasks
    ├── swarm_ws/                         # ROS 2 Workspace (Main Development Area)
    │   └── src/                         
    │       └── swarm_ros_bridge/         # Primary ROS 2 package for all courseworks
    │           ├── launch/               # Launch files (coursework_cs.launch.py, etc.)
    │           ├── swarm_ros_bridge/     # Core Python modules and agent nodes
    │           │   ├── coordination_lib.py
    │           │   ├── multi_agent_gym.py
    │           │   ├── swarm_sim.py
    │           │   └── visualizer.py
    │           ├── coursework_cs_init.py # Init scripts for configuring scenarios
    │           ├── coursework_aggr_init.py
    │           ├── coursework_form_init.py
    │           ├── package.xml           # ROS 2 package metadata
    │           ├── setup.cfg            
    │           └── setup.py              # Python package setup
    ├── setup_environment.sh              # Automated Docker setup script
    ├── setup_ros_workspace.sh           
    ├── pyproject.toml                    # Package setup and dependencies
    ├── .gitignore                       
    ├── LICENSE                          
    └── README.md                        

*(Note: Configuration YAML files like `coursework_cs_params.yml` and simulation log archives like `ros_sim_log.npz` are generated dynamically within the package directory during runtime).*

---

## Troubleshooting & FAQ

- **`ModuleNotFoundError`:** Ensure your virtual environment is active in your local terminal (`(.venv)` should appear in your prompt) and that you ran `pip install -e .`.
- **`FileNotFoundError` during ROS 2 launch:** If a node crashes complaining about a missing YAML file (e.g., `coursework_cs_params.yml`), make sure you executed the matching initialization script (e.g., `python3 src/swarm_ros_bridge/coursework_cs_init.py`) *before* running `ros2 launch`.
- **Stale Code Changes Not Showing:** If you modify Python files in `src/swarm_ros_bridge/` but don't see the updates reflected at runtime, ensure you built the workspace with symlinks enabled:
  
      colcon build --symlink-install
      source install/setup.bash
      
- **Pygame/Matplotlib Window Not Appearing (Linux/WSL2):** If working over SSH or WSL2 without a native display server, ensure an X11 client (such as VcXsrv on Windows) is active, or check that your `DISPLAY` environment variable is exported correctly.