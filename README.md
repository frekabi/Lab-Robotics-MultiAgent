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
* **Mac Users:** Install [XQuartz](https://www.xquartz.org/). Open XQuartz, go to Preferences > Security, check "Allow connections from network clients", and restart your Mac.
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

### Automated Setup (Recommended)
We provide an automated script that checks for Docker, waits for the engine to start, and builds the container for you. Open your terminal in the repository root and run:

    chmod +x setup_environment.sh
    ./setup_environment.sh

*(Note: Mac users may be prompted to complete the Docker Desktop installation wizard if it is not already installed).*

### Manual Setup
If you prefer to set up the container manually:

1. **Build the Docker Image:**
Open a terminal, navigate to the `docker/` folder, and build the image:

    cd docker
    docker compose build

2. **Configure X11 Forwarding:**
Run the following in your host terminal to allow the container to render GUIs:
* **Mac:** `xhost + 127.0.0.1`
* **Windows (PowerShell):** `setx DISPLAY "127.0.0.1:0.0"`

3. **Start and Attach to the Container:**
Start the container in the background (this mounts your local repository):

    docker compose up -d

Attach a terminal to execute your code:

    docker exec -it swarm_ros2_env bash

Once inside, run `pip install -e .` from the `/workspace` directory, use standard ROS 2 commands, or execute Python files.

---

## Repository Architecture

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

---

## Coursework Workflow

1. **Configurations:** Customize the simulation scenario in `coursework/config_template.yaml` (e.g., number of robots, communication radius, noise levels, target formation shape).
2. **Algorithm Implementation:** Implement your controllers inside the provided template functions in `coursework/run_assignment.py` (or individual task scripts). Your algorithms will interact with the environment via state observations and adjacency matrices.
3. **Execution & Evaluation:** Run the assignment to visualize agent behaviors via the Pygame display and inspect quantitative convergence/formation error metrics plotted automatically via Matplotlib.

---

## Troubleshooting

* **ModuleNotFoundError:** Ensure your virtual environment is active in your terminal (`(.venv)` should appear in your prompt) and that you ran `pip install -e .`.
* **Pygame Window Not Appearing (Linux):** If working over SSH or WSL2 without an X-server, ensure an X11 client (such as VcXsrv on Windows) is active, or use `render_mode="rgb_array"` for headless logging.
* **Docker Display Error:** If the Matplotlib figure fails to open in Docker, ensure XQuartz/VcXsrv is running, access control is disabled, and you have run the `xhost` or `setx DISPLAY` command on your host machine.