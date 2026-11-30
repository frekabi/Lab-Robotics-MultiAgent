# Multi-Agent Robotic Systems

Welcome to the multi-agent robotics simulation framework. This repository provides a modular environment for studying distributed multi-agent algorithms, including consensus, aggregation, flocking, and formation control.

The core simulation environment is built on [Gymnasium](https://gymnasium.farama.org/). A ROS 2 interface is provided through a Docker environment based on Ubuntu 22.04 and ROS 2 Humble.

---

## Prerequisites

### Local Python Setup

Install the following software:

- **Python 3.10, 3.11, or 3.12** ([python.org](https://www.python.org/))
- **Git**
- **Visual Studio Code** ([code.visualstudio.com](https://code.visualstudio.com/))
- The official **Python extension for Visual Studio Code** by Microsoft

> **Windows users:** When installing Python, select **Add Python to PATH**.

### ROS 2 Docker Setup

For the ROS 2 coursework environment, install:

- **Docker Desktop** ([docker.com](https://www.docker.com/products/docker-desktop/))
- **Git**

Additional graphical display software is required on some operating systems:

- **macOS:** Install [XQuartz](https://www.xquartz.org/)
- **Windows:** Install [VcXsrv](https://sourceforge.net/projects/vcxsrv/)

For VcXsrv, launch **XLaunch**, select **Multiple windows**, enable **Disable access control**, and complete the configuration.

---

# Getting Started: Local Python Setup

## 1. Clone the Repository

Open a terminal and run:

```bash
git clone https://github.com/frekabi/Coursworks-Robotics-MultiAgent.git
cd Coursworks-Robotics-MultiAgent
code .
```

## 2. Create a Virtual Environment

Open the integrated terminal in Visual Studio Code.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell reports an execution-policy error, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the virtual environment again.

## 3. Install the Environment

Upgrade `pip` and install the repository in editable mode:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

On systems where the Python executable is named `python3`, use:

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

This installs the required dependencies and exposes the `swarm_ros_bridge` Python package.

## 4. Configure the Visual Studio Code Interpreter

1. Press `Ctrl + Shift + P`, or `Cmd + Shift + P` on macOS.
2. Select **Python: Select Interpreter**.
3. Select the interpreter from `.venv`.

Typical paths are:

- **Linux/macOS:** `./.venv/bin/python`
- **Windows:** `.\.venv\Scripts\python.exe`

## 5. Verify the Installation

Run:

```bash
python -c "import swarm_ros_bridge; print(swarm_ros_bridge.__file__)"
```

or, if your system uses `python3`:

```bash
python3 -c "import swarm_ros_bridge; print(swarm_ros_bridge.__file__)"
```

The command should complete without an import error.

## 6. Test the Default Coursework 1 Scenario

Coursework 1 uses the consensus scenario. From the repository root, run:

```bash
python swarm_ws/src/swarm_ros_bridge/coursework_cs_init.py
```

or:

```bash
python3 swarm_ws/src/swarm_ros_bridge/coursework_cs_init.py
```

A preview of the default consensus environment should appear.

Inspect the environment and close the figure window to complete the parameter-generation process.

> This checks the Python environment and Coursework 1 configuration. Running the complete ROS 2 simulation requires the Docker setup below.

---

# Getting Started: Docker and ROS 2

The Docker environment provides a standardized **Ubuntu 22.04 and ROS 2 Humble** environment. Students do not need to install ROS 2 separately on their host machine.

## 1. Start Docker Desktop

Ensure Docker Desktop is installed and running.

## 2. Run the Automated Setup

From the repository root, run:

```bash
chmod +x setup_environment.sh
./setup_environment.sh
```

The setup script prepares the Docker environment and starts the container.

> **macOS users:** You may be prompted to complete the Docker Desktop configuration if it has not previously been configured.

## 3. Enter the Docker Container

Run:

```bash
docker exec -it swarm_ros2_env bash
```

The remaining commands in this section should be executed **inside the Docker container**.

> Inside the ROS 2 Docker container, use `python3` rather than `python`.

## 4. Build the ROS 2 Workspace

Source ROS 2 and move to the workspace:

```bash
source /opt/ros/humble/setup.bash
cd /workspace/swarm_ws
```

For a clean build, remove any previous generated build directories:

```bash
rm -rf build install log
```

Then build using symbolic links:

```bash
colcon build --symlink-install
```

After the build completes, source the workspace:

```bash
source install/setup.bash
```

You can verify that ROS 2 can find the package using:

```bash
ros2 pkg prefix swarm_ros_bridge
```

A successful installation should return a path similar to:

```text
/workspace/swarm_ws/install/swarm_ros_bridge
```

> In each new Docker terminal, remember to source both ROS 2 and the workspace before running a simulation:
>
> ```bash
> source /opt/ros/humble/setup.bash
> source /workspace/swarm_ws/install/setup.bash
> ```

---

# Running the Courseworks

Each coursework follows the same two-stage workflow:

1. **Generate the scenario configuration**
2. **Launch the ROS 2 simulation**

The initialization script must be run before the corresponding ROS 2 launch command because it generates the required parameter file.

---

## Coursework 1: Consensus

This is the recommended scenario for verifying that the complete environment works correctly.

From `/workspace/swarm_ws`, run:

```bash
python3 src/swarm_ros_bridge/coursework_cs_init.py
```

A preview of the default consensus scenario should appear.

Inspect the scenario and close the preview window. Then launch the simulation:

```bash
ros2 launch swarm_ros_bridge coursework_cs.launch.py
```

The simulation should now run using the default Coursework 1 configuration.

---

## Coursework 2: Aggregation

Generate the scenario:

```bash
python3 src/swarm_ros_bridge/coursework_aggr_init.py
```

Inspect and close the preview window, then launch:

```bash
ros2 launch swarm_ros_bridge coursework_aggr.launch.py
```

---

## Coursework 3: Flocking and Formation

Generate the scenario:

```bash
python3 src/swarm_ros_bridge/coursework_form_init.py
```

Inspect and close the preview window, then launch:

```bash
ros2 launch swarm_ros_bridge coursework_form.launch.py
```

---

# Recommended Coursework Workflow

For each coursework:

1. Start Docker Desktop.
2. Enter the ROS 2 container.
3. Source ROS 2 and the workspace.
4. Run the appropriate coursework initialization script.
5. Inspect and close the scenario preview.
6. Launch the corresponding ROS 2 simulation.
7. Modify the designated student code as described in the coursework instructions.
8. Run the scenario again to test the changes.

For example, after entering a new Docker terminal:

```bash
source /opt/ros/humble/setup.bash
source /workspace/swarm_ws/install/setup.bash
cd /workspace/swarm_ws
```

Then, for Coursework 1:

```bash
python3 src/swarm_ros_bridge/coursework_cs_init.py
ros2 launch swarm_ros_bridge coursework_cs.launch.py
```

---

# XQuartz Diagnosis and Setup on macOS

Docker operates in an isolated environment and requires permission to display graphical windows through XQuartz.

## Step 1: Initial XQuartz Configuration

This normally needs to be done only once.

1. Open **XQuartz**.
2. Open **Settings > Security** or **Preferences > Security**, depending on your XQuartz version.
3. Enable **Allow connections from network clients**.
4. Completely quit and restart XQuartz.

## Step 2: Authorize the Docker Display Connection

If the simulation reports:

```text
Authorization required, but no authorization protocol specified
```

or Matplotlib reports that it is using the non-interactive `agg` backend, open a **normal macOS terminal outside Docker** and run:

```bash
xhost +
```

You should see a message similar to:

```text
access control disabled, clients can connect from any host
```

Return to the Docker terminal and launch the simulation again.

> This authorization may need to be repeated after restarting macOS or XQuartz.

---

# Repository Architecture

```text
Coursworks-Robotics-MultiAgent/
├── docker/                           # Docker configuration
├── docs/                             # Coursework instructions and supporting documentation
├── swarm_ws/                         # ROS 2 workspace
│   └── src/
│       └── swarm_ros_bridge/         # Main ROS 2 package
│           ├── launch/               # ROS 2 launch files
│           ├── swarm_ros_bridge/     # Core Python package
│           │   ├── coordination_lib.py
│           │   ├── multi_agent_gym.py
│           │   ├── swarm_sim.py
│           │   └── visualizer.py
│           ├── coursework_cs_init.py
│           ├── coursework_aggr_init.py
│           ├── coursework_form_init.py
│           ├── package.xml
│           ├── setup.cfg
│           └── setup.py
├── setup_environment.sh              # Automated Docker setup
├── setup_ros_workspace.sh            # ROS workspace setup
├── pyproject.toml                    # Root Python package configuration
├── .gitignore
├── LICENSE
└── README.md
```

The ROS 2 directories below are generated locally during a `colcon` build and should not be committed:

```text
swarm_ws/build/
swarm_ws/install/
swarm_ws/log/
```

Coursework parameter files and simulation logs may also be generated dynamically during execution.

---

# Troubleshooting

## `ModuleNotFoundError: No module named 'swarm_ros_bridge'`

For the local Python environment, ensure your virtual environment is active and reinstall the repository:

```bash
python -m pip install -e .
```

Verify the installation:

```bash
python -c "import swarm_ros_bridge; print(swarm_ros_bridge.__file__)"
```

Use `python3` instead of `python` where appropriate.

---

## ROS 2 Cannot Find `swarm_ros_bridge`

Make sure ROS 2 and the workspace have both been sourced:

```bash
source /opt/ros/humble/setup.bash
source /workspace/swarm_ws/install/setup.bash
```

Check that ROS 2 can find the package:

```bash
ros2 pkg prefix swarm_ros_bridge
```

---

## `FileNotFoundError` for a Coursework YAML File

The initialization script must be run before launching the corresponding simulation.

For Coursework 1:

```bash
cd /workspace/swarm_ws
python3 src/swarm_ros_bridge/coursework_cs_init.py
```

Then run:

```bash
ros2 launch swarm_ros_bridge coursework_cs.launch.py
```

---

## Problems Caused by a Previous ROS 2 Build

Remove the generated build directories and rebuild:

```bash
cd /workspace/swarm_ws
rm -rf build install log
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

---

## Python Code Changes Are Not Reflected

Ensure that the workspace was built using:

```bash
colcon build --symlink-install
```

After rebuilding, source it again:

```bash
source install/setup.bash
```

---

## Pygame or Matplotlib Window Does Not Appear

Check that:

- Docker Desktop is running.
- XQuartz or VcXsrv is running when required.
- The display configuration has been set correctly.
- macOS users have authorized the XQuartz connection using `xhost +`.

---

# Clean Rebuild

If you encounter unexplained ROS 2 build or package-discovery problems, perform a clean rebuild:

```bash
source /opt/ros/humble/setup.bash
cd /workspace/swarm_ws
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

Then verify:

```bash
ros2 pkg prefix swarm_ros_bridge
```

Finally, test Coursework 1:

```bash
python3 src/swarm_ros_bridge/coursework_cs_init.py
ros2 launch swarm_ros_bridge coursework_cs.launch.py
```