# Multi-Agent Robotic Systems: Coursework Simulation Environment

Welcome to the multi-agent robotics simulation framework. This environment is built on top of [OpenAI/Farama Gymnasium](https://gymnasium.farama.org/) and provides a modular testbed for distributed multi-agent algorithms, including consensus, aggregation, and formation control.

---

## Prerequisites

Before starting, ensure your machine has:
* **Python 3.10, 3.11, or 3.12** installed ([python.org](https://www.python.org/)).  
  *(Windows users: Ensure you tick **"Add Python to PATH"** during setup).*
* **Visual Studio Code** installed ([code.visualstudio.com](https://code.visualstudio.com/)).
* The official **Python Extension for VS Code** (by Microsoft) installed via the Extensions tab (`Ctrl+Shift+X` or `Cmd+Shift+X`).

---

## Getting Started

### 1. Clone the Repository and Open VS Code
Clone the coursework repository to your local machine and open it:

```bash
git clone [https://github.com/](https://github.com/)<your-org-or-username>/swarm-coursework-env.git
cd swarm-coursework-env
code .
```

### 2. Set Up the Virtual Environment
Open the integrated terminal in VS Code (`Ctrl + \`` or `Cmd + \``) and run:

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
> **Windows Note:** If you see an execution policy error, run PowerShell as Administrator once and execute:  
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

### 3. Install the Environment in Editable Mode
Upgrade `pip` and install the package dependencies with development links:

```bash
python -m pip install --upgrade pip
pip install -e .
```

This command automatically installs all core libraries (`gymnasium`, `numpy`, `scipy`, `pygame`, `matplotlib`, `pyyaml`) and links the `swarm_env` package so it can be imported anywhere.

### 4. Configure the VS Code Interpreter
1. Press `Ctrl + Shift + P` (or `Cmd + Shift + P` on macOS) to open the Command Palette.
2. Search for and select **Python: Select Interpreter**.
3. Choose the interpreter marked with `('.venv': venv)`:
   * **Linux/macOS:** `./.venv/bin/python`
   * **Windows:** `.\.venv\Scripts\python.exe`

### 5. Verify the Setup
Run the starter smoke test to ensure all dependencies and rendering components load correctly:

```bash
python coursework/run_assignment.py
```
Alternatively, press **F5** in VS Code to run in debug mode.

---

## Repository Architecture

```text
swarm-coursework-env/
├── docs/                      # Coursework instructions, API docs, and tasks
├── swarm_env/                 # Core framework package
│   ├── core/                  # Dynamics (agents), interaction topologies, arena
│   ├── envs/                  # Multi-agent Gymnasium environment wrapper
│   ├── algorithms/            # Reference and baseline controllers
│   └── visualizer/            # Pygame engine and Matplotlib trajectory plots
├── coursework/                # Student-facing assignment scripts and configs
│   ├── config_template.yaml   # Configurable simulation parameters
│   └── run_assignment.py      # Main entry point to test your controllers
├── pyproject.toml             # Package setup and dependencies
└── README.md
```

---

## Coursework Workflow

1. **Configurations:** Customize the simulation scenario in `coursework/config_template.yaml` (e.g., number of robots, communication radius, noise levels, target formation shape).
2. **Algorithm Implementation:** Implement your controllers inside the provided template functions in `coursework/run_assignment.py` (or individual task scripts). Your algorithms will interact with the environment via state observations and adjacency matrices.
3. **Execution & Evaluation:** Run the assignment to visualize agent behaviors via the Pygame display and inspect quantitative convergence/formation error metrics plotted automatically via Matplotlib.

---

## Troubleshooting

* **ModuleNotFoundError:** Ensure your virtual environment is active in your terminal (`(.venv)` should appear in your prompt) and that you ran `pip install -e .`.
* **Pygame Window Not Appearing (Linux):** If working over SSH or WSL2 without an X-server, ensure an X11 client (such as VcXsrv on Windows) is active, or use `render_mode="rgb_array"` for headless logging.