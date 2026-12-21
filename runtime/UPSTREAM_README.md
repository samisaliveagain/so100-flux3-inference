# Repoch Cookbook

Reference implementations for connecting devices to [Repoch](https://app.repoch.com) — live visualisation, recording, and real-time P2P control.

Every process is a first-class **device**. A device may act as a follower, leader, inference service, sensor, or several roles at once. Devices communicate peer-to-peer, while recording is selected per channel and started from a saved scene in the Repoch Devices canvas.

## New to Repoch?

Start with the [Getting started notebook](notebooks/getting-started-planar-arm/): drive a simulated arm with your hand in front of a webcam, record ten demonstrations, train a policy and watch it do the task. It needs no hardware and installs on its own, apart from this package.

## Supported Robots

| Robot | Type | Modules |
|-------|------|---------|
| **SO101** | Single arm (Feetech servos) | `robots/so101`, `controllers/so101` |
| **WidowX AI** | Single or bimanual (Trossen arms) | `robots/wxai`, `controllers/wxai` |
| **DK1** | Single arm (DM4310 motors) | `robots/dk1` |
| **Repoch Leader** | Leader arm with the Repoch Handle (Feetech servos) | `controllers/repoch_leader` |
| **Repoch Follower** | Single arm (Feetech servos) | `robots/repoch_follower` |

## Quickstart

The cookbook installs `repoch-client` from Repoch's package index, which is gated on your Repoch account. First follow [Install the client](https://docs.repoch.com/getting-started/install), including the `~/.netrc` entry under **Keep the key out of your commands**: `uv sync` reads the index credential from there.

```bash
# Clone and install (add --extra mujoco / --extra maniskill for the simulators)
git clone https://github.com/soursop-robotics/repoch-cookbook
cd repoch-cookbook
uv sync

# Copy the example config to the project root and edit for your hardware
cp config/Makefile.local.example Makefile.local
# Edit Makefile.local with your serial ports, IPs, and camera indices

# See all available commands
make help

# Example: SO101 single-process teleop
make so101-teleop
```

## Project Structure

```
src/repoch_cookbook/
  cameras/       Camera capture and streaming
  controllers/   Leader arms and inference controllers
  drivers/       Hardware communication (Dynamixel, Trossen, CAN)
  robots/        Robot implementations (follower arms)
  training/      Policy training on Repoch data (streaming recipes or generated datasets)
notebooks/       Self-contained notebook bundles, each installed on its own
scripts/         Convenience scripts for teleop and P2P wiring
guides/          Setup and training documentation
Makefile         All run targets (use `make help` to list them)
Makefile.local   Your machine-specific config (git-ignored)
```

## How It Works

A follower device publishes observations and receives action commands over P2P:

```python
from repoch_client import Repoch

repoch = Repoch()
follower = repoch.device("my_follower")
follower.input.time_series("actions", series=["j1", "j2", "j3"], on_data=on_action)
joint_pos = follower.output.time_series("joint_positions", series=["j1", "j2", "j3"])
```

A leader device publishes commands. Either its outputs or the follower's inputs can be selected for recording:

```python
from repoch_client import Repoch

repoch = Repoch()
leader = repoch.device("my_leader")
ch = leader.output.time_series("actions", series=["j1", "j2", "j3"])
repoch.p2p.connect("my_leader/actions", "my_follower/actions")
```

## Device sanity test

The interactive sanity demo creates command and sensor devices without requiring robot hardware:

```bash
# Terminal 1
repoch server

# Terminal 2: authenticate once when server auth is enabled
repoch login --web

# Start the demo (the stored login is reused)
uv run python scripts/simple_demos/sanity_demo.py
```

Alternatively, pass an existing user API key explicitly:

```bash
REPOCH__SERVER_HOST=localhost REPOCH__SERVER_PORT=8000 \
REPOCH__API_KEY=rp_usr_your_key make sanity-demo
```

Open `http://localhost:8080`, add one command device and one sensor device, then open the Repoch **Devices** page. Connect `joints` between them, select `joints` and `joint_state` for recording, save the arrangement as a scene, and use the scene Record/Stop controls. Camera and audio channels are optional and depend on local hardware.

See [robot_setup_guide.md](guides/robot_setup_guide.md) for the full guide including inference and connection management.

## Guides

- [SO101 Setup](guides/so101_setup.md) — calibration, wiring, teleop, and inference for SO101 arms
- [FLUX 3 inference](guides/flux3_inference.md) — run a FLUX 3 Action checkpoint on a Modal GPU against an SO-100 or SO101 arm
- [Repoch Leader](guides/repoch_leader.md) — servo numbering, calibration and P2P channels for the leader arm and its handle
- [Repoch Follower](guides/repoch_follower.md) — servo numbering, calibration and P2P channels for the follower arm
- [Training](guides/training_guide.md) — stream a saved recipe (or a generated dataset) into a LeRobot policy and upload it to Repoch

## Adding Your Own Robot

1. **Create a driver** in `drivers/` (if your hardware needs one)
2. **Create a follower** in `robots/yourrobot/follower.py` — define inputs (actions), outputs (observations), and wire them to your driver
3. **Create a controller** in `controllers/yourrobot/leader.py` — read your leader hardware and send actions
4. **Add scripts** in `scripts/yourrobot/` for teleop and P2P wiring
5. **Add CLI entry points** in `pyproject.toml` under `[project.scripts]`
6. **Add Makefile targets** for convenience

Use an existing implementation (e.g. `robots/so101/follower.py`) as a starting point — they all follow the same pattern.

## Requirements

- Python 3.10 to 3.13
- A Repoch account and the package index set up as in [Install the client](https://docs.repoch.com/getting-started/install)
- [uv](https://docs.astral.sh/uv/) package manager
- Hardware-specific dependencies are installed automatically
