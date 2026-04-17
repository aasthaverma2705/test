# nvidia-wbc

Whole-Body Control (WBC) node for the **Unitree G1** humanoid robot using NVIDIA GR00T GEAR WBC ONNX policies and CycloneDDS. No ROS2 dependency — everything runs over the Unitree DDS layer directly.

---

## Overview

The node subscribes to a DDS `rt/cmd_vel` topic (standard `geometry_msgs/Twist`) and drives the robot's legs and waist using a pair of ONNX neural network policies trained with GEAR WBC:

- **Balance policy** — active when velocity command is near zero; holds a stable stance
- **Walk policy** — active when a non-zero velocity command is received; produces locomotion

All other parameters (policy on/off, base height, gait frequency, body orientation) are controlled via keyboard in the terminal where the node runs.

```
rt/cmd_vel  (geometry_msgs/Twist)
      │  vx, vy, vyaw
      ▼
┌─────────────────────────────┐
│  nvidia_wbc_node.py  50 Hz  │◄── Keyboard (policy, height, freq, orientation)
└─────────────────────────────┘
      │ rt/lowstate (robot state)        │ rt/lowcmd (motor commands)
      ▼                                  ▼
            Unitree G1  (CycloneDDS)
```

---

## Installation

### 1. Clone the workspace (with submodules)

This package lives inside the `locomotion_ws` workspace repo. The Unitree SDK is tracked as a git submodule — use `--recurse-submodules` so it is checked out automatically:

```bash
git clone --recurse-submodules <locomotion_ws-repo-url>
cd locomotion_ws/nvidia-wbc
```

If you already cloned without `--recurse-submodules`, initialise the submodule manually:

```bash
git submodule update --init --recursive
```

### 2. Install the Unitree SDK

The SDK is at `external_dependencies/unitree_sdk2_python/`. Add it to your Python environment:

```bash
cd external_dependencies/unitree_sdk2_python
pip install -e .
cd ../..
```

The node also adds it to `sys.path` at runtime, so this step is optional if you only ever run from this directory.

### 3. Install Python dependencies

```bash
pip install onnxruntime torch numpy pyyaml
```

`pinocchio` is required for robot kinematics:

```bash
# Option A — conda (recommended)
conda install -c conda-forge pinocchio

# Option B — apt (Ubuntu 22.04)
sudo apt install python3-pinocchio
```

The ONNX policy models are in `models/` and the G1 URDF is in `robot_model/model_data/g1/`. Run the node directly from the `nvidia-wbc/` directory.

---

## Running

### Simulation (loopback)

```bash
cd /path/to/nvidia-wbc
python nvidia_wbc_node.py
```

The node uses `DDS_NETWORK = "lo"` (loopback) by default, which works with MuJoCo / Isaac Sim simulators that publish on the same machine.

### Real robot

Change `DDS_NETWORK` in `nvidia_wbc_node.py`:

```python
DDS_NETWORK = "eth0"   # or whichever interface connects to the robot
```

then run the same command.

### Sending velocity commands

Any DDS publisher writing `geometry_msgs/Twist` to `rt/cmd_vel` will work. For quick testing using the Unitree SDK Python API:

```python
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Twist_

ChannelFactoryInitialize(0, "lo")
pub = ChannelPublisher("rt/cmd_vel", Twist_)
pub.Init()

msg = Twist_()
msg.linear.x  =  0.3   # forward 0.3 m/s
msg.angular.z =  0.0
pub.Write(msg)
```

---

## Keyboard controls

| Key | Action |
|-----|--------|
| `]` | **Activate** walking policy |
| `o` | **Deactivate** policy (robot holds position) |
| `z` / `Space` | **Emergency stop** — zeros velocity, blocks cmd_vel until next key |
| `1` / `2` | Raise / lower base height ±0.05 m |
| `n` / `m` | Decrease / increase gait frequency (1.0 – 2.0 Hz) |
| `3` / `4` | Roll tilt −/+ 10° |
| `5` / `6` | Pitch tilt −/+ 10° |
| `7` / `8` | Body yaw tilt −/+ 10° |
| `ESC` / `Ctrl-C` | Quit |

> The policy starts **OFF** at launch for safety. Always press `]` to activate after the robot is in a safe standing position.

---

## Codebase architecture

```
nvidia-wbc/
├── nvidia_wbc_node.py          # Main entry point
├── load_wbc_policy.py          # ONNX policy wrapper (G1GearWbcPolicy)
├── wbc_utils.py                # Config loader, gravity computation
├── g1_wbc.yaml                 # Policy configuration
├── models/
│   ├── GR00T-WholeBodyControl-Balance.onnx
│   └── GR00T-WholeBodyControl-Walk.onnx
├── robot_model/
│   ├── robot_model.py          # Pinocchio-based kinematics (RobotModel)
│   ├── instantiation/g1.py     # G1-specific factory
│   ├── model_data/g1/          # URDF + STL meshes
│   └── supplemental_info/g1/   # Joint groupings, limits, default poses
└── external_dependencies/
    └── unitree_sdk2_python/    # Unitree DDS SDK (git submodule)
```

### `nvidia_wbc_node.py`

The main script. Owns three concurrent activities:

| Thread | Responsibility |
|--------|---------------|
| **Main (50 Hz loop)** | Keyboard polling, pushing commands to policy, running inference, publishing `rt/lowcmd` |
| **DDS SDK thread** | Delivers `rt/lowstate` and `rt/cmd_vel` callbacks into the main loop via shared state + locks |
| **KeyboardReader daemon** | Reads raw stdin in background; main loop drains one key per tick |

**Control loop per tick:**
1. Drain one keyboard key → update `TeleopState` (height, freq, orientation, policy on/off)
2. Read latest `_cmd_vel` (written by the DDS `rt/cmd_vel` callback) → set `policy.cmd`
3. If a new `rt/lowstate` has arrived: extract 29 motor positions/velocities + IMU quaternion/gyro → build observation dict → call `policy.set_observation()` + `policy.get_action()` → merge lower-body targets with current upper-body position → build `LowCmd` → publish via DDS

### `load_wbc_policy.py` — `G1GearWbcPolicy`

Wraps two ONNX models and maintains a 6-frame observation history.

**Policy selection:**
```
‖cmd‖ < 0.05  →  Balance policy  (stationary hold)
‖cmd‖ ≥ 0.05  →  Walk policy     (locomotion)
```

**Observation vector** (86 values × 6 history frames = 516 total):

| Slice | Content |
|-------|---------|
| `[0:3]` | Velocity command × cmd_scale |
| `[3:4]` | Base height command |
| `[4:7]` | Roll / pitch / yaw command |
| `[7:10]` | Angular velocity (gyro × ang_vel_scale) |
| `[10:13]` | Gravity direction in body frame |
| `[13:42]` | 29 joint positions (scaled) |
| `[42:71]` | 29 joint velocities (scaled) |
| `[71:86]` | Previous action (15 lower-body joints) |

**Action output:** 15 target joint positions (lower body only) scaled by `action_scale` and offset by `default_angles`.

When `use_policy_action = False`, the policy outputs the current measured joint positions instead — the robot holds still without fighting itself.

### `robot_model/` — `RobotModel`

Pinocchio-based rigid-body model of the G1 (29 DOF, from URDF). Key methods used by the node:

| Method | Purpose |
|--------|---------|
| `get_configuration_from_actuated_joints(q)` | Expand 29-motor array to full config (incl. floating base) |
| `get_joint_group_indices("lower_body")` | Indices of 15 lower-body joints within full config |
| `get_body_actuated_joints(q_full)` | Extract 29-motor array from full config (motor order) |

### `wbc_utils.py`

- `load_config(path)` — parses `g1_wbc.yaml`, converts lists to numpy arrays
- `get_gravity_orientation(quat)` — rotates `[0, 0, -1]` gravity vector into body frame via quaternion inverse; used as part of the observation

### `g1_wbc.yaml`

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `num_actions` | 15 | Lower-body DOF controlled by policy |
| `num_obs` | 516 | Total observation size (86 × 6 history) |
| `obs_history_len` | 6 | Frames of history fed to network |
| `action_scale` | 0.25 | Scales network output before adding default angles |
| `cmd_scale` | [2.0, 2.0, 0.5] | Scales vx/vy/vyaw in observation |
| `height_cmd` | 0.74 m | Default pelvis height |
| `freq_cmd` | 0.75 Hz | Default gait clock frequency |
| `kps` / `kds` | — | PD gains for 15 lower-body joints |
| `default_angles` | — | Standing pose (15 joints) |

---

## DDS topics

| Topic | Type | Direction | Description |
|-------|------|-----------|-------------|
| `rt/cmd_vel` | `geometry_msgs/Twist` | **IN** | Linear x/y and angular z velocity commands |
| `rt/lowstate` | `unitree_hg/LowState` | **IN** | 29-motor positions/velocities + IMU data |
| `rt/lowcmd` | `unitree_hg/LowCmd` | **OUT** | 29-motor PD position targets |

The `rt/` prefix is the Unitree real-time DDS namespace. All topics use CycloneDDS on the network interface configured by `DDS_NETWORK`.

---

## Safety notes

- The policy is **off by default**. The robot will hold its joint positions (not go limp) until `]` is pressed.
- The `z` / `Space` emergency stop zeroes velocity and blocks incoming `rt/cmd_vel` messages until any other key is pressed. Use it to cleanly stop the robot before deactivating the policy.
- PD gains are set for the real G1 hardware. In simulation, if the robot oscillates, reduce `kps`/`kds` in `g1_wbc.yaml` or tune `MOTOR_KP`/`MOTOR_KD` directly in `nvidia_wbc_node.py`.
- `MODE_MACHINE = 5` must match the robot's configured mode. Verify this before running on hardware.
