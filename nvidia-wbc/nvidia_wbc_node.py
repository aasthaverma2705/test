#!/usr/bin/env python3
"""
nvidia_wbc_node.py  —  DDS Whole-Body-Control Node for Unitree G1

Architecture
------------
  rt/cmd_vel  (geometry_msgs/Twist via CycloneDDS)
        │
        ▼
  Main control loop  (50 Hz)
        │
        ├─ Reads  robot LowState  via Unitree DDS  (rt/lowstate)
        ├─ Runs   G1GearWbcPolicy (ONNX)
        └─ Writes robot LowCmd    via Unitree DDS  (rt/lowcmd)

Keyboard controls (for parameters not available via cmd_vel)
------------------------------------------------------------
  ]           ACTIVATE  neural-network walking policy
  O           DEACTIVATE policy  (robot holds last joint positions)
  Z / SPACE   EMERGENCY STOP — zero velocity override
  1 / 2       raise / lower base height  ±0.05 m per press
  N / M       decrease / increase gait frequency
  3 / 4       roll  tilt  −/+ 10°
  5 / 6       pitch tilt  −/+ 10°
  7 / 8       yaw   tilt  −/+ 10°
  ESC / Ctrl-C  quit

Run
---
  cd /path/to/nvidia-wbc
  python nvidia_wbc_node.py
  # In another terminal, publish velocity:
  # (any DDS publisher writing geometry_msgs/Twist to rt/cmd_vel)
"""

import sys
import os
import termios
import time
import tty
import threading

import numpy as np

# ── Add vendored Unitree SDK to path ─────────────────────────────────────────
_sdk_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "external_dependencies", "unitree_sdk2_python")
if _sdk_path not in sys.path:
    sys.path.insert(0, _sdk_path)

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelPublisher,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Twist_
from unitree_sdk2py.utils.crc import CRC

from load_wbc_policy import G1GearWbcPolicy
from robot_model.instantiation.g1 import instantiate_g1_robot_model


# ──────────────────────────────────────────────────────────────────────────────
# Hardware constants
# ──────────────────────────────────────────────────────────────────────────────
NUM_MOTORS   = 29
MODE_NORMAL  = 0x0A
MODE_MACHINE = 5
MODE_PR      = 0
POS_STOP_F   = 2_146_000_000.0
VEL_STOP_F   = 16_000.0

# PD gains — order: left-leg(6), right-leg(6), waist(3), left-arm(7), right-arm(7)
MOTOR_KP = np.array([
    150, 150, 150, 200, 40, 40,
    150, 150, 150, 200, 40, 40,
    250, 250, 250,
    100, 100,  40,  40, 20, 20, 20,
    100, 100,  40,  40, 20, 20, 20,
], dtype=np.float32)

MOTOR_KD = np.array([
      2,   2,   2,   4,   2,   2,
      2,   2,   2,   4,   2,   2,
      5,   5,   5,
      5,   5,   2,   2,   2,   2,   2,
      5,   5,   2,   2,   2,   2,   2,
], dtype=np.float32)

MAX_VX   = 1.0   # m/s
MAX_VY   = 0.6   # m/s
MAX_VYAW = 0.6   # rad/s
STEP_H   = 0.05  # m per key press

CONTROL_HZ  = 50
DDS_NETWORK = "lo"   # "lo" = loopback/simulation; "eth0" for real robot


# ──────────────────────────────────────────────────────────────────────────────
# Non-blocking keyboard reader  (background daemon thread, raw-mode stdin)
# ──────────────────────────────────────────────────────────────────────────────
class KeyboardReader:
    def __init__(self):
        self._key    = None
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._fd     = sys.stdin.fileno()
        self._saved  = termios.tcgetattr(self._fd)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        tty.setraw(self._fd)
        try:
            while not self._stop.is_set():
                ch = sys.stdin.read(1)
                with self._lock:
                    self._key = ch
        finally:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def get_key(self):
        with self._lock:
            k, self._key = self._key, None
        return k

    def stop(self):
        self._stop.set()
        try:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
        except Exception:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Teleop state  (keyboard-controlled parameters only — velocity comes from DDS)
# ──────────────────────────────────────────────────────────────────────────────
class TeleopState:
    def __init__(self, height_init: float, freq_init: float):
        self.height    =  height_init
        self.freq      =  freq_init
        self.roll      =  0.0
        self.pitch     =  0.0
        self.body_yaw  =  0.0
        self.policy_on =  False   # press ] to activate
        self.quit      =  False
        self._dirty    =  True    # force display on first frame

    def apply_key(self, key: str):
        if key in ('\x1b', '\x03'):       # ESC or Ctrl-C
            self.quit = True
            return

        before = (self.height, self.freq, self.roll, self.pitch,
                  self.body_yaw, self.policy_on)

        if   key == ']':    self.policy_on = True
        elif key == 'o':    self.policy_on = False
        elif key == '1':    self.height += STEP_H
        elif key == '2':    self.height -= STEP_H
        elif key == 'n':    self.freq = max(1.0, self.freq - 0.1)
        elif key == 'm':    self.freq = min(2.0, self.freq + 0.1)
        elif key == '3':    self.roll     -= np.deg2rad(10)
        elif key == '4':    self.roll     += np.deg2rad(10)
        elif key == '5':    self.pitch    -= np.deg2rad(10)
        elif key == '6':    self.pitch    += np.deg2rad(10)
        elif key == '7':    self.body_yaw -= np.deg2rad(10)
        elif key == '8':    self.body_yaw += np.deg2rad(10)

        after = (self.height, self.freq, self.roll, self.pitch,
                 self.body_yaw, self.policy_on)
        if after != before:
            self._dirty = True

    def print_status(self, vx: float, vy: float, vyaw: float, force: bool = False):
        if not (self._dirty or force):
            return
        self._dirty = False
        status = "ON  ← walking" if self.policy_on else "OFF ← press ] to activate"
        print("\033[2J\033[H", end="", flush=True)
        print("=" * 56)
        print("  G1 nvidia-wbc  [GEAR WBC — DDS cmd_vel]")
        print("=" * 56)
        print(f"  Policy        : {status}")
        print(f"  vx  (cmd_vel) : {vx:+.3f} m/s    (max ±{MAX_VX})")
        print(f"  vy  (cmd_vel) : {vy:+.3f} m/s    (max ±{MAX_VY})")
        print(f"  yaw (cmd_vel) : {vyaw:+.3f} rad/s  (max ±{MAX_VYAW})")
        print(f"  Z / SPACE     : emergency stop (zero velocity override)")
        print(f"  height  (1/2) : {self.height:.3f} m")
        print(f"  freq    (N/M) : {self.freq:.1f} Hz")
        print(f"  roll    (3/4) : {np.rad2deg(self.roll):+.1f}°")
        print(f"  pitch   (5/6) : {np.rad2deg(self.pitch):+.1f}°")
        print(f"  yaw     (7/8) : {np.rad2deg(self.body_yaw):+.1f}°")
        print(f"  ]             : activate policy")
        print(f"  O             : deactivate policy")
        print(f"  ESC           : quit")
        print("=" * 56, flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# DDS setup
# ──────────────────────────────────────────────────────────────────────────────
ChannelFactoryInitialize(1, DDS_NETWORK)

# ── Incoming: robot state ────────────────────────────────────────────────────
_low_state: LowState_ | None = None
_new_state  = False
_state_lock = threading.Lock()

def _low_state_handler(msg: LowState_):
    global _low_state, _new_state
    with _state_lock:
        _low_state = msg
        _new_state = True

_state_sub = ChannelSubscriber("rt/lowstate", LowState_)
_state_sub.Init(_low_state_handler, 1)

# ── Incoming: velocity command ───────────────────────────────────────────────
_cmd_vel     = np.zeros(3, dtype=np.float64)   # [vx, vy, vyaw]
_cmd_lock    = threading.Lock()
_estop       = False   # emergency stop flag (keyboard z/space)
_estop_lock  = threading.Lock()

def _cmd_vel_handler(msg: Twist_):
    global _cmd_vel
    with _estop_lock:
        if _estop:
            return   # ignore incoming velocity during e-stop
    with _cmd_lock:
        _cmd_vel[0] = float(np.clip(msg.linear.x,  -MAX_VX,   MAX_VX))
        _cmd_vel[1] = float(np.clip(msg.linear.y,  -MAX_VY,   MAX_VY))
        _cmd_vel[2] = float(np.clip(msg.angular.z, -MAX_VYAW, MAX_VYAW))

_cmd_sub = ChannelSubscriber("rt/cmd_vel", Twist_)
_cmd_sub.Init(_cmd_vel_handler, 1)

# ── Outgoing: motor commands ─────────────────────────────────────────────────
_pub     = ChannelPublisher("rt/lowcmd", LowCmd_)
_pub.Init()
_low_cmd = LowCmd_default()
_crc     = CRC()

# One-time LowCmd init
_low_cmd.level_flag   = 0xFF
_low_cmd.mode_machine = MODE_MACHINE
_low_cmd.mode_pr      = MODE_PR
_low_cmd.gpio         = 0
for _i in range(NUM_MOTORS):
    _low_cmd.motor_cmd[_i].mode = MODE_NORMAL
    _low_cmd.motor_cmd[_i].q    = POS_STOP_F
    _low_cmd.motor_cmd[_i].dq   = VEL_STOP_F
    _low_cmd.motor_cmd[_i].kp   = 0.0
    _low_cmd.motor_cmd[_i].kd   = 0.0
    _low_cmd.motor_cmd[_i].tau  = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Robot model and policy
# ──────────────────────────────────────────────────────────────────────────────
print("Loading robot model …")
robot = instantiate_g1_robot_model()
lower_body_idx = robot.get_joint_group_indices("lower_body")   # 15 joints

print("Loading GEAR WBC policy …")
policy = G1GearWbcPolicy(robot_model=robot)
policy.use_teleop_policy_cmd = True

ts = TeleopState(height_init=policy.height_cmd, freq_init=policy.freq_cmd)

# Wait for first LowState message
print("Waiting for LowState …")
while True:
    with _state_lock:
        if _low_state is not None:
            break
    time.sleep(0.01)

print("Ready.  Press ] to activate policy.  Velocity comes from rt/cmd_vel.\n")
with _cmd_lock:
    ts.print_status(vx=_cmd_vel[0], vy=_cmd_vel[1], vyaw=_cmd_vel[2], force=True)

kb = KeyboardReader()


# ──────────────────────────────────────────────────────────────────────────────
# Control loop  (50 Hz)
# ──────────────────────────────────────────────────────────────────────────────
_dt          = 1.0 / CONTROL_HZ
_step        = 0
_print_every = CONTROL_HZ   # refresh display every ~1 s

try:
    while not ts.quit:
        t0 = time.monotonic()

        # ── 1. Read keyboard and update teleop state ──────────────────────────
        key = kb.get_key()
        if key:
            # Handle emergency stop here (clears _cmd_vel and sets e-stop flag)
            if key in (' ', 'z'):
                with _estop_lock:
                    _estop = True
                with _cmd_lock:
                    _cmd_vel[:] = 0.0
                ts._dirty = True
            elif key in ('\x1b', '\x03'):
                ts.quit = True
            else:
                # Clear e-stop on any non-stop key that isn't quit
                if key not in ('\x1b', '\x03'):
                    with _estop_lock:
                        _estop = False
                ts.apply_key(key)
            with _cmd_lock:
                ts.print_status(vx=_cmd_vel[0], vy=_cmd_vel[1], vyaw=_cmd_vel[2])

        # ── 2. Push all commands into the policy ──────────────────────────────
        with _cmd_lock:
            vx, vy, vyaw = _cmd_vel[0], _cmd_vel[1], _cmd_vel[2]

        policy.use_policy_action = ts.policy_on
        policy.cmd[0]    = vx
        policy.cmd[1]    = vy
        policy.cmd[2]    = vyaw
        policy.height_cmd = ts.height
        policy.freq_cmd   = ts.freq
        policy.roll_cmd   = ts.roll
        policy.pitch_cmd  = ts.pitch
        policy.yaw_cmd    = ts.body_yaw

        # ── 3. Policy inference on every new LowState ─────────────────────────
        with _state_lock:
            has_new  = _new_state
            if has_new:
                low_state   = _low_state
                _new_state  = False

        if has_new:
            body_motor_q  = np.array(
                [low_state.motor_state[i].q  for i in range(NUM_MOTORS)],
                dtype=np.float64,
            )
            body_motor_dq = np.array(
                [low_state.motor_state[i].dq for i in range(NUM_MOTORS)],
                dtype=np.float64,
            )

            whole_q  = robot.get_configuration_from_actuated_joints(
                body_actuated_joint_values=body_motor_q,
            )
            whole_dq = robot.get_configuration_from_actuated_joints(
                body_actuated_joint_values=body_motor_dq,
            )

            q_imu  = low_state.imu_state.quaternion   # [w, x, y, z]
            gyro   = low_state.imu_state.gyroscope    # [wx, wy, wz]

            floating_base_pose      = np.zeros(7, dtype=np.float64)
            floating_base_pose[3:7] = q_imu

            floating_base_vel       = np.zeros(6, dtype=np.float64)
            floating_base_vel[3:6]  = gyro

            observation = {
                "q":                  whole_q,
                "dq":                 whole_dq,
                "floating_base_pose": floating_base_pose,
                "floating_base_vel":  floating_base_vel,
            }

            policy.set_observation(observation)
            action_dict = policy.get_action()
            q_des, _dq_des, _tau_des = action_dict["body_action"]

            # Merge lower-body targets; keep upper-body at measured position
            cmd_full_q = whole_q.copy()
            for local_i, full_qi in enumerate(lower_body_idx):
                cmd_full_q[full_qi] = q_des[local_i]

            cmd_motor_q = robot.get_body_actuated_joints(cmd_full_q)

            # Send PD command to all 29 motors
            for motor_i in range(NUM_MOTORS):
                _low_cmd.motor_cmd[motor_i].q   = float(cmd_motor_q[motor_i])
                _low_cmd.motor_cmd[motor_i].dq  = 0.0
                _low_cmd.motor_cmd[motor_i].tau = 0.0
                _low_cmd.motor_cmd[motor_i].kp  = float(MOTOR_KP[motor_i])
                _low_cmd.motor_cmd[motor_i].kd  = float(MOTOR_KD[motor_i])

            _low_cmd.crc = _crc.Crc(_low_cmd)
            _pub.Write(_low_cmd)

        # ── 4. Periodic status refresh even without a key press ───────────────
        if _step % _print_every == 0:
            with _cmd_lock:
                ts.print_status(vx=_cmd_vel[0], vy=_cmd_vel[1], vyaw=_cmd_vel[2], force=True)
        _step += 1

        # ── 5. Sleep to maintain 50 Hz ─────────────────────────────────────────
        elapsed = time.monotonic() - t0
        if elapsed < _dt:
            time.sleep(_dt - elapsed)

except KeyboardInterrupt:
    pass
finally:
    kb.stop()
    print("\nShutdown.  Robot holding last commanded position.")
