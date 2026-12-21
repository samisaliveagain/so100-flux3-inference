"""
DK1 Follower — the physical robot arm.

Uses the high-level Robot API: outputs stream joint positions and camera
frames to the platform (for visualisation and recording), inputs receive
action commands over P2P (from a leader or inference node) and log them
to the platform automatically.

Supports single-arm and bimanual setups via the arm_id parameter:
  - arm_id=None: channels are "actions", "joint_positions"
  - arm_id="left": channels are "left_actions", "left_joint_positions"

For bimanual, run two instances with the same robot_name but different
arm_ids — either in the same process or distributed across machines.

Usage:
    repoch-dk1-follower --port /dev/ttyACM1
    repoch-dk1-follower --port /dev/ttyACM1 --arm-id left --robot-name dk1
"""

import argparse
import logging
import time
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

import numpy as np
import serial
from repoch_client import Repoch

from repoch_cookbook.cameras import CameraConfig, SimpleCamera
from repoch_cookbook.drivers.dm_can import (
    Control_Type,
    DM_Motor_Type,
    DM_variable,
    Motor,
    MotorControl,
)
from repoch_cookbook.utils import (
    parse_cameras,
    run_until_stopped,
    serial_gone,
    setup_logging,
)

logger = logging.getLogger(__name__)

MOTOR_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
SERIES_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]


def map_range(x: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min


class StaleReadError(RuntimeError):
    """A motor sent no status frame since the positions were last read."""


class FreshMotor(Motor):
    """A DM motor that notes each status frame it receives. Its position is its last
    reply's, or 0.0 before any, whether or not it still answers."""

    fresh = False  # a status frame arrived since the positions were last read

    def recv_data(self, q: float, dq: float, tau: float) -> None:
        super().recv_data(q, dq, tau)
        self.fresh = True


@dataclass
class DK1FollowerConfig:
    port: str
    robot_name: str = "dk1"
    arm_id: str | None = None
    stream_hz: float = 50.0
    joint_velocity_scaling: float = 0.2
    max_gripper_torque: float = 1.0  # Nm
    disable_torque_on_disconnect: bool = False
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    shared_cameras: dict[str, CameraConfig] = field(default_factory=dict)
    can_baudrate: int = 921600


class DK1Follower:
    """
    DK1 follower arm. Uses EMIT motors (DM4340 + DM4310) for position
    control; uses Repoch's Robot API for streaming and P2P.
    """

    # EMIT motor constants
    DM4310_TORQUE_CONSTANT = 0.945  # Nm/A
    EMIT_VELOCITY_SCALE = 100  # rad/s
    EMIT_CURRENT_SCALE = 1000  # A
    DM4310_SPEED = 200 / 60 * 2 * np.pi  # rad/s (200 rpm)
    DM4340_SPEED = 52.5 / 60 * 2 * np.pi  # rad/s (52.5 rpm)

    JOINT_LIMITS = {
        "joint_4": (-100 / 180 * np.pi, 100 / 180 * np.pi),
        "joint_5": (-90 / 180 * np.pi, 90 / 180 * np.pi),
    }

    GRIPPER_OPEN_POS = 0.0
    GRIPPER_CLOSED_POS = -4.7

    def __init__(self, config: DK1FollowerConfig):
        self.config = config
        prefix = f"{config.arm_id}_" if config.arm_id else ""

        # EMIT motors (3x DM4340 + 3x DM4310 joints + 1x DM4310 gripper)
        self.motors = {
            "joint_1": FreshMotor(DM_Motor_Type.DM4340, 0x01, 0x11),
            "joint_2": FreshMotor(DM_Motor_Type.DM4340, 0x02, 0x12),
            "joint_3": FreshMotor(DM_Motor_Type.DM4340, 0x03, 0x13),
            "joint_4": FreshMotor(DM_Motor_Type.DM4310, 0x04, 0x14),
            "joint_5": FreshMotor(DM_Motor_Type.DM4310, 0x05, 0x15),
            "joint_6": FreshMotor(DM_Motor_Type.DM4310, 0x06, 0x16),
            "gripper": FreshMotor(DM_Motor_Type.DM4310, 0x07, 0x17),
        }
        self.control: MotorControl | None = None
        self.serial_device: serial.Serial | None = None
        self.bus_connected = False

        # Repoch Robot — platform streaming + P2P
        # Node registry ref-counts, so multiple Robot instances with the
        # same name (bimanual left/right) share a single P2P node.
        self._repoch = Repoch()
        self.robot = self._repoch.device(config.robot_name)

        # Input: action commands received over P2P, logged to platform
        self.robot.input.time_series(
            stream_name=f"{prefix}actions",
            series=SERIES_NAMES,
            on_data=self._on_action,
        )

        # Output: joint positions streamed to platform + P2P
        self._joint_positions = self.robot.output.time_series(
            stream_name=f"{prefix}joint_positions",
            series=SERIES_NAMES,
        )

        # Output: cameras (arm-specific get the prefix, shared do not)
        self._cameras: dict[str, SimpleCamera] = {}
        for cam_name, cam_config in config.cameras.items():
            stream_name = cam_config.stream_name or f"{prefix}camera_{cam_name}"
            self._cameras[cam_name] = SimpleCamera(
                config=cam_config,
                output_image=self.robot.output.image(
                    stream_name=stream_name,
                    width=cam_config.width,
                    height=cam_config.height,
                ),
            )
        for cam_name, cam_config in config.shared_cameras.items():
            stream_name = cam_config.stream_name or f"camera_{cam_name}"
            self._cameras[f"shared_{cam_name}"] = SimpleCamera(
                config=cam_config,
                output_image=self.robot.output.image(
                    stream_name=stream_name,
                    width=cam_config.width,
                    height=cam_config.height,
                ),
            )

        self._obs_thread: Thread | None = None
        self._stop_event = Event()
        self._bus_lock = Lock()

    def _connect_motors(self) -> None:
        """Connect and configure EMIT motors via CAN bus."""
        self.serial_device = serial.Serial(self.config.port, self.config.can_baudrate, timeout=0.5)
        time.sleep(0.5)

        self.control = MotorControl(self.serial_device)
        self.bus_connected = True

        # Add and verify each motor
        for key, motor in self.motors.items():
            self.control.addMotor(motor)
            for _ in range(3):
                self.control.refresh_motor_status(motor)
                time.sleep(0.01)

            if self.control.read_motor_param(motor, DM_variable.CTRL_MODE) is not None:
                logger.info(f"{key} ({motor.MotorType.name}) connected")
                self.control.switchControlMode(motor, Control_Type.POS_VEL)
                self.control.enable(motor)
            else:
                raise ConnectionError(f"Unable to read from {key} ({motor.MotorType.name})")

        # Tune large joints (DM4340)
        for joint in ["joint_1", "joint_2", "joint_3"]:
            self.control.change_motor_param(self.motors[joint], DM_variable.ACC, 10.0)
            self.control.change_motor_param(self.motors[joint], DM_variable.DEC, -10.0)
            self.control.change_motor_param(self.motors[joint], DM_variable.KP_APR, 200)
            self.control.change_motor_param(self.motors[joint], DM_variable.KI_APR, 10)

        # Gripper tuning
        self.control.change_motor_param(self.motors["gripper"], DM_variable.KP_APR, 100)

        # Gripper zeroing: open until torque limit, then set zero
        self.control.switchControlMode(self.motors["gripper"], Control_Type.VEL)
        self.control.control_Vel(self.motors["gripper"], 10.0)
        while True:
            self.control.refresh_motor_status(self.motors["gripper"])
            tau = self.motors["gripper"].getTorque()
            if tau > 1.2:
                self.control.control_Vel(self.motors["gripper"], 0.0)
                self.control.disable(self.motors["gripper"])
                self.control.set_zero_position(self.motors["gripper"])
                time.sleep(0.2)
                self.control.enable(self.motors["gripper"])
                break
            time.sleep(0.01)
        self.control.switchControlMode(self.motors["gripper"], Control_Type.Torque_Pos)

        logger.info("All motors configured")

    def _read_positions(self) -> dict[str, float]:
        """Read current motor positions as a normalised dict.

        A reply can arrive after the request's own receive, so a motor counts as read
        when any status frame from it arrived since the last read. Raises
        StaleReadError naming the motors that sent none: their cached positions are
        never returned.
        """
        for motor in self.motors.values():
            self.control.refresh_motor_status(motor)
        stale = [key for key, motor in self.motors.items() if not motor.fresh]
        for motor in self.motors.values():
            motor.fresh = False
        if stale:
            raise StaleReadError(f"no status frame from {', '.join(stale)}")
        positions = {key: motor.getPosition() for key, motor in self.motors.items()}
        positions["gripper"] = map_range(
            positions["gripper"], self.GRIPPER_OPEN_POS, self.GRIPPER_CLOSED_POS, 0.0, 1.0
        )
        return {f"{key}.pos": float(position) for key, position in positions.items()}

    def _on_action(self, ctx) -> None:
        """Receive action command over P2P, execute on motors."""
        try:
            goal_pos = {
                key.removesuffix(".pos"): val
                for key, val in ctx.data.items()
                if key.endswith(".pos")
            }

            with self._bus_lock:
                for key, motor in self.motors.items():
                    if key not in goal_pos:
                        continue

                    if key == "gripper":
                        self.control.refresh_motor_status(motor)
                        gripper_goal = map_range(
                            goal_pos[key],
                            0.0,
                            1.0,
                            self.GRIPPER_OPEN_POS,
                            self.GRIPPER_CLOSED_POS,
                        )
                        self.control.control_pos_force(
                            motor,
                            gripper_goal,
                            self.DM4310_SPEED * self.EMIT_VELOCITY_SCALE,
                            i_des=self.config.max_gripper_torque
                            / self.DM4310_TORQUE_CONSTANT
                            * self.EMIT_CURRENT_SCALE,
                        )
                    else:
                        pos = goal_pos[key]
                        if key in self.JOINT_LIMITS:
                            pos = np.clip(pos, self.JOINT_LIMITS[key][0], self.JOINT_LIMITS[key][1])

                        speed = self.config.joint_velocity_scaling * self.DM4340_SPEED
                        self.control.control_Pos_Vel(motor, pos, speed)

        except Exception as e:
            logger.warning(f"Error processing action: {e}")

    def _observations_loop(self) -> None:
        """Background loop: read motor state, stream observations."""
        loop_period = 1.0 / self.config.stream_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                with self._bus_lock:
                    obs_dict = self._read_positions()
            except Exception as e:
                if serial_gone(e):
                    # Its port is dead even if the adapter comes back; stopping lets run()
                    # shut down.
                    logger.error(
                        f"Stopping: the CAN adapter on {self.config.port} stopped working "
                        f"({e}). Start the follower again once the adapter is back."
                    )
                    self._joint_positions.source_failed(gone=True)
                    self._stop_event.set()
                    break
                logger.warning(f"Error reading observations: {e}")
                self._joint_positions.source_failed()
            else:
                try:
                    self._joint_positions.log_ts(obs_dict)
                except Exception as e:
                    logger.warning(f"Error sending observations: {e}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Start background threads and return immediately."""
        self._connect_motors()

        for name, cam in self._cameras.items():
            cam.connect()
            logger.info(f"Camera '{name}' connected")

        self._stop_event.clear()
        self._obs_thread = Thread(
            target=self._observations_loop,
            daemon=True,
            name="dk1_follower_obs",
        )
        self._obs_thread.start()
        logger.info(f"Streaming observations at {self.config.stream_hz} Hz")

    def run(self) -> None:
        """Start and block until interrupted. Convenience for CLI use."""
        run_until_stopped(self, stop_event=self._stop_event)

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down follower...")
        self._stop_event.set()

        if self._obs_thread is not None and self._obs_thread.is_alive():
            self._obs_thread.join(timeout=2.0)

        for cam in self._cameras.values():
            cam.disconnect()

        self.robot.close()

        # Disconnect motors: a gone adapter fails the torque writes, never the close.
        if self.bus_connected:
            if self.config.disable_torque_on_disconnect:
                try:
                    for motor in self.motors.values():
                        self.control.disable(motor)
                except Exception as e:
                    logger.warning(f"Could not disable torque: {e}")
            if self.serial_device is not None:
                self.serial_device.close()
            self.bus_connected = False

        logger.info("Follower shut down")


def main():
    parser = argparse.ArgumentParser(description="DK1 Follower")
    parser.add_argument("--port", required=True, help="Serial port for CAN bus (e.g. /dev/ttyACM1)")
    parser.add_argument("--robot-name", default="dk1", help="Robot name (P2P namespace)")
    parser.add_argument("--arm-id", default=None, help="Arm ID for bimanual: 'left' or 'right'")
    parser.add_argument("--hz", type=float, default=50.0, help="Observation streaming frequency")
    parser.add_argument(
        "--velocity-scaling", type=float, default=0.2, help="Joint velocity scaling (0-1)"
    )
    parser.add_argument(
        "--max-gripper-torque", type=float, default=1.0, help="Max gripper torque in Nm"
    )
    parser.add_argument("--disable-torque-on-disconnect", action="store_true")
    parser.add_argument(
        "--cameras",
        type=str,
        default="{}",
        help='Camera config JSON, e.g. \'{"wrist": {"index_or_path": 4}}\'',
    )
    parser.add_argument(
        "--shared-cameras",
        type=str,
        default="{}",
        help="Shared camera config JSON (no arm prefix in stream names)",
    )
    parser.add_argument("--can-baudrate", type=int, default=921600, help="CAN bus baud rate")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = DK1FollowerConfig(
        port=args.port,
        robot_name=args.robot_name,
        arm_id=args.arm_id,
        stream_hz=args.hz,
        joint_velocity_scaling=args.velocity_scaling,
        max_gripper_torque=args.max_gripper_torque,
        disable_torque_on_disconnect=args.disable_torque_on_disconnect,
        cameras=parse_cameras(args.cameras),
        shared_cameras=parse_cameras(args.shared_cameras),
        can_baudrate=args.can_baudrate,
    )

    DK1Follower(config).run()


if __name__ == "__main__":
    main()
