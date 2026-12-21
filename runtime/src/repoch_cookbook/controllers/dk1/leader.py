"""
DK1 Leader — teleop controller arm.

Uses the high-level Controller API: reads Dynamixel motor positions from
the leader arm and sends them as action commands over P2P. No recording —
that's the follower's (Robot's) responsibility.

Supports single-arm and bimanual setups via the arm_id parameter:
  - arm_id=None: channel is "actions"
  - arm_id="left": channel is "left_actions"

Usage:
    repoch-dk1-leader --port /dev/ttyACM0
    repoch-dk1-leader --port /dev/ttyACM0 --arm-id left --name dk1_leader
"""

import argparse
import logging
import time
from dataclasses import dataclass
from threading import Event, Thread

import numpy as np
from repoch_client import Repoch

from repoch_cookbook.drivers.dynamixel_bus import (
    OPERATING_MODE_CURRENT_POSITION,
    DynamixelBus,
    DynamixelMotor,
)
from repoch_cookbook.utils import run_until_stopped, serial_gone, setup_logging

logger = logging.getLogger(__name__)

MOTOR_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]
SERIES_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]


@dataclass
class DK1LeaderConfig:
    port: str
    controller_name: str = "dk1_leader"
    arm_id: str | None = None
    stream_hz: float = 50.0
    gripper_open_pos: int = 2280
    gripper_closed_pos: int = 1670
    baudrate: int = 1_000_000


class DK1Leader:
    """
    DK1 leader arm controller. Uses Dynamixel motors for position reading;
    sends action commands over P2P via Repoch's Controller API.
    """

    def __init__(self, config: DK1LeaderConfig):
        self.config = config
        prefix = f"{config.arm_id}_" if config.arm_id else ""

        # Dynamixel motors (7x XL330-M077)
        motors = [DynamixelMotor(name=name, motor_id=i + 1) for i, name in enumerate(MOTOR_NAMES)]
        self.bus = DynamixelBus(
            port=config.port,
            motors=motors,
            baudrate=config.baudrate,
        )

        # Repoch Controller — P2P only, no recording
        self._repoch = Repoch()
        self.controller = self._repoch.device(config.controller_name)

        # Output: action commands sent over P2P
        # Joints in radians, the gripper 0 (open) to 1 (closed): _normalise_positions.
        units = {name: "1" if name == "gripper.pos" else "rad" for name in SERIES_NAMES}
        self._actions = self.controller.output.time_series(
            f"{prefix}actions",
            series=SERIES_NAMES,
            units=units,
        )

        self._thread: Thread | None = None
        self._stop_event = Event()

    def _configure_motors(self) -> None:
        """Configure motors for passive teleoperation (torque off for free movement)."""
        self.bus.disable_torque()

        # Configure gripper for current-position mode (allows reading + light resistance)
        self.bus.write("gripper", "Operating_Mode", OPERATING_MODE_CURRENT_POSITION)
        self.bus.write("gripper", "Current_Limit", 100)
        self.bus.enable_torque("gripper")
        self.bus.write("gripper", "Goal_Position", self.config.gripper_open_pos)

    def _normalise_positions(self, raw: dict[str, int]) -> dict[str, float]:
        """Convert raw motor values to normalised positions.

        Joints: raw [0-4096] -> radians [-pi, pi]
        Gripper: raw -> [0, 1] where 1 = closed, 0 = open
        """
        action = {}
        for name, val in raw.items():
            if name == "gripper":
                gripper_range = self.config.gripper_open_pos - self.config.gripper_closed_pos
                action[f"{name}.pos"] = 1.0 - (val - self.config.gripper_closed_pos) / gripper_range
            else:
                action[f"{name}.pos"] = val / 4096.0 * 2.0 * np.pi - np.pi
        return action

    def _read_loop(self) -> None:
        """Background loop: read motor positions, send as actions."""
        loop_period = 1.0 / self.config.stream_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                raw_positions = self.bus.sync_read_positions()
            except Exception as e:
                logger.warning(f"Error reading motors: {e}")
                self._actions.source_failed(gone=serial_gone(e))
            else:
                try:
                    self._actions.send(self._normalise_positions(raw_positions))
                except Exception as e:
                    logger.warning(f"Error sending actions: {e}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Start background threads and return immediately."""
        self.bus.connect()
        self._configure_motors()
        logger.info("Motors connected and configured")

        self._stop_event.clear()
        self._thread = Thread(target=self._read_loop, daemon=True, name="dk1_leader_read")
        self._thread.start()
        logger.info(f"Sending actions at {self.config.stream_hz} Hz")

    def run(self) -> None:
        """Start and block until interrupted. Convenience for CLI use."""
        run_until_stopped(self, stop_event=self._stop_event)

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down leader...")
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.controller.close()
        self.bus.disconnect()
        logger.info("Leader shut down")


def main():
    parser = argparse.ArgumentParser(description="DK1 Leader — Teleop Controller")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyACM0)")
    parser.add_argument("--name", default="dk1_leader", help="Controller name (P2P namespace)")
    parser.add_argument("--arm-id", default=None, help="Arm ID for bimanual: 'left' or 'right'")
    parser.add_argument("--hz", type=float, default=50.0, help="Streaming frequency in Hz")
    parser.add_argument("--baudrate", type=int, default=1_000_000, help="Dynamixel baudrate")
    parser.add_argument(
        "--gripper-open", type=int, default=2280, help="Gripper open position (raw)"
    )
    parser.add_argument(
        "--gripper-closed", type=int, default=1670, help="Gripper closed position (raw)"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = DK1LeaderConfig(
        port=args.port,
        controller_name=args.name,
        arm_id=args.arm_id,
        stream_hz=args.hz,
        baudrate=args.baudrate,
        gripper_open_pos=args.gripper_open,
        gripper_closed_pos=args.gripper_closed,
    )

    DK1Leader(config).run()


if __name__ == "__main__":
    main()
