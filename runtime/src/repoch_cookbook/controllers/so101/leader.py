"""
SO101 Leader — teleop controller arm.

Uses the high-level Controller API: reads motor positions from the leader
arm and sends them as action commands over P2P. No recording — that's the
follower's (Robot's) responsibility.

Usage:
    repoch-so101-leader --port /dev/ttyUSB0 --id my_leader
"""

import argparse
import logging
import time
from dataclasses import dataclass
from threading import Event, Thread

from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig
from repoch_client import Repoch

from repoch_cookbook.utils import run_until_stopped, serial_gone, setup_logging

logger = logging.getLogger(__name__)

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SERIES_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]


@dataclass
class SO101LeaderConfig:
    port: str
    robot_id: str = "so101_leader"
    controller_name: str = "so101_leader"
    stream_hz: float = 50.0


class SO101Leader:
    """
    SO101 leader arm controller. Uses lerobot's SOLeader for motor control
    and calibration; sends action commands over P2P via Repoch's Controller API.
    """

    def __init__(self, config: SO101LeaderConfig):
        self.config = config

        # Lerobot teleoperator — handles motor bus, calibration, torque-off
        self.teleop = SOLeader(
            SOLeaderTeleopConfig(
                id=config.robot_id,
                port=config.port,
            )
        )

        # Repoch Controller — P2P only, no recording
        self._repoch = Repoch()
        self.controller = self._repoch.device(config.controller_name)

        # Output: action commands sent over P2P
        self._actions = self.controller.output.time_series(
            "actions",
            series=SERIES_NAMES,
        )

        self._thread: Thread | None = None
        self._stop_event = Event()

    def _read_loop(self) -> None:
        """Background loop: read motor positions, send as actions."""
        loop_period = 1.0 / self.config.stream_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                action = self.teleop.get_action()
            except Exception as e:
                logger.warning(f"Error reading motors: {e}")
                self._actions.source_failed(gone=serial_gone(e))
            else:
                try:
                    self._actions.send(action)
                except Exception as e:
                    logger.warning(f"Error sending actions: {e}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Start background threads and return immediately."""
        self.teleop.connect()
        logger.info("Teleoperator connected")

        self._stop_event.clear()
        self._thread = Thread(target=self._read_loop, daemon=True, name="so101_leader_read")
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
        self.teleop.disconnect()
        logger.info("Leader shut down")


def main():
    parser = argparse.ArgumentParser(description="SO101 Leader — Teleop Controller")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyUSB0)")
    parser.add_argument("--id", required=True, help="Robot ID for lerobot calibration")
    parser.add_argument("--name", default="so101_leader", help="Controller name (P2P namespace)")
    parser.add_argument("--hz", type=float, default=50.0, help="Streaming frequency in Hz")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = SO101LeaderConfig(
        port=args.port,
        robot_id=args.id,
        controller_name=args.name,
        stream_hz=args.hz,
    )

    SO101Leader(config).run()


if __name__ == "__main__":
    main()
