"""
WidowX AI Leader — teleop controller arm.

Uses the high-level Controller API: reads motor positions from the leader
arm and sends them as action commands over P2P. No recording — that's the
follower's (Robot's) responsibility.

Supports single-arm and bimanual setups via the arm_id parameter.

Usage:
    repoch-wxai-leader --ip 192.168.1.101
    repoch-wxai-leader --ip 192.168.1.101 --arm-id left --name wxai_leader
"""

import argparse
import logging
import time
from dataclasses import dataclass
from threading import Event, Thread

from repoch_client import Repoch

from repoch_cookbook.drivers.trossen import SERIES_NAMES, TrossenConfig, TrossenDriver
from repoch_cookbook.utils import run_until_stopped, setup_logging

logger = logging.getLogger(__name__)


@dataclass
class WxaiLeaderConfig:
    ip: str
    controller_name: str = "wxai_leader"
    arm_id: str | None = None
    stream_hz: float = 50.0


class WxaiLeader:
    """
    WidowX AI leader arm controller. Uses the trossen_arm SDK for motor
    control (gravity compensation mode); sends action commands over P2P
    via Repoch's Controller API.
    """

    def __init__(self, config: WxaiLeaderConfig):
        self.config = config
        prefix = f"{config.arm_id}_" if config.arm_id else ""

        # Driver in leader mode (external_effort / gravity compensation)
        self.driver = TrossenDriver(
            TrossenConfig(ip=config.ip),
            mode="leader",
        )

        # Repoch Controller — P2P only, no recording
        node_name = config.controller_name
        self._repoch = Repoch()
        self.controller = self._repoch.device(node_name)

        # Output: action commands sent over P2P
        self._actions = self.controller.output.time_series(
            f"{prefix}actions",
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
                action = self.driver.get_positions()
            except Exception as e:
                logger.warning(f"Error reading motors: {e}")
                self._actions.source_failed()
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
        self.driver.connect()
        logger.info(f"Leader connected at {self.config.ip}")

        self._stop_event.clear()
        self._thread = Thread(target=self._read_loop, daemon=True, name="wxai_leader_read")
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
        self.driver.disconnect()
        logger.info("Leader shut down")


def main():
    parser = argparse.ArgumentParser(description="WidowX AI Leader — Teleop Controller")
    parser.add_argument("--ip", required=True, help="Arm IP address")
    parser.add_argument("--name", default="wxai_leader", help="Controller name (P2P namespace)")
    parser.add_argument("--arm-id", default=None, help="Arm ID for bimanual: 'left' or 'right'")
    parser.add_argument("--hz", type=float, default=50.0, help="Streaming frequency")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = WxaiLeaderConfig(
        ip=args.ip,
        controller_name=args.name,
        arm_id=args.arm_id,
        stream_hz=args.hz,
    )

    WxaiLeader(config).run()


if __name__ == "__main__":
    main()
