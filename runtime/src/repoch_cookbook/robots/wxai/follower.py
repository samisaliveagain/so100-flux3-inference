"""
WidowX AI Follower — the physical robot arm.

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
    repoch-wxai-follower --ip 192.168.1.100
    repoch-wxai-follower --ip 192.168.1.100 --arm-id left --robot-name wxai
"""

import argparse
import logging
import time
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

from repoch_client import Repoch

from repoch_cookbook.cameras import CameraConfig, SimpleCamera
from repoch_cookbook.drivers.trossen import (
    SERIES_NAMES,
    PIDGains,
    TrossenConfig,
    TrossenDriver,
)
from repoch_cookbook.utils import parse_cameras, run_until_stopped, setup_logging

logger = logging.getLogger(__name__)


@dataclass
class WxaiFollowerConfig:
    ip: str
    robot_name: str = "wxai"
    arm_id: str | None = None
    stream_hz: float = 50.0
    max_relative_target: float | None = None
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    shared_cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # Motor tuning (passed through to TrossenConfig)
    min_time_to_move: float = 0.1
    arm_position_pid: PIDGains = field(default_factory=PIDGains)
    arm_velocity_pid: PIDGains = field(default_factory=PIDGains)
    gripper_position_pid: PIDGains = field(default_factory=PIDGains)
    gripper_velocity_pid: PIDGains = field(default_factory=PIDGains)
    arm_velocity_max: float | None = None
    gripper_velocity_max: float | None = None
    arm_effort_max: float | None = None
    gripper_effort_max: float | None = None


class WxaiFollower:
    """
    WidowX AI follower arm. Uses the trossen_arm SDK for motor control;
    uses Repoch's Robot API for streaming and P2P.
    """

    def __init__(self, config: WxaiFollowerConfig):
        self.config = config
        prefix = f"{config.arm_id}_" if config.arm_id else ""

        # Driver
        self.driver = TrossenDriver(
            TrossenConfig(
                ip=config.ip,
                min_time_to_move=config.min_time_to_move,
                arm_position_pid=config.arm_position_pid,
                arm_velocity_pid=config.arm_velocity_pid,
                gripper_position_pid=config.gripper_position_pid,
                gripper_velocity_pid=config.gripper_velocity_pid,
                arm_velocity_max=config.arm_velocity_max,
                gripper_velocity_max=config.gripper_velocity_max,
                arm_effort_max=config.arm_effort_max,
                gripper_effort_max=config.gripper_effort_max,
            ),
            mode="follower",
        )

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
        self._driver_lock = Lock()
        self._last_positions: dict[str, float] | None = None

    def _on_action(self, ctx) -> None:
        """Receive action command over P2P, execute on motors."""
        try:
            goal = dict(ctx.data)

            # Safety: clamp relative position change
            if self.config.max_relative_target is not None and self._last_positions is not None:
                max_delta = self.config.max_relative_target
                for key in goal:
                    current = self._last_positions.get(key, goal[key])
                    diff = goal[key] - current
                    diff = max(min(diff, max_delta), -max_delta)
                    goal[key] = current + diff

            with self._driver_lock:
                self.driver.set_positions(goal)
                actual = self.driver.get_positions()

            self._last_positions = actual
        except Exception as e:
            logger.warning(f"Error processing action: {e}")

    def _observations_loop(self) -> None:
        """Background loop: read motor state, stream observations."""
        loop_period = 1.0 / self.config.stream_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                with self._driver_lock:
                    obs_dict = self.driver.get_positions()
            except Exception as e:
                logger.warning(f"Error reading observations: {e}")
                self._joint_positions.source_failed()
            else:
                self._last_positions = obs_dict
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
        self.driver.connect()
        logger.info(f"Driver connected at {self.config.ip}")

        # Initialise last positions for safety clipping
        self._last_positions = self.driver.get_positions()

        for name, cam in self._cameras.items():
            cam.connect()
            logger.info(f"Camera '{name}' connected")

        self._stop_event.clear()
        self._obs_thread = Thread(
            target=self._observations_loop,
            daemon=True,
            name="wxai_follower_obs",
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
        self.driver.disconnect()
        logger.info("Follower shut down")


def main():
    parser = argparse.ArgumentParser(description="WidowX AI Follower")
    parser.add_argument("--ip", required=True, help="Arm IP address")
    parser.add_argument("--robot-name", default="wxai", help="Robot name (P2P namespace)")
    parser.add_argument("--arm-id", default=None, help="Arm ID for bimanual: 'left' or 'right'")
    parser.add_argument("--hz", type=float, default=50.0, help="Observation streaming frequency")
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=None,
        help="Max position delta per step (radians) for safety",
    )
    parser.add_argument(
        "--min-time-to-move",
        type=float,
        default=0.1,
        help="Goal time for position commands (seconds)",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="{}",
        help='Camera config JSON, e.g. \'{"wrist": {"index_or_path": 0}}\'',
    )
    parser.add_argument(
        "--shared-cameras",
        type=str,
        default="{}",
        help="Shared camera config JSON (no arm prefix in stream names)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = WxaiFollowerConfig(
        ip=args.ip,
        robot_name=args.robot_name,
        arm_id=args.arm_id,
        stream_hz=args.hz,
        max_relative_target=args.max_relative_target,
        min_time_to_move=args.min_time_to_move,
        cameras=parse_cameras(args.cameras),
        shared_cameras=parse_cameras(args.shared_cameras),
    )

    WxaiFollower(config).run()


if __name__ == "__main__":
    main()
