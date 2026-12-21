"""
SO101 Follower — the physical robot arm.

Uses the high-level Robot API: outputs stream joint positions and camera
frames to the platform (for visualisation and recording), inputs receive
action commands over P2P (from a leader or inference node) and log them
to the platform automatically.

P2P channels on the robot's device, all over the six ``<joint>.pos`` series:

    actions          input, time series    one goal, sent to the motors as it arrives
    action_chunk     input, action chunk   a policy's plan, played on this arm's clock
    joint_positions  output, time series   the measured positions
    issued_actions   output, time series   the goal in force at each of those readings, once
                                           there is one: what the motors were told, after
                                           any limits. Policies with command history read it
    camera_<name>    output, image         one per ``--cameras`` entry

A chunk's targets are kept to calibrated travel and to ``--max-step`` from the measured
position; ``--limit-actions`` holds ``actions`` to the same. While a chunk plays it drives
the arm and ``actions`` are ignored. With no chunk to play, or once the policy is gone or
unwired, the arm holds its last goal.

Usage:
    repoch-so101-follower --port /dev/ttyUSB1 --id my_follower
"""

import argparse
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
from repoch_client import Repoch

from repoch_cookbook.cameras import CameraConfig, SimpleCamera
from repoch_cookbook.diagnostics import DiagnosticTrace
from repoch_cookbook.robots.chunk_player import CHUNK_STARTS, ChunkPlayer, monotonic_time_us
from repoch_cookbook.robots.joint_limits import JointLimits
from repoch_cookbook.utils import (
    FaultLog,
    parse_cameras,
    run_until_stopped,
    serial_gone,
    setup_logging,
)

logger = logging.getLogger(__name__)

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SERIES_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]

DEFAULT_MAX_STEP = 2.0
# How old an observation may be when the chunk computed from it arrives, for chunks that
# start on arrival; the others expire by themselves.
DEFAULT_MAX_CHUNK_AGE_S = 5.0
# ``actions`` drive the arm again once no chunk has for this long.
CHUNK_HANDBACK_S = 0.5


def calibrated_travel(bus) -> dict[str, tuple[float, float]]:
    """Each joint's calibrated range in the units ``bus`` reads and writes, by series name."""
    travel = {}
    for name, motor in bus.motors.items():
        calibration = bus.calibration[name]
        ends = [
            bus._normalize({motor.id: ticks})[motor.id]
            for ticks in (calibration.range_min, calibration.range_max)
        ]
        travel[f"{name}.pos"] = (min(ends), max(ends))
    return travel


def _now_us() -> int:
    return time.time_ns() // 1000


@dataclass
class SO101FollowerConfig:
    port: str
    robot_id: str = "so101_follower"
    robot_name: str = "so101"
    stream_hz: float = 50.0
    disable_torque_on_disconnect: bool = True
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # When a chunk's first step is due, and the oldest observation one may come from; see
    # ``ChunkPlayer``. None takes DEFAULT_MAX_CHUNK_AGE_S for ``arrival``, else no maximum.
    chunk_start: str = "observation"
    max_chunk_age_s: float | None = None
    # How far past the measured position a goal may be (degrees; percent for the gripper).
    max_step: float = DEFAULT_MAX_STEP
    limit_actions: bool = False
    diagnostic_dir: str | None = None


class SO101Follower:
    """
    SO101 follower arm. Uses lerobot's SOFollower for motor control and
    calibration; uses Repoch's Robot API for streaming and P2P.
    """

    def __init__(self, config: SO101FollowerConfig):
        self.config = config
        max_age_s = config.max_chunk_age_s
        if max_age_s is None and config.chunk_start == "arrival":
            max_age_s = DEFAULT_MAX_CHUNK_AGE_S
        self._player = ChunkPlayer(
            SERIES_NAMES, start=config.chunk_start, max_age_s=max_age_s,
            monotonic_us=lambda: monotonic_time_us(time),
        )
        self._limits = JointLimits({}, config.max_step)  # travel is known once connected
        self._diagnostics = (DiagnosticTrace(config.diagnostic_dir, "follower", dict(config=config))
                             if config.diagnostic_dir else None)
        self._diagnostic_started = False

        # Lerobot robot — handles motor bus, calibration, PID, cameras
        self.motor = SOFollower(
            SOFollowerRobotConfig(
                id=config.robot_id,
                port=config.port,
                disable_torque_on_disconnect=config.disable_torque_on_disconnect,
            )
        )

        # Repoch Robot — platform streaming + P2P
        self._repoch = Repoch()
        self.robot = self._repoch.device(config.robot_name)

        # Input: action commands received over P2P, logged to platform
        self.robot.input.time_series(
            stream_name="actions",
            series=SERIES_NAMES,
            on_data=self._on_action,
        )

        # Input: a policy's plan, played by the observation loop
        self._chunks = self.robot.input.action_chunk(
            "action_chunk", series=SERIES_NAMES, on_data=self._on_chunk
        )

        # Output: joint positions streamed to platform + P2P
        self._joint_positions = self.robot.output.time_series(
            stream_name="joint_positions",
            series=SERIES_NAMES,
        )

        # Nothing is written before the first command, so silence is not a lost source.
        self._issued_actions = self.robot.output.time_series(
            stream_name="issued_actions",
            series=SERIES_NAMES,
            event_driven=True,
        )

        # Output: cameras
        self._cameras: dict[str, SimpleCamera] = {}
        for cam_name, cam_config in config.cameras.items():
            stream_name = cam_config.stream_name or f"camera_{cam_name}"
            self._cameras[cam_name] = SimpleCamera(
                config=cam_config,
                output_image=self.robot.output.image(
                    stream_name=stream_name,
                    width=cam_config.width,
                    height=cam_config.height,
                ),
            )

        self._obs_thread: Thread | None = None
        self._stop_event = Event()
        # Guards the bus, and the goal in force with the readings it was limited against.
        self._bus_lock = Lock()
        self._measured: dict[str, float] | None = None
        self._issued: dict[str, float] = {}
        self._chunk_played_at = float("-inf")
        self._chunk_faults = FaultLog("Chunk not played", log=logger)

    @contextmanager
    def _motor_access(self):
        """Serialize I/O and release the SDK's busy flag after a failed transaction.

        The Feetech packet handler can leave is_using set when serial I/O raises.
        Once this lock is held, no other follower transaction can own that flag.
        Keep the original error: a failed read must never authorize playback.
        """
        with self._bus_lock:
            try:
                yield
            except Exception:
                port = getattr(getattr(self.motor, "bus", None), "port_handler", None)
                if port is not None and port.is_using:
                    try:
                        port.clearPort()
                    except Exception as error:
                        logger.debug("Could not clear failed serial transaction: %s", error)
                    finally:
                        port.is_using = False
                    logger.warning("Cleared Feetech busy flag after a failed motor transaction")
                raise

    def _on_action(self, ctx) -> None:
        """Receive action command over P2P, execute on motors."""
        if time.monotonic() - self._chunk_played_at < CHUNK_HANDBACK_S:
            if self._diagnostics is not None and self._diagnostic_started:
                self._diagnostics.event("action_ignored", reason="chunk_has_control", goal=ctx.data)
            return
        try:
            with self._motor_access():
                goal = ctx.data
                if self.config.limit_actions:
                    goal = self._limits.limit(goal, self._measured or {})
                acknowledged = self.motor.send_action(goal)
                self._issued.update(acknowledged)
                if self._diagnostics is not None and self._diagnostic_started:
                    self._diagnostics.event("per_step_action_sent", received_goal=ctx.data,
                                            sent_goal=goal, acknowledged=acknowledged)
        except Exception as e:
            logger.warning(f"Error processing action: {e}")

    def _on_chunk(self, ctx) -> None:
        received_us = _now_us()
        refusal = self._player.push(ctx.data, received_us)
        if self._diagnostics is not None:
            self._diagnostic_started = True
            self._diagnostics.event("chunk_received", received_us=received_us,
                                    chunk=ctx.data, refusal=refusal)
        if refusal is not None:
            logger.warning(f"Refused chunk {ctx.data.seq}: {refusal}")

    def _play_chunk(self, measured: dict[str, float]) -> None:
        """Send the playing chunk's target for now, limited against ``measured``. A tick
        with no target, or whose send fails, leaves the arm holding its last goal."""
        if not self._chunks.source_live:
            self._player.clear()
            if self._diagnostics is not None and self._diagnostic_started:
                self._diagnostics.event("hold", reason="source_not_live", measured=measured,
                                        in_force=self._issued)
            return
        selection = {} if self._diagnostics is not None else None
        target = (self._player.target(_now_us(), self._issued or measured) if selection is None else
                  self._player.target(_now_us(), self._issued or measured, diagnostic=selection))
        if target is None:
            if self._diagnostics is not None and self._diagnostic_started:
                self._diagnostics.event("hold", reason="no_chunk_covers_tick", measured=measured,
                                        in_force=self._issued, selection=selection)
            return
        self._chunk_played_at = time.monotonic()
        try:
            with self._motor_access():
                limited = self._limits.limit(target, measured)
                send_start_ns = time.monotonic_ns() if self._diagnostics is not None else None
                acknowledged = self.motor.send_action(limited)
                self._issued.update(acknowledged)
                if self._diagnostics is not None:
                    # A second, pure range-only calculation for the log; it is never sent.
                    range_only = JointLimits(self._limits.bounds).limit(target, measured)
                    self._diagnostics.event("command_sent", selection=selection,
                                            measured=measured, incoming_target=target,
                                            range_limited=range_only, step_limited=limited,
                                            acknowledged=acknowledged, in_force=self._issued,
                                            send_start_ns=send_start_ns,
                                            send_end_ns=time.monotonic_ns())
        except Exception as e:
            if self._diagnostics is not None:
                self._diagnostics.event("command_error", selection=selection,
                                        incoming_target=target, measured=measured,
                                        error_type=type(e).__name__, reason=str(e))
            self._chunk_faults.fault(str(e))
        else:
            self._chunk_faults.clear()

    def _observations_loop(self) -> None:
        """Background loop: read motor state, stream observations, play chunks."""
        loop_period = 1.0 / self.config.stream_hz

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                with self._motor_access():
                    obs = self.motor.get_observation()
                    read_at_us = _now_us()
                    obs_dict = {k: v for k, v in obs.items() if k.endswith(".pos")}
                    self._measured = obs_dict
                    in_force = dict(self._issued)
            except Exception as e:
                self._measured = None
                if self._diagnostics is not None and self._diagnostic_started:
                    self._diagnostics.event("encoder_error", error_type=type(e).__name__, reason=str(e))
                logger.warning(f"Error reading observations: {e}")
                self._joint_positions.source_failed(gone=serial_gone(e))
            else:
                if self._diagnostics is not None and self._diagnostic_started:
                    self._diagnostics.event("encoder_read", read_at_us=read_at_us,
                                            measured=obs_dict, in_force=in_force)
                self._play_chunk(obs_dict)
                try:
                    self._joint_positions.log_ts(obs_dict, timestamp_us=read_at_us)
                    if in_force:
                        self._issued_actions.log_ts(in_force, timestamp_us=read_at_us)
                except Exception as e:
                    logger.warning(f"Error sending observations: {e}")

            elapsed = time.perf_counter() - loop_start
            sleep_time = loop_period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Start background threads and return immediately."""
        self.motor.connect()
        self._limits = JointLimits(calibrated_travel(self.motor.bus), self.config.max_step)
        if self._diagnostics is not None:
            self._diagnostics.event("motor_connected", bounds=self._limits.bounds,
                                    max_step=self._limits.max_step,
                                    loaded_calibration=self.motor.bus.calibration,
                                    note="Calibration loaded by driver; diagnostic logging does not read or write EEPROM.")
        logger.info("Motor connected")

        for name, cam in self._cameras.items():
            cam.connect()
            logger.info(f"Camera '{name}' connected")

        self._stop_event.clear()
        self._obs_thread = Thread(
            target=self._observations_loop,
            daemon=True,
            name="so101_follower_obs",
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
        self.motor.disconnect()
        if self._diagnostics is not None:
            self._diagnostics.close()
        logger.info("Follower shut down")


def main():
    parser = argparse.ArgumentParser(description="SO101 Follower — Robot Arm")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyUSB1)")
    parser.add_argument("--id", required=True, help="Robot ID for lerobot calibration")
    parser.add_argument("--robot-name", default="so101", help="Robot name (P2P namespace)")
    parser.add_argument(
        "--hz", type=float, default=50.0, help="Observation streaming frequency in Hz"
    )
    parser.add_argument("--disable-torque-on-disconnect", action="store_true")
    parser.add_argument(
        "--cameras",
        type=str,
        default="{}",
        help='Camera config JSON, e.g. \'{"wrist": {"index_or_path": 4}}\'',
    )
    parser.add_argument(
        "--chunk-start",
        choices=CHUNK_STARTS,
        default="observation",
        help="When an action chunk's first step is due: at the observation it was computed "
        "from (default), or on arrival, for a policy slower than the chunks it predicts",
    )
    parser.add_argument(
        "--max-chunk-age",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Refuse a chunk whose observation is older than this when it arrives (default: "
        f"{DEFAULT_MAX_CHUNK_AGE_S:g} with --chunk-start arrival, otherwise no maximum)",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=DEFAULT_MAX_STEP,
        help="How far past the measured position a chunk may send a joint, in degrees "
        "(percent for the gripper)",
    )
    parser.add_argument(
        "--limit-actions",
        action="store_true",
        help="Hold per-step actions to the calibrated travel and --max-step too",
    )
    parser.add_argument("--diagnostic-dir", default=None, help="Opt-in bounded local follower diagnostics")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = SO101FollowerConfig(
        port=args.port,
        robot_id=args.id,
        robot_name=args.robot_name,
        stream_hz=args.hz,
        disable_torque_on_disconnect=args.disable_torque_on_disconnect,
        cameras=parse_cameras(args.cameras),
        chunk_start=args.chunk_start,
        max_chunk_age_s=args.max_chunk_age,
        max_step=args.max_step,
        limit_actions=args.limit_actions,
        diagnostic_dir=args.diagnostic_dir,
    )

    try:
        follower = SO101Follower(config)
    except ValueError as e:
        parser.error(str(e))
    follower.run()


if __name__ == "__main__":
    main()
