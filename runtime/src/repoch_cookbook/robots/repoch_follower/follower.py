"""
Repoch Follower: a six-servo follower arm, driven by the Repoch Leader or any device
that sends the same actions.

The arm itself is ``RepochFollowerArm`` (``arm.py``); this module puts it on
Repoch's P2P network.

P2P channels on the ``repoch_follower`` device:

    actions          input, time series   the six ``<joint>.pos`` goals: joints in degrees,
                                          gripper 0 (closed) to 100 (open)
    joint_positions  output, time series  the same six values, read from the servos
    camera_<name>    output, image        one per ``--cameras`` entry

A goal beyond a joint's calibrated travel is clamped to it. If the bus adapter stops
working, for example because it is unplugged, the follower logs an error and shuts down.

Usage:
    repoch-follower --port /dev/ttyACM1 --setup-motors                    # once: servo IDs 1-6
    repoch-follower --port /dev/ttyACM1 --id my_follower --calibrate      # once per arm
    repoch-follower --port /dev/ttyACM1 --id my_follower                  # run
"""

import argparse
import logging
import time
from dataclasses import dataclass, field
from threading import Event, Lock, Thread

from repoch_client import Repoch
from repoch_client.client_api.p2p.context import InputContext
from repoch_client.lib.feetech.bus import BusError
from repoch_client.lib.feetech.numbering import number_chain

from repoch_cookbook.cameras import CameraConfig, SimpleCamera
from repoch_cookbook.robots.repoch_follower.arm import MOTOR_IDS, MOTOR_NAMES, RepochFollowerArm
from repoch_cookbook.utils import (
    FaultLog,
    parse_cameras,
    run_until_stopped,
    setup_logging,
)

logger = logging.getLogger(__name__)

SERIES_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]
# Joints in degrees, the gripper 0 (closed) to 100 (open).
UNITS = {name: "%" if name == "gripper.pos" else "deg" for name in SERIES_NAMES}
# (joint, bus ID) from the base outwards, for --setup-motors.
SERVO_CHAIN = [(name.replace("_", " "), servo_id) for name, servo_id in MOTOR_IDS.items()]


@dataclass
class RepochFollowerConfig:
    port: str
    robot_id: str = "repoch_follower"
    robot_name: str = "repoch_follower"
    stream_hz: float = 50.0
    disable_torque_on_disconnect: bool = True
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


class RepochFollower:
    """P2P device for the Repoch Follower; see the module docstring for its channels."""

    def __init__(self, config: RepochFollowerConfig):
        self.config = config
        self.arm = RepochFollowerArm(config.port, config.robot_id)

        self._repoch = Repoch()
        self.robot = self._repoch.device(config.robot_name)
        self.robot.input.time_series(
            "actions", series=SERIES_NAMES, on_data=self._on_action, units=UNITS
        )
        self._joint_positions = self.robot.output.time_series(
            "joint_positions", series=SERIES_NAMES, units=UNITS
        )
        self._cameras: dict[str, SimpleCamera] = {}
        for cam_name, cam_config in config.cameras.items():
            stream_name = cam_config.stream_name or f"camera_{cam_name}"
            self._cameras[cam_name] = SimpleCamera(
                config=cam_config,
                output_image=self.robot.output.image(
                    stream_name=stream_name, width=cam_config.width, height=cam_config.height
                ),
            )

        self._observation_faults = FaultLog("Reading the servos", log=logger)
        self._action_faults = FaultLog("Action not sent", log=logger)
        self._send_faults = FaultLog("Sending joint positions", log=logger)
        # Actions arrive on the P2P thread; observations are read on the loop's.
        self._bus_lock = Lock()
        self._engaged = Event()  # actions are dropped until the arm holds its position
        self._obs_thread: Thread | None = None
        self._stop_event = Event()

    def _adapter_gone(self, error: OSError) -> None:
        # Its port is dead even if the adapter comes back; stopping lets run() shut down.
        logger.error(
            f"Stopping: the bus adapter on {self.config.port} stopped working ({error}). "
            "Start the follower again once the adapter is back."
        )
        self._engaged.clear()
        self._joint_positions.source_failed(gone=True)
        self._stop_event.set()

    def _on_action(self, ctx: InputContext) -> None:
        if not self._engaged.is_set():
            return
        try:
            with self._bus_lock:
                self.arm.send_action(ctx.data)
        except OSError as e:  # pyserial's SerialException is an OSError
            self._adapter_gone(e)
        except Exception as e:  # a bad or failed action is skipped; the next one may do
            self._action_faults.fault(str(e))
        else:
            self._action_faults.clear()

    def _observations_loop(self) -> None:
        loop_period = 1.0 / self.config.stream_hz
        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                with self._bus_lock:
                    observation = self.arm.get_observation()
            except OSError as e:
                self._adapter_gone(e)
                return
            except Exception as e:  # a failed read is skipped; the next one may do
                self._observation_faults.fault(str(e))
                self._joint_positions.source_failed()
            else:
                self._observation_faults.clear()
                try:
                    self._joint_positions.log_ts(observation)
                except Exception as e:  # not the bus: an OSError here is no lost adapter
                    self._send_faults.fault(str(e))
                else:
                    self._send_faults.clear()
            sleep_time = loop_period - (time.perf_counter() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Connect and engage the arm, then start streaming. A failure shuts the follower
        down, with the torque off, before it is raised: the client's threads would
        otherwise keep a half-started device registered. A failure the user can act on
        exits with its message."""
        try:
            self._start()
        except BaseException as e:
            self.shutdown(disable_torque=True)
            if isinstance(e, (ConnectionError, BusError)):
                raise SystemExit(str(e)) from None
            raise

    def _start(self) -> None:
        self.arm.connect()
        if self.arm.calibration is None:
            raise ConnectionError(
                f"{self.arm.id} is not calibrated - run `repoch-follower --port "
                f"{self.config.port} --id {self.arm.id} --calibrate` first"
            )
        with self._bus_lock:
            self.arm.engage()
        self._engaged.set()

        for name, cam in self._cameras.items():
            cam.connect()
            logger.info(f"Camera '{name}' connected")

        self._stop_event.clear()
        self._obs_thread = Thread(
            target=self._observations_loop, daemon=True, name="repoch_follower_obs"
        )
        self._obs_thread.start()
        logger.info(f"Streaming observations at {self.config.stream_hz} Hz")

    def run(self) -> None:
        run_until_stopped(self, stop_event=self._stop_event)

    def shutdown(self, *, disable_torque: bool | None = None) -> None:
        """Stop and disconnect; the torque goes off when ``disable_torque``, which
        defaults to the config's ``disable_torque_on_disconnect``."""
        if disable_torque is None:
            disable_torque = self.config.disable_torque_on_disconnect
        logger.info("Shutting down follower...")
        self._engaged.clear()
        self._stop_event.set()
        if self._obs_thread is not None and self._obs_thread.is_alive():
            self._obs_thread.join(timeout=2.0)
        for cam in self._cameras.values():
            cam.disconnect()
        self.robot.close()
        with self._bus_lock:
            self.arm.disconnect(disable_torque=disable_torque)
        logger.info("Follower shut down")


def main():
    parser = argparse.ArgumentParser(description="Repoch Follower: six-servo follower arm")
    parser.add_argument(
        "--port", required=True, help="Serial port of the bus adapter (e.g. /dev/ttyACM1)"
    )
    parser.add_argument("--id", help="Arm ID the calibration is saved under")
    parser.add_argument("--name", default="repoch_follower", help="Robot name (P2P namespace)")
    parser.add_argument(
        "--hz", type=float, default=50.0, help="Observation streaming frequency in Hz"
    )
    parser.add_argument(
        "--disable-torque-on-disconnect",
        action="store_true",
        help="Let the arm go limp on shutdown instead of holding its last position",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="{}",
        help='Camera config JSON, e.g. \'{"wrist": {"index_or_path": 4}}\'',
    )
    parser.add_argument(
        "--setup-motors",
        action="store_true",
        help="Give the six servos bus IDs 1-6 on the assembled arm, then exit",
    )
    parser.add_argument("--calibrate", action="store_true", help="Run calibration, then exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    if args.setup_motors:
        number_chain(args.port, SERVO_CHAIN)
        return
    if not args.id:
        parser.error("--id is required unless --setup-motors is given")
    if args.calibrate:
        arm = RepochFollowerArm(args.port, args.id)
        try:
            arm.connect()
            try:
                arm.calibrate()
            finally:
                arm.disconnect()
        except ConnectionError as e:
            raise SystemExit(str(e)) from None
        # Servos can keep controlling against their old calibration until they restart.
        print("Switch the arm's power off and on again before running it.")
        return

    config = RepochFollowerConfig(
        port=args.port,
        robot_id=args.id,
        robot_name=args.name,
        stream_hz=args.hz,
        disable_torque_on_disconnect=args.disable_torque_on_disconnect,
        cameras=parse_cameras(args.cameras),
    )
    RepochFollower(config).run()


if __name__ == "__main__":
    main()
