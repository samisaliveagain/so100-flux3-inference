"""
Repoch Leader: a four-servo leader arm with the Repoch Handle on its wrist.

The arm itself is ``RepochLeaderArm`` (``arm.py``); this module puts it on
Repoch's P2P network.

P2P channels on the ``repoch_leader`` device:

    actions   output, time series  the six ``<joint>.pos`` values, in degrees (gripper
                                   0-100), in the shape a follower arm takes
    buttons   output, JSON         one message per press or release:
                                   {"button", "pressed", "buttons", "timestamp_us"}
    dial      output, time series  the ANO dial's position (relative ticks)
    haptics   input,  JSON         {"effect": 1-123} plays a waveform,
                                   {"strength": 0-127} sets continuous vibration (0 stops
                                   it). An effect replaces continuous vibration and a
                                   non-zero strength replaces a playing effect; when one
                                   message has both, strength is applied first.

The handle's buttons also drive the platform, each press confirmed by its own haptic
effect (``session_controls.py``): pressing the dial starts or stops a recording (the
activated scene's when the leader is in one, else the leader's device-only one), and the
label button starts or stops a live label on it, named by ``--label-text``.

No action is sent in a cycle in which a servo does not answer or the handle's wrist or
paddle encoder is not reading; the buttons and dial are still sent. While the dial's
board is not reading, ``dial`` and the nav-pad buttons pause. If the bus adapter stops
working, for example because it is unplugged, the leader logs an error and shuts down.

Usage:
    repoch-leader --port /dev/ttyACM0 --setup-motors                  # once: servo IDs 1-4
    repoch-leader --port /dev/ttyACM0 --id my_leader --calibrate      # once per arm
    repoch-leader --port /dev/ttyACM0 --id my_leader                  # run

A joint that moves the wrong way compared with the follower is flipped at calibration,
and the flip is kept by later calibrations: ``--calibrate --invert shoulder_lift elbow_flex``.
"""

import argparse
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from queue import Queue
from threading import Event, Lock, Thread
from typing import TypeVar

from repoch_client import Repoch
from repoch_client.client_api.api.base import server_error_detail
from repoch_client.client_api.p2p.context import InputContext
from repoch_client.lib.feetech.bus import BusError
from repoch_client.lib.feetech.numbering import number_chain
from repoch_client.lib.repoch_handle import (
    HANDLE_ID,
    HAPTIC_EFFECTS,
    HAPTIC_STRENGTHS,
    HandleState,
    button_changes,
    button_states,
    hold_nav_pad,
)

from repoch_cookbook.controllers.repoch_leader.arm import (
    MOTOR_NAMES,
    SERVO_IDS,
    BusAdapterError,
    RepochLeaderArm,
)
from repoch_cookbook.controllers.repoch_leader.session_controls import (
    RepochApi,
    SessionControls,
)
from repoch_cookbook.utils import FaultLog, run_until_stopped, setup_logging

logger = logging.getLogger(__name__)

SERIES_NAMES = [f"{m}.pos" for m in MOTOR_NAMES]
# Joints in degrees, the gripper 0 to 100.
UNITS = {name: "%" if name == "gripper.pos" else "deg" for name in SERIES_NAMES}
# (joint, bus ID) from the base outwards, for --setup-motors.
SERVO_CHAIN = [(name.replace("_", " "), servo_id) for name, servo_id in SERVO_IDS.items()]
DIAL_SERIES = ["position"]

T = TypeVar("T")


def _haptic_value(data: dict, key: str, allowed: range) -> int | None:
    if key not in data:
        return None
    try:
        value = int(data[key])
    except (TypeError, ValueError):
        value = None
    if value not in allowed:
        raise ValueError(f"{key} must be {allowed.start}-{allowed.stop - 1}")
    return value


def parse_haptics(data: object) -> tuple[int | None, int | None]:
    """A haptics message's ``(strength, effect)``, each None when the message leaves it out.

    Raises ValueError for a message that is not a JSON object or a value out of range.
    """
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return (
        _haptic_value(data, "strength", HAPTIC_STRENGTHS),
        _haptic_value(data, "effect", HAPTIC_EFFECTS),
    )


class PendingHaptics:
    """Haptics commands waiting for the bus, coalesced to at most one strength and one effect.

    Writing what is pending, strength first, has the same result as writing every message
    in turn: a later strength or effect replaces an earlier one, and a non-zero strength
    drops an earlier effect, which it would replace anyway. Safe to add to from one thread
    while another takes.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._strength: int | None = None
        self._effect: int | None = None

    def _merge(self, strength: int | None, effect: int | None) -> None:
        if strength is not None:
            self._strength = strength
            if strength:
                self._effect = None
        if effect is not None:
            self._effect = effect

    def add(self, strength: int | None = None, effect: int | None = None) -> None:
        with self._lock:
            self._merge(strength, effect)

    def take(self) -> tuple[int | None, int | None]:
        """The pending ``(strength, effect)``, leaving nothing pending."""
        with self._lock:
            pending = self._strength, self._effect
            self._strength = self._effect = None
        return pending

    def put_back(self, strength: int | None = None, effect: int | None = None) -> None:
        """Return a command that failed to write, ordered before anything added since."""
        with self._lock:
            newer = self._strength, self._effect
            self._strength = self._effect = None
            self._merge(strength, effect)
            self._merge(*newer)


@dataclass
class RepochLeaderConfig:
    port: str
    robot_id: str = "repoch_leader"
    controller_name: str = "repoch_leader"
    stream_hz: float = 50.0
    gripper_invert: bool = False
    label_text: str = "unnamed"


class RepochLeader:
    """P2P controller for the Repoch Leader; see the module docstring for its channels."""

    def __init__(self, config: RepochLeaderConfig):
        self.config = config
        self.arm = RepochLeaderArm(
            config.port, config.robot_id, gripper_invert=config.gripper_invert
        )

        self._repoch = Repoch()
        self.controller = self._repoch.device(config.controller_name)
        self._actions = self.controller.output.time_series(
            "actions", series=SERIES_NAMES, units=UNITS
        )
        self._buttons = self.controller.output.channel("buttons", "JSON")
        self._dial = self.controller.output.time_series("dial", series=DIAL_SERIES)
        # Received on the P2P thread; written from the read loop, which owns the bus.
        self._haptics = PendingHaptics()
        self.controller.input.channel("haptics", "JSON", on_data=self._on_haptics)

        self._handle_faults = FaultLog("Reading the handle", log=logger)
        self._action_faults = FaultLog("No action sent", log=logger)
        self._publish_faults = FaultLog("Sending buttons and dial", log=logger)
        self._dial_faults = FaultLog("Dial", log=logger)
        self._haptics_faults = FaultLog(
            "Haptics", log=logger, settle_s=0
        )  # written only when asked
        self._previous: HandleState | None = None
        self._thread: Thread | None = None
        self._stop_event = Event()
        # Presses are handled off the read loop: each makes blocking server calls.
        self._controls = SessionControls(
            RepochApi(self._repoch), self.controller.device_id, config.label_text
        )
        self._press_actions = {
            "select": ("Starting or stopping the recording", self._controls.toggle_recording),
            "label": ("Starting or stopping the label", self._controls.toggle_label),
        }
        # Each press is queued with its button edge, in microseconds since the epoch.
        self._presses: Queue[tuple[str, int] | None] = Queue()
        self._press_thread: Thread | None = None

    def _press_loop(self) -> None:
        """Carry out queued presses in order, until a None; each confirms with its haptic
        effect or logs why it failed."""
        while (press := self._presses.get()) is not None:
            button, at_us = press
            what, action = self._press_actions[button]
            try:
                self._haptics.add(effect=action(at_us))
            except Exception as e:  # a failed press is reported and the next one tried
                logger.warning(f"{what} failed: {server_error_detail(e) or e}")

    def _on_haptics(self, ctx: InputContext) -> None:
        try:
            strength, effect = parse_haptics(ctx.data)
        except ValueError as e:
            logger.warning(f"Ignoring haptics message {ctx.data!r}: {e}")
            return
        self._haptics.add(strength, effect)

    def _apply_haptics(self) -> None:
        """Write the pending haptics, strength first.

        When the strength fails to write, it and the effect taken with it, which was not
        sent, are put back for the next cycle ahead of newer messages: the strength may be
        the stop for continuous vibration. An effect that fails on its own is dropped, as
        it would play late.
        """
        strength, effect = self._haptics.take()
        if strength is None and effect is None:
            return
        try:
            if strength is not None:
                try:
                    self.arm.send_feedback({"strength": strength})
                except Exception:
                    self._haptics.put_back(strength=strength, effect=effect)
                    raise
            if effect is not None:
                self.arm.send_feedback({"effect": effect})
        except BusAdapterError:
            raise
        except Exception as e:
            self._haptics_faults.fault(str(e))
        else:
            self._haptics_faults.clear()

    @staticmethod
    def _attempt(faults: FaultLog, step: Callable[[], T]) -> T | None:
        """``step()``, or None once its failure is logged in ``faults``.

        BusAdapterError is raised on: the loop cannot carry on without the adapter.
        """
        try:
            result = step()
        except BusAdapterError:
            raise
        except Exception as e:  # a failed step is skipped and the loop carries on
            faults.fault(str(e))
            return None
        faults.clear()
        return result

    def _send_handle_readings(self, reading: HandleState) -> None:
        """Send the dial and any button changes in ``reading``."""
        state = hold_nav_pad(self._previous, reading)
        if state.dial_ok:
            self._dial_faults.clear()
            self._dial.send({"position": float(state.encoder3)})
        else:
            self._dial_faults.fault("the handle's dial is not reading; dial and nav pad paused")
            self._dial.source_failed()
        changes = button_changes(self._previous, state)
        if changes:
            now_us = time.time_ns() // 1000
            held = button_states(state)
            for button, pressed in changes:
                if pressed and button in self._press_actions:
                    self._presses.put((button, now_us))
                self._buttons.send(
                    {"button": button, "pressed": pressed, "buttons": held, "timestamp_us": now_us}
                )
        self._previous = state

    def _cycle(self) -> None:
        """One loop cycle, each step skipped and logged when it fails.

        A servo fault or a dead wrist or paddle encoder stops the action but not the
        buttons and dial, and haptics are written whatever happened. The action or dial
        that has had no valid reading for 2 s ends its run (P16).
        """
        state = self._attempt(self._handle_faults, self.arm.read_handle)
        if state is None:
            self._actions.source_failed()
            self._dial.source_failed()
        else:
            action = self._attempt(self._action_faults, lambda: self.arm.action_from(state))
            if action is None:
                self._actions.source_failed()
            else:
                self._attempt(self._action_faults, lambda: self._actions.send(action))
            self._attempt(self._publish_faults, lambda: self._send_handle_readings(state))
        self._apply_haptics()

    def _read_loop(self) -> None:
        loop_period = 1.0 / self.config.stream_hz
        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            try:
                self._cycle()
            except BusAdapterError as e:
                # Its port is dead even if the adapter comes back; stopping lets run()
                # shut the leader down.
                logger.error(f"Stopping: {e}. Start the leader again once the adapter is back.")
                self._actions.source_failed(gone=True)
                self._dial.source_failed(gone=True)
                self._stop_event.set()
                return
            sleep_time = loop_period - (time.perf_counter() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def start(self) -> None:
        """Connect the arm and start sending. A failure shuts the leader down before it
        is raised: the client's threads would otherwise keep a half-started device
        registered. A failure the user can act on exits with its message."""
        try:
            self._start()
        except BaseException as e:
            self.shutdown()
            if isinstance(e, (ConnectionError, BusError)):
                raise SystemExit(str(e)) from None
            raise

    def _start(self) -> None:
        self.arm.connect()
        if self.arm.calibration is None:
            raise ConnectionError(
                f"{self.arm.id} is not calibrated - run "
                f"`repoch-leader --port {self.config.port} --id {self.arm.id} --calibrate` first"
            )
        self._stop_event.clear()
        self._press_thread = Thread(
            target=self._press_loop, daemon=True, name="repoch_leader_press"
        )
        self._press_thread.start()
        self._thread = Thread(target=self._read_loop, daemon=True, name="repoch_leader_read")
        self._thread.start()
        logger.info(f"Sending actions at {self.config.stream_hz} Hz")

    def run(self) -> None:
        run_until_stopped(self, stop_event=self._stop_event)

    def shutdown(self) -> None:
        logger.info("Shutting down leader...")
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._press_thread is not None and self._press_thread.is_alive():
            self._presses.put(None)
            self._press_thread.join(timeout=5.0)
        self.controller.close()
        self.arm.disconnect()
        logger.info("Leader shut down")


def main():
    parser = argparse.ArgumentParser(description="Repoch Leader: leader arm with the Repoch Handle")
    parser.add_argument(
        "--port", required=True, help="Serial port of the bus adapter (e.g. /dev/ttyACM0)"
    )
    parser.add_argument("--id", help="Arm ID the calibration is saved under")
    parser.add_argument("--name", default="repoch_leader", help="Controller name (P2P namespace)")
    parser.add_argument("--hz", type=float, default=50.0, help="Streaming frequency in Hz")
    parser.add_argument(
        "--gripper-invert",
        action="store_true",
        help="Flip gripper direction (0 released, 100 squeezed)",
    )
    parser.add_argument(
        "--label-text",
        default="unnamed",
        help="Text of the live labels the handle's label button starts",
    )
    parser.add_argument(
        "--setup-motors",
        action="store_true",
        help="Give the four servos bus IDs 1-4 on the assembled arm, then exit",
    )
    parser.add_argument(
        "--calibrate", action="store_true", help="Run servo + handle calibration, then exit"
    )
    parser.add_argument(
        "--invert",
        nargs="*",
        metavar="JOINT",
        help="With --calibrate: servo joints that read backwards on this arm (default: keep the "
        "saved directions; pass --invert alone to clear them)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    if args.setup_motors:
        if number_chain(
            args.port,
            SERVO_CHAIN,
            note="The handle can stay plugged into the wrist.",
            ignore={HANDLE_ID},
        ):
            # The handle is powered through the chain; being unplugged and replugged link
            # by link can leave it half started, and a power cycle brings it back.
            print("Switch the arm's power off and on again so the handle restarts cleanly.")
        return
    if not args.id:
        parser.error("--id is required unless --setup-motors is given")
    if args.calibrate:
        arm = RepochLeaderArm(args.port, args.id)
        try:
            arm.connect()
            try:
                arm.calibrate(inverted=args.invert)
            finally:
                arm.disconnect()
        except ConnectionError as e:
            raise SystemExit(str(e)) from None
        return

    config = RepochLeaderConfig(
        port=args.port,
        robot_id=args.id,
        controller_name=args.name,
        stream_hz=args.hz,
        gripper_invert=args.gripper_invert,
        label_text=args.label_text,
    )
    RepochLeader(config).run()


if __name__ == "__main__":
    main()
