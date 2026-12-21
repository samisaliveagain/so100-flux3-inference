"""
The Repoch Leader arm: four STS3215 servos (shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex; bus IDs 1-4) and the Repoch handle (bus ID 200, wrist_roll and gripper) on
one Feetech bus.

``get_action()`` returns the six ``<joint>.pos`` values a follower arm takes: the servo
joints and the wrist roll in degrees, the gripper 0-100. ``read_handle()`` and
``action_from()`` split it into its two reads, so the handle's buttons and dial can be
used when no action can be formed. Needs only pyserial.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Iterator
from pathlib import Path

from repoch_client.lib.feetech import sweep
from repoch_client.lib.feetech.bus import BusError, FeetechBus
from repoch_client.lib.feetech.joints import JointCalibration, SweepRecorder, wrapped_delta
from repoch_client.lib.feetech.sts3215 import (
    ADDR_HOMING_OFFSET,
    ADDR_PRESENT_POSITION,
    ADDR_TORQUE_ENABLE,
    check_servos,
    decode_position,
)
from repoch_client.lib.repoch_handle import (
    EncoderCalibration,
    HandleState,
    RepochHandle,
    WristRollTracker,
    gripper_from_encoder,
)

from repoch_cookbook.calibration import ArmCalibration, CalibrationError, calibration_path

logger = logging.getLogger(__name__)

SERVO_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
HANDLE_JOINTS = ["wrist_roll", "gripper"]
MOTOR_NAMES = SERVO_NAMES + HANDLE_JOINTS  # the follower's joint order
SERVO_IDS = {name: i + 1 for i, name in enumerate(SERVO_NAMES)}

MIN_SWEEP_DEGREES = 90.0  # every joint of the arm travels well beyond this
MIN_PADDLE_TICKS = 20
HANDLE_BOOT_S = 5.0  # the handle can stay silent for a few seconds after power-up
HANDLE_RETRY_S = 0.2


class HandleSensorError(RuntimeError):
    """The handle reports that an encoder an action is formed from is not reading."""


class BusAdapterError(RuntimeError):
    """The bus adapter itself stopped working, for example because it was unplugged.

    The port cannot be used again: the arm has to be connected afresh.
    """


@contextlib.contextmanager
def _adapter(port: str) -> Iterator[None]:
    """Raise a failure of the serial port itself as BusAdapterError."""
    try:
        yield
    except OSError as e:  # pyserial's SerialException is an OSError
        raise BusAdapterError(f"the bus adapter on {port} stopped working ({e})") from e


def _require_encoders(state: HandleState, cal: EncoderCalibration | None = None) -> None:
    """Raise HandleSensorError naming each of the handle's two encoders that is not reading:
    as the wrist roll or gripper paddle encoder once ``cal`` says which is which, by number
    before."""
    if cal is None:
        names = {1: "encoder 1", 2: "encoder 2"}
    else:
        names = {
            cal.wrist_encoder: "wrist roll encoder",
            cal.paddle_encoder: "gripper paddle encoder",
        }
    dead = [names[number] for number in (1, 2) if not state.encoder_ok(number)]
    if dead:
        raise HandleSensorError(f"no reading from the handle's {' or '.join(dead)}")


class RepochLeaderArm:
    """The leader arm on one bus adapter, with its calibration under ``arm_id``.

    The calibration loads on construction and is None until the arm is calibrated. A
    file that cannot be used is ignored with a warning, so calibrating replaces it. A
    calibration whose servo homing offsets no longer match the servos is dropped on
    ``connect()``, since every reading it describes has moved.
    """

    def __init__(
        self,
        port: str,
        arm_id: str,
        *,
        gripper_invert: bool = False,
        calibration_dir: Path | None = None,
    ):
        self.port = port
        self.id = arm_id
        self.gripper_invert = gripper_invert
        self.calibration_fpath = calibration_path("repoch_leader", arm_id, calibration_dir)
        # What is on disk, kept when ``calibration`` is dropped: it still holds the
        # joint directions a recalibration keeps.
        self._saved = self._load_saved()
        self.calibration = self._saved
        self.handle: RepochHandle | None = None
        self._transport: FeetechBus | None = None
        self._wrist = WristRollTracker()

    def __str__(self) -> str:
        return f"{self.id} RepochLeaderArm"

    @property
    def is_connected(self) -> bool:
        return self._transport is not None

    def _load_saved(self) -> ArmCalibration | None:
        """The saved calibration; None, with a warning, for a file that cannot be used."""
        try:
            saved = ArmCalibration.load(self.calibration_fpath)
        except CalibrationError as e:
            logger.warning(f"Ignoring {e}; calibrate the arm to replace it")
            return None
        if saved is None:
            return None
        missing = saved.missing(SERVO_NAMES, handle=True)
        if missing:
            logger.warning(
                f"Ignoring {self.calibration_fpath}: it has no calibration for "
                f"{', '.join(missing)}; calibrate the arm to replace it"
            )
            return None
        return saved

    def connect(self, calibrate: bool = False) -> None:
        """Open the bus, check every servo and the handle answer, and let the joints move freely.

        Waits up to HANDLE_BOOT_S for the handle, which can be silent for a moment after
        power-up. With ``calibrate``, runs ``calibrate()`` when no usable calibration is
        saved. Raises ConnectionError naming whatever did not answer, a servo's
        input-voltage alarm, or a handle encoder that is not reading. Other servo alarms
        are logged as warnings: the leader only reads its servos.
        """
        transport = FeetechBus(self.port)
        try:
            check_servos(transport, SERVO_IDS, self.port, rating="the leader's servos run on 5 V")
            handle = RepochHandle(transport)
            self._wait_for_handle(handle)
            for servo_id in SERVO_IDS.values():
                transport.write(servo_id, ADDR_TORQUE_ENABLE, b"\x00", check_status=False)
            if self.calibration is not None:
                self._drop_stale_calibration(transport)
        except BaseException:
            transport.close()
            raise
        self._transport = transport
        self.handle = handle
        self._wrist.reset()
        logger.info(f"{self} connected on {self.port}")
        if calibrate and self.calibration is None:
            self.calibrate()

    def _wait_for_handle(self, handle: RepochHandle) -> None:
        """Return once the handle answers with its wrist and paddle encoders reading."""
        deadline = time.monotonic() + HANDLE_BOOT_S
        problem: Exception | None = None
        while True:
            if handle.ping():
                try:
                    cal = self.calibration.handle if self.calibration else None
                    _require_encoders(handle.read_state(), cal)
                    return
                except (BusError, HandleSensorError) as e:
                    problem = e
            if time.monotonic() >= deadline:
                break
            time.sleep(HANDLE_RETRY_S)
        if problem is None:
            raise ConnectionError(
                f"No handle (bus ID {handle.device_id}) answered on {self.port} - check its bus cable and power"
            )
        raise ConnectionError(
            f"The handle (bus ID {handle.device_id}) on {self.port} is not ready: {problem}"
        )

    def _homing_offsets(self, transport: FeetechBus) -> dict[str, int]:
        return {
            name: int.from_bytes(
                transport.read_with_status(servo_id, ADDR_HOMING_OFFSET, 2)[1], "little"
            )
            for name, servo_id in SERVO_IDS.items()
        }

    def _drop_stale_calibration(self, transport: FeetechBus) -> None:
        assert self.calibration is not None
        offsets = self._homing_offsets(transport)
        changed = [
            name
            for name, joint in self.calibration.joints.items()
            if offsets.get(name) != joint.homing_offset
        ]
        if changed:
            logger.warning(
                f"Ignoring the calibration in {self.calibration_fpath}: the homing offset of "
                f"{', '.join(changed)} has changed since it was made, so recalibrate"
            )
            self.calibration = None

    def _read_positions(self) -> dict[str, int]:
        assert self._transport is not None
        data = self._transport.sync_read(list(SERVO_IDS.values()), ADDR_PRESENT_POSITION, 2)
        return {name: decode_position(data[servo_id]) for name, servo_id in SERVO_IDS.items()}

    def calibrate(self, inverted: list[str] | None = None) -> None:
        """Calibrate interactively over the terminal and save to ``calibration_fpath``.

        The servo joints are swept end to end, then the wrist roll and paddle are held
        at their anchors; the paddle's encoder is the one that moves as it is squeezed.
        ``inverted`` names the servo joints that read backwards on this arm; when None,
        each joint keeps the direction already saved for it. Requires a connected arm.
        """
        if self._transport is None or self.handle is None:
            raise RuntimeError(f"{self} is not connected")
        unknown = set(inverted or []) - set(SERVO_NAMES)
        if unknown:
            raise ValueError(f"Not servo joints: {', '.join(sorted(unknown))}")
        directions = self._directions(inverted)
        print(f"\nCalibrating {self.id}. Nothing is written to the servos.")
        sweeps = self._sweep_servos()
        handle = self._anchor_handle()
        transport = self._transport
        offsets = sweep.retry(lambda: self._homing_offsets(transport), "the servos")
        self.calibration = ArmCalibration(
            joints={
                name: JointCalibration(
                    id=SERVO_IDS[name],
                    mid=sweeps[name].mid,
                    span=sweeps[name].span,
                    homing_offset=offsets[name],
                    direction=directions[name],
                )
                for name in SERVO_NAMES
            },
            handle=handle,
        )
        self.calibration.save(self.calibration_fpath)
        self._saved = self.calibration
        self._wrist.reset()
        backwards = [name for name in SERVO_NAMES if directions[name] < 0]
        print(f"Calibration saved to {self.calibration_fpath}")
        print(f"Joints read backwards on this arm: {', '.join(backwards) or 'none'}")

    def _directions(self, inverted: list[str] | None) -> dict[str, int]:
        if inverted is not None:
            return {name: -1 if name in inverted else 1 for name in SERVO_NAMES}
        saved = self._saved
        return {name: saved.joints[name].direction if saved else 1 for name in SERVO_NAMES}

    def _sweep_servos(self) -> dict[str, SweepRecorder]:
        print(
            "\nStep 1 of 2 - the servo joints.\n"
            "Move each of shoulder_pan, shoulder_lift, elbow_flex and wrist_flex slowly to both of\n"
            "its end stops. Each joint's 0 degrees will be the middle of the travel recorded here.\n"
            "Press ENTER when every joint has been to both ends."
        )
        return sweep.sweep(self._read_positions, dict.fromkeys(SERVO_NAMES, MIN_SWEEP_DEGREES))

    def _anchor_handle(self) -> EncoderCalibration:
        assert self.handle is not None
        print("\nStep 2 of 2 - the handle.")
        input(
            "Hold the wrist at its neutral roll, the roll a follower's wrist sits at when it "
            "reads 0, and press ENTER..."
        )
        neutral = self._calibration_reading()
        while True:
            input("Release the gripper paddle fully and press ENTER...")
            released = self._calibration_reading()
            input("Squeeze the gripper paddle fully and press ENTER...")
            squeezed = self._calibration_reading()
            moved = {
                n: abs(wrapped_delta(squeezed.encoder(n), released.encoder(n))) for n in (1, 2)
            }
            paddle = max(moved, key=lambda n: moved[n])
            wrist = 3 - paddle
            if moved[paddle] < MIN_PADDLE_TICKS:
                print("The paddle barely moved between those two readings - try again.")
            elif moved[wrist] * 2 > moved[paddle]:
                print(
                    "Both handle encoders moved between those two readings, so the paddle "
                    "can't be told from the wrist - keep the wrist still and try again."
                )
            else:
                return EncoderCalibration(
                    wrist_zero=neutral.encoder(wrist),
                    gripper_open=released.encoder(paddle),
                    gripper_closed=squeezed.encoder(paddle),
                    paddle_encoder=paddle,
                )

    def _calibration_reading(self) -> HandleState:
        """A handle reading in which both encoders are reading, retried over failures."""
        handle = self.handle
        assert handle is not None

        def read() -> HandleState:
            state = handle.read_state()
            _require_encoders(state)
            return state

        return sweep.retry(read, "the handle", (BusError, HandleSensorError))

    def read_handle(self) -> HandleState:
        """One reading of the handle. Requires a connected arm.

        Raises BusError when the read fails and BusAdapterError when the adapter has gone.
        """
        if self.handle is None:
            raise RuntimeError(f"{self} is not connected")
        with _adapter(self.port):
            return self.handle.read_state()

    def action_from(self, state: HandleState) -> dict[str, float]:
        """The six ``<joint>.pos`` values from the servos, read now, and the handle reading ``state``.

        Requires a connected, calibrated arm. Raises HandleSensorError when ``state`` shows
        the wrist or paddle encoder not reading, BusError when the servo read fails and
        BusAdapterError when the adapter has gone; no action is formed from stale readings.
        """
        if self._transport is None:
            raise RuntimeError(f"{self} is not connected")
        if self.calibration is None:
            raise RuntimeError(f"{self} has no calibration - run repoch-leader with --calibrate")
        cal = self.calibration.handle
        assert cal is not None  # a calibration without one is never loaded or made
        _require_encoders(state, cal)
        wrist = self._wrist.degrees(state.encoder(cal.wrist_encoder), cal, time.monotonic())
        with _adapter(self.port):
            positions = self._read_positions()
        action = {
            f"{name}.pos": self.calibration.joints[name].degrees(positions[name])
            for name in SERVO_NAMES
        }
        action["wrist_roll.pos"] = wrist
        action["gripper.pos"] = gripper_from_encoder(
            state.encoder(cal.paddle_encoder), cal, invert=self.gripper_invert
        )
        return action

    def get_action(self) -> dict[str, float]:
        """``action_from()`` a fresh ``read_handle()``."""
        return self.action_from(self.read_handle())

    def send_feedback(self, feedback: dict[str, float]) -> None:
        """Drive the handle's haptics: ``{"strength": 0-127}`` and/or ``{"effect": 1-123}``.

        Strength is written first, so a message with both ends with the effect playing:
        an effect replaces continuous vibration. Uses the bus, so call it from the thread
        that reads the arm. Raises ValueError for a value out of range, BusError when a
        write fails and BusAdapterError when the adapter has gone.
        """
        if self.handle is None:
            raise RuntimeError(f"{self} is not connected")
        with _adapter(self.port):
            if "strength" in feedback:
                self.handle.set_strength(int(feedback["strength"]))
            if "effect" in feedback:
                self.handle.play_effect(int(feedback["effect"]))

    def disconnect(self) -> None:
        """Stop the handle's continuous vibration, best effort, and close the bus.

        The arm ends disconnected whatever fails, including a bus adapter that has gone.
        """
        handle, transport = self.handle, self._transport
        self.handle, self._transport = None, None
        try:
            if handle is not None:
                handle.set_strength(0)
        except (BusError, OSError) as e:  # pyserial's SerialException is an OSError
            logger.warning(f"Could not stop the handle's vibration: {e}")
        finally:
            if transport is not None:
                try:
                    transport.close()
                except OSError as e:
                    logger.warning(f"Could not close {self.port} cleanly: {e}")
        logger.info(f"{self} disconnected")
