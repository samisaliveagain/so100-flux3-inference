"""
The Repoch Follower arm: six STS3215 servos (shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll, gripper; bus IDs 1-6) on one Feetech bus.

Positions are the six ``<joint>.pos`` values the Repoch Leader sends: each joint in
degrees from the middle of its calibrated travel, the gripper 0-100 along its travel.
Needs only pyserial.

Unlike the leader, calibration writes to the servos. A goal position is a raw reading,
and a servo turns the long way round to reach one across its 0/4095 seam, so each
joint's homing offset is set to put the middle of its travel at the middle of the
encoder, and its position limits to the ends of its travel.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from pathlib import Path

from repoch_client.lib.feetech import sweep
from repoch_client.lib.feetech.bus import BusError, FeetechBus
from repoch_client.lib.feetech.joints import TICKS_MAX, JointCalibration, wrapped_delta
from repoch_client.lib.feetech.sts3215 import (
    ADDR_ACCELERATION,
    ADDR_D_GAIN,
    ADDR_GOAL_POSITION,
    ADDR_HOMING_OFFSET,
    ADDR_I_GAIN,
    ADDR_LOCK,
    ADDR_MAX_ACCELERATION,
    ADDR_MAX_TORQUE,
    ADDR_OPERATING_MODE,
    ADDR_OVERLOAD_TORQUE,
    ADDR_P_GAIN,
    ADDR_POSITION_LIMITS,
    ADDR_PRESENT_POSITION,
    ADDR_PROTECTION_CURRENT,
    ADDR_RETURN_DELAY,
    ADDR_TORQUE_ENABLE,
    HOMING_OFFSET_LIMIT,
    check_servos,
    decode_homing_offset,
    decode_position,
    encode_homing_offset,
)

from repoch_cookbook.calibration import ArmCalibration, CalibrationError, calibration_path

logger = logging.getLogger(__name__)

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MOTOR_IDS = {name: i + 1 for i, name in enumerate(MOTOR_NAMES)}
# Swept to both end stops at calibration, with the travel each must at least cover. The
# wrist roll has no end stops: it is held at its neutral roll instead.
MIN_SWEEP_DEGREES = {
    "shoulder_pan": 90.0,
    "shoulder_lift": 90.0,
    "elbow_flex": 90.0,
    "wrist_flex": 90.0,
    "gripper": 45.0,
}
CENTRE = TICKS_MAX // 2  # where calibration puts the middle of each joint's travel
# The jaw closes towards the high end of its servo's travel, so the gripper is read
# flipped to make 0 closed and 100 open.
GRIPPER_DIRECTION = -1

# Kept on every servo, written only where it differs: EEPROM wears with each write.
SETTINGS = {
    ADDR_RETURN_DELAY: b"\x00",  # reply at once, not after the default 500 µs
    ADDR_OPERATING_MODE: b"\x00",  # position control
    ADDR_P_GAIN: bytes((16,)),  # half the default, which makes the arm shake
    ADDR_I_GAIN: b"\x00",
    ADDR_D_GAIN: bytes((32,)),
    ADDR_MAX_ACCELERATION: bytes((254,)),
}
# The gripper squeezes against whatever it holds, so it runs at half torque and current
# to keep its servo from burning out.
GRIPPER_SETTINGS = {
    ADDR_MAX_TORQUE: (500).to_bytes(2, "little"),
    ADDR_PROTECTION_CURRENT: (250).to_bytes(2, "little"),
    ADDR_OVERLOAD_TORQUE: bytes((25,)),
}
ACCELERATION = bytes((254,))  # RAM, so written on every connect
# Watched after the torque goes on: a servo whose EEPROM changed can drive away from
# its goal at full effort until it restarts.
ENGAGE_SAMPLES = 6
ENGAGE_SAMPLE_S = 0.05
RUNAWAY_TICKS = 60  # about 5 degrees
# A servo busy with an EEPROM cell drops a packet; one retry after this rides it out.
WRITE_RETRY_S = 0.02


def _write(transport: FeetechBus, servo_id: int, address: int, data: bytes) -> None:
    """Write ``data``, once more if its acknowledgement is lost; every write here sets an
    absolute value, so writing it twice is harmless."""
    try:
        transport.write(servo_id, address, data, check_status=False)
    except BusError:
        time.sleep(WRITE_RETRY_S)
        transport.write(servo_id, address, data, check_status=False)


def _read(transport: FeetechBus, servo_id: int, address: int, length: int) -> bytes:
    """Read ``length`` bytes, once more if the reply is lost."""
    try:
        return transport.read_with_status(servo_id, address, length)[1]
    except BusError:
        time.sleep(WRITE_RETRY_S)
        return transport.read_with_status(servo_id, address, length)[1]


def _set_torque(transport: FeetechBus, on: bool) -> None:
    """Switch every servo's torque, trying each even when one fails; raises the first
    BusError afterwards."""
    failed: BusError | None = None
    for servo_id in MOTOR_IDS.values():
        try:
            _write(transport, servo_id, ADDR_TORQUE_ENABLE, bytes((on,)))
        except BusError as e:
            failed = failed or e
    if failed is not None:
        raise failed


def _travel(joint: JointCalibration) -> tuple[int, int]:
    """The raw positions at the ends of a joint's swept travel."""
    low = max(0, math.floor(joint.mid - joint.span / 2))
    high = min(TICKS_MAX, math.ceil(joint.mid + joint.span / 2))
    return low, high


def _limits(joint: JointCalibration) -> bytes:
    """The position-limit registers for a joint's swept travel."""
    low, high = _travel(joint)
    return low.to_bytes(2, "little") + high.to_bytes(2, "little")


def _eeprom(name: str, joint: JointCalibration) -> dict[int, bytes]:
    """Every EEPROM register the follower keeps on a joint's servo (address -> bytes)."""
    values = {
        **SETTINGS,
        ADDR_HOMING_OFFSET: joint.homing_offset.to_bytes(2, "little"),
        ADDR_POSITION_LIMITS: _limits(joint),
    }
    if name == "gripper":
        values |= GRIPPER_SETTINGS
    return values


def _goal(name: str, joint: JointCalibration, value: float) -> int:
    """The raw goal for ``value`` (degrees, or percent for the gripper), within the travel.

    Calibration keeps this arm's travel off the encoder's seam, so the goal is taken
    straight from the middle of the travel rather than wrapped, which at the ends of a
    full turn would send the joint the long way round.
    """
    if name == "gripper":
        offset = joint.offset_from_percent(value)
    else:
        offset = joint.offset_from_degrees(value)
    low, high = _travel(joint)
    return min(high, max(low, round(joint.mid + offset)))


def _centred(name: str, mid: float, span: int, offset: int) -> JointCalibration:
    """The calibration of a joint whose travel, read through homing offset ``offset``, is
    ``span`` ticks about ``mid``, with the offset that moves ``mid`` to CENTRE."""
    new = round(wrapped_delta(offset + wrapped_delta(mid, CENTRE), 0))
    new = max(-HOMING_OFFSET_LIMIT, min(HOMING_OFFSET_LIMIT, new))
    register = int.from_bytes(encode_homing_offset(new), "little")
    return JointCalibration(
        id=MOTOR_IDS[name],
        mid=(mid + offset - new) % 4096,
        span=span,
        homing_offset=register,
        direction=GRIPPER_DIRECTION if name == "gripper" else 1,
    )


class RepochFollowerArm:
    """The follower arm on one bus adapter, with its calibration under ``arm_id``.

    The calibration loads on construction and is None until the arm is calibrated. A
    file that cannot be used is ignored with a warning, so calibrating replaces it. A
    calibration whose homing offsets no longer match the servos is dropped on
    ``connect()``: every position it describes has moved.
    """

    def __init__(self, port: str, arm_id: str, *, calibration_dir: Path | None = None):
        self.port = port
        self.id = arm_id
        self.calibration_fpath = calibration_path("repoch_follower", arm_id, calibration_dir)
        self.calibration = self._load_saved()
        self._transport: FeetechBus | None = None

    def __str__(self) -> str:
        return f"{self.id} RepochFollowerArm"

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
        missing = saved.missing(MOTOR_NAMES)
        if missing:
            logger.warning(
                f"Ignoring {self.calibration_fpath}: it has no calibration for "
                f"{', '.join(missing)}; calibrate the arm to replace it"
            )
            return None
        return saved

    def connect(self) -> None:
        """Open the bus and check every servo answers; the torque is left as it is.

        Raises ConnectionError naming a servo that does not answer or reports an
        input-voltage alarm. Other servo alarms are logged as warnings.
        """
        transport = FeetechBus(self.port)
        try:
            check_servos(
                transport, MOTOR_IDS, self.port, rating="the follower's servos run on 12 V"
            )
            if self.calibration is not None:
                self._drop_stale_calibration(transport)
        except BaseException:
            transport.close()
            raise
        self._transport = transport
        logger.info(f"{self} connected on {self.port}")

    def _bus(self) -> FeetechBus:
        if self._transport is None:
            raise RuntimeError(f"{self} is not connected")
        return self._transport

    def _calibrated(self) -> ArmCalibration:
        if self.calibration is None:
            raise RuntimeError(f"{self} has no calibration - run repoch-follower with --calibrate")
        return self.calibration

    def _homing_offsets(self, transport: FeetechBus) -> dict[str, int]:
        """Each servo's homing-offset register, as stored in a calibration."""
        return {
            name: int.from_bytes(_read(transport, servo_id, ADDR_HOMING_OFFSET, 2), "little")
            for name, servo_id in MOTOR_IDS.items()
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

    def _write_eeprom(self, servo_id: int, values: Mapping[int, bytes]) -> bool:
        """Write each register in ``values`` (address -> bytes) that the servo holds
        differently; whether any was written."""
        transport = self._bus()
        changed = {
            address: data
            for address, data in values.items()
            if _read(transport, servo_id, address, len(data)) != data
        }
        if not changed:
            return False
        _write(transport, servo_id, ADDR_LOCK, b"\x00")
        for address, data in changed.items():
            _write(transport, servo_id, address, data)
        _write(transport, servo_id, ADDR_LOCK, b"\x01")
        return True

    def _set_torque(self, on: bool) -> None:
        _set_torque(self._bus(), on)

    def _read_raw(self) -> dict[str, int]:
        data = self._bus().sync_read(list(MOTOR_IDS.values()), ADDR_PRESENT_POSITION, 2)
        return {name: decode_position(data[servo_id]) for name, servo_id in MOTOR_IDS.items()}

    def engage(self) -> None:
        """Hold the arm where it is, once each servo's settings match the calibration.

        The goal is set to the present position, with an acknowledged write, before the
        torque goes on, so the arm does not jump to a goal left from before. Requires a
        connected, calibrated arm. Raises ConnectionError with the torque off, saying
        what to do, when a servo's settings had to be written (servos keep running on
        their old ones until they restart), a joint rests outside its calibrated travel,
        or a joint moves away from where it is held.
        """
        transport, joints = self._bus(), self._calibrated().joints
        self._set_torque(False)
        rewritten = [
            name
            for name, servo_id in MOTOR_IDS.items()
            if self._write_eeprom(servo_id, _eeprom(name, joints[name]))
        ]
        if rewritten:
            raise ConnectionError(
                f"The settings of {', '.join(rewritten)} were just brought in line with the "
                "calibration, so the torque stays off. Switch the arm's power off and on "
                "again, then start it again."
            )
        present = self._read_raw()
        outside = [
            name
            for name in MOTOR_NAMES
            if not _travel(joints[name])[0] - RUNAWAY_TICKS
            <= present[name]
            <= _travel(joints[name])[1] + RUNAWAY_TICKS
        ]
        if outside:
            raise ConnectionError(
                f"{', '.join(outside)} rests outside its calibrated travel, where the servo "
                "would pull it in. Move it in by hand (the torque is off) or recalibrate."
            )
        transport.sync_write(ADDR_ACCELERATION, dict.fromkeys(MOTOR_IDS.values(), ACCELERATION))
        held = {name: min(max(present[name], 0), TICKS_MAX) for name in MOTOR_NAMES}
        for name, raw in held.items():
            _write(transport, MOTOR_IDS[name], ADDR_GOAL_POSITION, raw.to_bytes(2, "little"))
        try:
            self._set_torque(True)
            self._check_holding(held)
        except BaseException:
            try:
                self._set_torque(False)
            except (BusError, OSError) as e:  # reported, but not in place of why it failed
                logger.warning(f"Could not turn the torque off again: {e}")
            raise
        logger.info(f"{self} holding its position")

    def _check_holding(self, held: dict[str, int]) -> None:
        """Raise ConnectionError if a joint moves away from ``held``. A failed sample is
        skipped; sweep.READ_ATTEMPTS in a row raise ConnectionError."""
        failures = 0
        for _ in range(ENGAGE_SAMPLES):
            time.sleep(ENGAGE_SAMPLE_S)
            try:
                now = self._read_raw()
            except BusError as e:
                failures += 1
                if failures >= sweep.READ_ATTEMPTS:
                    raise ConnectionError(f"Could not read the servos while holding: {e}") from e
                continue
            failures = 0
            away = [n for n in MOTOR_NAMES if abs(wrapped_delta(now[n], held[n])) > RUNAWAY_TICKS]
            if away:
                raise ConnectionError(
                    f"{', '.join(away)} drove away from the position it was told to hold, so "
                    "the torque is off. Switch the arm's power off and on again: a servo can do "
                    "this after its settings change, until it restarts."
                )

    def get_observation(self) -> dict[str, float]:
        """The six ``<joint>.pos`` values. Requires a connected, calibrated arm.

        Raises BusError when the read fails and OSError when the adapter has gone.
        """
        joints = self._calibrated().joints
        raw = self._read_raw()
        observation = {f"{name}.pos": joints[name].degrees(raw[name]) for name in MOTOR_NAMES}
        observation["gripper.pos"] = joints["gripper"].percent(raw["gripper"])
        return observation

    def send_action(self, action: Mapping[str, float]) -> None:
        """Send the goals in ``action``, any of the six ``<joint>.pos`` values, clamped to
        each joint's travel. Requires an engaged arm.

        Raises ValueError for an unknown key, a value that is not a finite number or an
        empty action, and OSError when the adapter has gone; nothing is sent then.
        """
        joints = self._calibrated().joints
        goals: dict[int, bytes] = {}
        for key, value in action.items():
            name = key.removesuffix(".pos")
            if name not in joints or name == key:
                raise ValueError(f"not a joint of this arm: {key!r}")
            target = float(value)
            if not math.isfinite(target):
                raise ValueError(f"{key} is {value!r}")
            goals[joints[name].id] = _goal(name, joints[name], target).to_bytes(2, "little")
        if not goals:
            # The client drops keys that are not this channel's series, so an action
            # whose names do not match arrives empty.
            raise ValueError("the action names none of this arm's joints")
        self._bus().sync_write(ADDR_GOAL_POSITION, goals)

    def calibrate(self) -> None:
        """Calibrate interactively over the terminal, write the result to the servos and
        save it to ``calibration_fpath``.

        The torque goes off first. The swept joints are moved end to end and the wrist
        roll is held at its neutral roll; nothing is written until both are done, and
        then every setting the follower keeps on the servos is written with the
        calibration. Requires a connected arm.
        """
        transport = self._bus()
        print(f"\nCalibrating {self.id}.")
        input("Support the arm: its torque goes off when you press ENTER...")
        self._set_torque(False)
        print(
            "\nStep 1 of 2 - the joints.\n"
            "Move each of shoulder_pan, shoulder_lift, elbow_flex, wrist_flex and the gripper\n"
            "slowly to both of its end stops. Each joint's 0 degrees will be the middle of the\n"
            "travel recorded here. Press ENTER when every joint has been to both ends."
        )
        sweeps = sweep.sweep(self._read_raw, MIN_SWEEP_DEGREES)
        print("\nStep 2 of 2 - the wrist roll.")
        input("Turn the wrist roll to its neutral roll, where it should read 0, and press ENTER...")
        roll = sweep.retry(self._read_raw, "the servos")["wrist_roll"]
        offsets = sweep.retry(lambda: self._homing_offsets(transport), "the servos")

        joints = {
            name: _centred(
                name,
                sweeps[name].mid if name in sweeps else roll,
                sweeps[name].span if name in sweeps else TICKS_MAX,
                decode_homing_offset(offsets[name].to_bytes(2, "little")),
            )
            for name in MOTOR_NAMES
        }
        for name, joint in joints.items():
            self._write_eeprom(joint.id, _eeprom(name, joint))
        self.calibration = ArmCalibration(joints=joints)
        self.calibration.save(self.calibration_fpath)
        print(f"Calibration saved to {self.calibration_fpath}")

    def disconnect(self, *, disable_torque: bool = True) -> None:
        """Turn the torque off when ``disable_torque``, best effort, and close the bus.

        The arm ends disconnected whatever fails, including a bus adapter that has gone.
        """
        transport, self._transport = self._transport, None
        if transport is None:
            return
        try:
            if disable_torque:
                _set_torque(transport, False)
        except (BusError, OSError) as e:  # pyserial's SerialException is an OSError
            logger.warning(f"Could not turn the torque off: {e}")
        finally:
            try:
                transport.close()
            except OSError as e:
                logger.warning(f"Could not close {self.port} cleanly: {e}")
        logger.info(f"{self} disconnected")
