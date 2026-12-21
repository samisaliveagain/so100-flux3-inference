"""Compare a saved SO-100 calibration with EEPROM, without motor register writes.

Use --eeprom-json for an offline comparison, or --port for a live read.
The live path opens only the motor bus, never SOFollower.connect().
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
FIELDS = ("id", "drive_mode", "homing_offset", "range_min", "range_max")


def load_calibration(path: Path) -> dict:
    values = json.loads(path.read_text())
    if set(values) != set(JOINTS):
        raise ValueError(f"{path}: expected exactly six SO-100 joints")
    for name in JOINTS:
        row = values[name]
        if any(type(row.get(field)) is not int for field in FIELDS):
            raise ValueError(f"{path}: invalid calibration for {name}")
        if row["range_min"] >= row["range_max"]:
            raise ValueError(f"{path}: empty travel for {name}")
    return values


def compare(saved: dict, motor: dict) -> dict:
    differences = {
        name: {
            field: {"saved": saved[name][field], "eeprom": motor[name][field]}
            for field in FIELDS
            if saved[name][field] != motor[name][field]
        }
        for name in JOINTS
    }
    return {"match": not any(differences.values()), "differences": differences}


def deny_write(*_args, **_kwargs):
    raise RuntimeError("Motor register writes are blocked during calibration inspection")


def read_motor(port: Path, saved: dict) -> dict:
    # Refuse to share the bus with an existing controller. Read packets also need
    # exclusive serial access even though they do not command any motor movement.
    if not port.exists():
        raise ValueError(f"Serial device not present: {port}")
    owner = subprocess.run(["fuser", str(port.resolve())], capture_output=True, text=True)
    if owner.returncode == 0:
        raise ValueError("Serial port is in use; stop its controller before inspecting EEPROM")
    if owner.returncode != 1:
        raise RuntimeError("Could not check the serial-port owner")

    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(
        port=str(port),
        motors={
            name: Motor(saved[name]["id"], "sts3215",
                        MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
            for name in JOINTS
        },
        calibration={name: MotorCalibration(**saved[name]) for name in JOINTS},
    )
    for method in ("write", "sync_write", "write_calibration", "configure_motors",
                   "enable_torque", "disable_torque"):
        setattr(bus, method, deny_write)
    try:
        bus.connect()
        calibration = {name: asdict(value) for name, value in bus.read_calibration().items()}
        torque = {name: bus.read("Torque_Enable", name, normalize=False) for name in JOINTS}
        position = bus.sync_read("Present_Position", normalize=False)
        return {"motor_calibration": calibration, "torque": torque, "raw_position": position}
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=Path.home() /
                        ".cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--eeprom-json", type=Path, help="Previously saved EEPROM calibration JSON")
    source.add_argument("--port", type=Path, help="Live read only; no follower or inference starts")
    parser.add_argument("--output", type=Path, help="Save the comparison and readback to a new JSON file")
    args = parser.parse_args(argv)
    try:
        saved = load_calibration(args.calibration)
        if args.eeprom_json:
            data = {"motor_calibration": load_calibration(args.eeprom_json)}
        else:
            data = read_motor(args.port, saved)
        report = {
            "read_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(args.eeprom_json or args.port),
            "live_read": args.port is not None,
            "calibration_path": str(args.calibration),
            "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
            **compare(saved, data["motor_calibration"]), **data,
        }
        print("Calibration:", args.calibration)
        print("Source:", report["source"], "(live read)" if report["live_read"] else "(saved snapshot)")
        print("EEPROM matches saved file:", report["match"])
        for name, fields in report["differences"].items():
            if fields:
                print(name + ": " + ", ".join(
                    f"{field}: saved={v['saved']}, EEPROM={v['eeprom']}"
                    for field, v in fields.items()))
        if args.output:
            with args.output.open("x") as out:
                json.dump(report, out, indent=2)
                out.write("\n")
            print("Saved:", args.output)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Calibration inspection failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
