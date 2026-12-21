"""Read SO-100 registers without configuring motors, writing goals, or changing torque.

Run with the cookbook Python. Only --read-motors opens the serial port.
Stop other robot controllers before using --read-motors.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
BLOCKED = ("write", "sync_write", "_write", "_sync_write", "write_calibration",
           "configure_motors", "enable_torque", "disable_torque")


def deny_write(*args, **kwargs):
    raise RuntimeError("Motor writes are blocked by the calibration inspector")


def read_snapshot(bus):
    # Use the bus directly: SOFollower.connect() can configure/calibrate motors.
    # Guard disconnect too: LeRobot's default disconnect disables torque.
    for name in BLOCKED:
        setattr(bus, name, deny_write)
    disconnect = bus.disconnect
    bus.disconnect = lambda *args, **kwargs: disconnect(disable_torque=False)
    try:
        bus.connect()
        torque_before = {n: bus.read("Torque_Enable", n, normalize=False) for n in JOINTS}
        if any(torque_before.values()):
            raise RuntimeError("Torque is enabled. No settings changed; stop the robot controller before inspection.")
        calibration = {n: asdict(c) for n, c in bus.read_calibration().items()}
        positions = bus.sync_read("Present_Position", normalize=False)
        goals = {n: bus.read("Goal_Position", n, normalize=False) for n in JOINTS}
        torque_after = {n: bus.read("Torque_Enable", n, normalize=False) for n in JOINTS}
        calibration_after = {n: asdict(c) for n, c in bus.read_calibration().items()}
        if torque_before != torque_after or calibration != calibration_after:
            raise RuntimeError("Motor settings changed externally during inspection; snapshot rejected")
        if set(positions) != set(JOINTS) or set(calibration) != set(JOINTS):
            raise RuntimeError("Incomplete motor snapshot")
        return dict(calibration=calibration, raw_positions=positions, raw_goals=goals,
                    torque_before=torque_before, torque_after=torque_after)
    finally:
        if bus.is_connected:
            bus.disconnect()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read-motors", action="store_true", help="Open serial port for read-only inspection")
    parser.add_argument("--config", type=Path, default=ROOT / "act-runtime/config.json")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--port", help="Override the configured serial device")
    parser.add_argument("--output", type=Path, required=True, help="New snapshot directory; never overwritten")
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    calibration_path = args.calibration or (
        Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower" / f"{cfg['robot_id']}.json")
    saved_bytes = calibration_path.read_bytes()
    saved = json.loads(saved_bytes)
    if set(saved) != set(JOINTS):
        parser.error("Expected the six SO-100 calibration entries")
    if any(saved[n]["id"] != i for i, n in enumerate(JOINTS, 1)):
        parser.error("Expected SO-100 motor IDs 1 through 6 in the standard joint order")
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    port = args.port or cfg["port"]
    report = dict(captured_at_utc=datetime.now(timezone.utc).isoformat(),
                  laptop_calibration_path=str(calibration_path),
                  laptop_calibration_sha256=hashlib.sha256(saved_bytes).hexdigest(),
                  port=port, serial_device_present=Path(port).exists(),
                  hardware_read=False, motor_writes_allowed=False,
                  motor_command_sent=False, mode="offline_file_inspection")
    if args.read_motors:
        if not Path(port).exists():
            parser.error(f"Robot serial device unavailable: {port}. No robot connection attempted.")
        from lerobot.motors import Motor, MotorCalibration, MotorNormMode
        from lerobot.motors.feetech import FeetechMotorsBus
        motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper"
                           else MotorNormMode.DEGREES) for i, n in enumerate(JOINTS, 1)}
        bus = FeetechMotorsBus(port=port, motors=motors,
                              calibration={n: MotorCalibration(**v) for n, v in saved.items()})
        report.update(read_snapshot(bus))
        report.update(hardware_read=True, mode="live_read_only_register_inspection")
        report["differences"] = {
            n: {k: {"laptop": saved[n][k], "motor": report["calibration"][n][k]}
                for k in ("homing_offset", "range_min", "range_max")
                if saved[n][k] != report["calibration"][n][k]} for n in JOINTS}
        report["laptop_matches_motors"] = not any(report["differences"].values())
    if calibration_path.read_bytes() != saved_bytes:
        raise RuntimeError("Laptop calibration changed externally during inspection; snapshot rejected")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "laptop-calibration-backup.json").write_bytes(saved_bytes)
    (args.output / "snapshot.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["hardware_read"]:
        (args.output / "motor-calibration.json").write_text(json.dumps(report["calibration"], indent=2) + "\n")
    print(json.dumps({k: report[k] for k in (
        "mode", "hardware_read", "serial_device_present", "laptop_calibration_sha256")}, indent=2))
    if report["hardware_read"]:
        print("Laptop matches motor calibration:", report["laptop_matches_motors"])
        for n, diff in report["differences"].items():
            if diff:
                print(n, json.dumps(diff))
    print("Snapshot:", args.output / "snapshot.json")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Inspection stopped: {exc}", file=sys.stderr)
        sys.exit(1)
