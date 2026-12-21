# Saved calibration

The backup in `calibration/so100-2026-12-17/` was captured from the original
arm on 17 December 2026. All six motor homing offsets and position limits matched
the active local follower file. Torque was off before and after the read; the
backup operation did not write motor settings or command movement.

| File | Meaning |
| --- | --- |
| `lerobot-follower-calibration.json` | Exact active local follower file |
| `motor-eeprom-calibration.json` | Fresh motor calibration readback |
| `local/teleoperators/so_leader/my_leader.json` | Local leader file; leader EEPROM was not read |
| `fresh-motor-snapshot/snapshot.json` | Capture time, readback, raw positions/goals and torque checks |
| `SHA256SUMS` | Hashes for the original backup contents |
| `RESTORE.md` | Recovery procedure for both motor and local calibration |

The follower file SHA-256 is
`bd24a0e35aff74af0ea4fccb34e7b1e310a16c3cdd9b44eae23be4ac72c58782`.
The hardware backup covers homing offset and minimum/maximum position limits;
it is not a full EEPROM byte image or firmware/PID backup.

Verify the saved files from the repository root:

```bash
cd calibration/so100-2026-12-17
sha256sum -c SHA256SUMS
```

With dependencies installed and no controller using the serial port, compare
the real arm with this file using the read-only inspector. From `runtime/`:

```bash
uv run python scripts/so101/check_calibration.py \
  --calibration ../calibration/so100-2026-12-17/lerobot-follower-calibration.json \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_575E003250-if00
```

This is not a restore command. Installing a local JSON file alone does not
restore motor offsets. Follow the saved `RESTORE.md` only after confirming the
same physical arm, motor IDs and torque state. Do not copy robot-specific
calibration blindly to another arm or a replacement motor. No automatic
calibration installation, EEPROM restoration or torque enabling is performed by
cloning or reading this repository.
