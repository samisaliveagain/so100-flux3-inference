# SO100 calibration recovery backup

Created: 2026-12-17T17:05:27.178982+00:00
Live register capture: 2026-12-17T17:05:44.499934+00:00
Robot ID: my_follower
USB serial: 575E003250
Serial path: /dev/serial/by-id/usb-1a86_USB_Single_Serial_575E003250-if00

## What was saved

- `lerobot-follower-calibration.json`: byte-for-byte copy of the active local follower file.
- `motor-eeprom-calibration.json`: fresh follower motor calibration readback for all six joints.
- `local/`: all currently found LeRobot calibration JSON files, including the leader file.
- `fresh-motor-snapshot/`: capture metadata, raw positions/goals, torque checks, and calibration.
- `previous-verified-snapshot-2026-12-16/`: separately dated earlier verified snapshot.
- `Makefile.local.reference`: current port, robot ID, camera definitions and normal follower defaults.
- `manifest.json`: original file paths, hashes, device identity, library versions and verification results.
- `SHA256SUMS`: checksums of the files in this folder.
- `read_motor_calibration.py` and `check_calibration.py`: read-only inspection tools, not restore tools.

The local follower calibration and fresh motor values match exactly. They also
match the preserved 16 December motor snapshot. Torque was zero on all six motors
before and after inspection. No torque, goal, calibration or other motor setting
was written. No inference process or GPU was started for this backup.

The motor backup covers the calibration registers used by LeRobot:
Homing_Offset, Min_Position_Limit and Max_Position_Limit. It is not a full EEPROM
byte image or firmware/PID backup. Motor IDs in the calibration structure are the
verified expected bus mapping; `drive_mode=0` is LeRobot's Feetech representation,
not an independently read drive-mode register. The leader file was copied locally;
the leader's motor EEPROM was not read.

## Joint mapping — preserve when restoring

| Joint | Motor ID | Model |
| --- | --- | --- |
| shoulder_pan | 1 | sts3215 |
| shoulder_lift | 2 | sts3215 |
| elbow_flex | 3 | sts3215 |
| wrist_flex | 4 | sts3215 |
| wrist_roll | 5 | sts3215 |
| gripper | 6 | sts3215 |

## Verify after extracting the ZIP

Open a WSL terminal in this extracted backup folder and run:

```bash
sha256sum -c SHA256SUMS
```

All entries should report OK. Extracted JSON files are portable; the manifest's
absolute source paths describe the original laptop and need not exist elsewhere.

## Restore procedure for a future recalibration

Restoration was NOT performed or physically tested while making this backup.

1. Stop the local follower/controller and prevent incoming inference commands.
   Support the arm and anything it holds before any torque release. Do not have
   another process using the serial bus while reading or restoring it.
2. Verify this archive and confirm it is this same arm, USB serial and motor-to-
   joint mapping. Do not copy calibration blindly to a replacement motor or arm.
3. Use a read-only check to compare the changed motor registers with
   `motor-eeprom-calibration.json`. Keep a separate copy of the changed state too.
4. If restoring EEPROM is necessary, with torque confirmed OFF, use LeRobot's
   `FeetechMotorsBus.write_calibration()` with the six saved MotorCalibration
   entries from `motor-eeprom-calibration.json`. This writes the saved homing
   offsets and min/max limits; it does not restore firmware or motor IDs.
   Do not run automatic recalibration, torque enable, or follower.connect() as
   a shortcut during this operation. Review and authorize that write separately.
5. Read back all three calibration registers for all six motors and require an
   exact match. Close the bus with `disconnect(disable_torque=False)` to avoid
   an unintended torque/configuration write while closing.
6. Restore the exact local follower bytes from `lerobot-follower-calibration.json`
   to this original location (or the matching robot ID on the new installation):

   `/home/samyak/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json`

   If only the local file changed and EEPROM still matches, the EEPROM write is
   unnecessary. Do not restore only the laptop file if motor registers differ.
   The leader file is separate; restoring it does not restore leader EEPROM.
7. Verify file and motor agreement once more before starting a follower. Existing
   goal values may have been set under another calibration; do not enable torque
   against an unreviewed old goal. Validate a known pose under supervision before
   a separately agreed motion/inference test. Restoring calibration does not
   guarantee task success or undo a physical motor/horn change.

## Read-only comparison command

From this backup folder on the current laptop, after the serial port is free:

```bash
/home/samyak/repoch-cookbook/.venv/bin/python check_calibration.py \
  --calibration lerobot-follower-calibration.json \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_575E003250-if00
```

This comparison does not write calibration or move the arm. It reports whether
current motor calibration matches the saved local file. No restore script runs
automatically when this folder is opened, checked or extracted.
