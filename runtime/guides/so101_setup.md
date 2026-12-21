# SO101 Setup Guide

Set up an SO101 leader and follower arm pair for teleoperation and inference with Repoch.

## What You Need

- 2x SO101 arms (one leader, one follower) with Feetech STS3215 motors
- USB cables to connect both arms
- A webcam (optional, for recording and inference)
- Python >= 3.10 with [uv](https://docs.astral.sh/uv/) installed

## 1. Install

```bash
git clone https://github.com/soursop-robotics/repoch-cookbook
cd repoch-cookbook
uv sync
```

## 2. Find Your Serial Ports and Cameras

Plug in both arms and find their serial ports:

```bash
uv run lerobot-find-ports
```

This lists all connected motor controller boards. To figure out which port is leader vs follower, unplug one arm and run it again.

Find available camera indices:

```bash
uv run lerobot-find-cameras
```

## 3. Calibrate Both Arms

Each arm needs to be calibrated once. Calibration records the homing offset and range of motion for each motor and stores it in a JSON file at `~/.cache/huggingface/lerobot/calibration/`.

The `--id` you choose is a name for this specific arm — it determines the calibration filename. Use something descriptive (e.g. `left`, `black`, `desk_arm`). Both the leader and follower need their own calibration, and the `--id` you use here must match the `--id` you pass when running the arm later.

**Calibrate the follower arm:**

```bash
uv run lerobot-calibrate \
    --robot.type=so101_follower \
    --robot.port=/dev/ttyUSB1 \
    --robot.id=left
```

**Calibrate the leader arm:**

```bash
uv run lerobot-calibrate \
    --robot.type=so101_leader \
    --robot.port=/dev/ttyUSB0 \
    --robot.id=left
```

During calibration you'll be prompted to:

1. **Centre the arm** — move all joints to the middle of their range of motion and press Enter
2. **Sweep each joint** — move each joint (except wrist roll) through its full range so the system can record min/max positions

Calibration is saved automatically. You only need to recalibrate if you swap motors or physically modify the arm.

## 4. Configure Your Local Settings

```bash
cp config/Makefile.local.example Makefile.local
```

Edit `Makefile.local` with your ports and calibration IDs:

```makefile
SO101_LEADER_PORT   = /dev/ttyUSB0
SO101_FOLLOWER_PORT = /dev/ttyUSB1
SO101_ID            = left          # must match calibration --id
SO101_LEADER_NAME   = so101_leader
SO101_ROBOT_NAME    = so101
SO101_CAMERAS       = {"wrist": {"index_or_path": 0}}
```

> **Finding your camera index:** Run `uv run lerobot-find-cameras` to list available indices.

## 5. Run Teleop

The simplest way to test is single-process teleop — both arms and the P2P connection in one command:

```bash
make so101-teleop
```

Move the leader arm and the follower should mirror it. Press Ctrl+C to stop.

### Multi-Process Mode

For more flexibility, run each component separately (e.g. on different machines):

```bash
# Terminal 1: start the follower arm
make so101-follower

# Terminal 2: start the leader arm
make so101-leader

# Terminal 3: wire them together over P2P
make so101-connect-leader
```

In multi-process mode you can disconnect and reconnect controllers without restarting the robot. This is how you switch from teleop to inference.

## 6. Run Inference

To run a trained policy instead of the leader arm:

```bash
# Terminal 1: start the follower (if not already running)
make so101-follower

# Terminal 2: start the inference controller
make so101-inference

# Terminal 3: wire inference to the follower
make so101-connect-inference
```

This requires a trained model ID in your `Makefile.local`:

```makefile
SO101_REPOCH_MODEL_ID = your_model_id_here
INFERENCE_DEVICE      = mps    # or cuda, cpu
```

By default the policy sends one action per control step. To send whole action chunks, which
the follower plays on its own clock and so rides out network delay, set
`SO101_CONNECT_FLAGS = --chunks`. While a chunk plays, its targets are kept to the arm's
calibrated travel and to 2° past the measured position per command (`--max-step`), and
per-step actions are ignored. For a policy slower than the chunks it predicts, see
[FLUX 3 inference](flux3_inference.md).

## Troubleshooting

**"Permission denied" on serial port**
```bash
# Linux — add yourself to the dialout group
sudo usermod -aG dialout $USER
# Then log out and back in
```

**Calibration mismatch on startup**

If you see "Mismatch between calibration values in the motor", the motors have been reset since last calibration. You'll be prompted to recalibrate or use the existing file. If the arm hasn't been physically changed, pressing Enter to reuse the existing calibration is fine — it will re-write the values to the motors.

**Camera not found**

Run `uv run lerobot-find-cameras` and update `SO101_CAMERAS` in `Makefile.local` with the correct index.
