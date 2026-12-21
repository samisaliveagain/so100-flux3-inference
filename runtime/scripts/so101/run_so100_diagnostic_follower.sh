#!/usr/bin/env bash
# Same port, calibration ID, cameras, rate and limits as the inspected follower.
# Stop the existing follower with the arm supported before using this launcher.
set -euo pipefail
COOKBOOK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$COOKBOOK_DIR"
printf 'Diagnostic follower: same inspected port/cameras, my_follower, 30 Hz, arrival start, 5 s maximum chunk age, 15-degree step limit.\n'
printf 'Use one follower for the three diagnostic runs. Do not start it alongside the existing follower.\n'
exec env PYTHONPATH="$COOKBOOK_DIR/src${PYTHONPATH:+:$PYTHONPATH}" uv run python -m repoch_cookbook.robots.so101.follower \
  --port /dev/serial/by-id/usb-1a86_USB_Single_Serial_575E003250-if00 \
  --id my_follower --robot-name so101 --hz 30 \
  --cameras '{"scene":{"index_or_path":"/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0","width":640,"height":480,"fps":30,"fourcc":"MJPG"},"wrist":{"index_or_path":"/dev/v4l/by-id/usb-Generic_USB_Camera_200901010001-video-index0","width":640,"height":480,"fps":30,"fourcc":"MJPG"}}' \
  --chunk-start arrival --max-chunk-age 5 --max-step 15 \
  --disable-torque-on-disconnect \
  --diagnostic-dir "$COOKBOOK_DIR/training/inference-diagnostics/follower"
