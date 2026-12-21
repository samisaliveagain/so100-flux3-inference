#!/usr/bin/env bash
# One manually started diagnostic run, using the user's current model/settings.
set -euo pipefail
case "${1:-}" in
  run-1|run-2|run-3) diagnostic_label="$1" ;;
  *) printf 'Usage: bash scripts/modal/run_so100_diagnostic.sh run-1|run-2|run-3\n' >&2; exit 2 ;;
esac
COOKBOOK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$COOKBOOK_DIR"
printf 'Diagnostic %s: step-010000; 8 steps; guidance 4/1; seed 42.\n' "$diagnostic_label"
printf 'Capture first 12 predictions, at most 512 MiB of arrays. Capture limits do not stop motion.\n'
printf 'Modal maximum: 20 minutes including load/idle. Stop the run after the diagnostic sample, or sooner if motion is wrong.\n'
exec env MODAL_POLICY=flux3 MODAL_TIMEOUT_MIN=20 uv run modal run scripts/modal/inference_cloud.py \
  --repoch-model-id 16e79560749244778ba28b893ae45719 \
  --repoch-model-version step-010000 \
  --base-model 78047a9b8be24afb9bc1e5d1af7e61e4 \
  --encoders-model 61f867fa830d4f0abd45c09ce6b46992 \
  --name modal_inference --camera-width 640 --camera-height 480 \
  --task 'Pick up the black object and place it in the paper cup.' \
  --policy-set 'num_inference_steps=8 guidance_scale=4 guidance_scale_action=1 inference_seed=42' \
  --diagnostic-run "$diagnostic_label" --diagnostic-chunks 12 --diagnostic-mib 512
