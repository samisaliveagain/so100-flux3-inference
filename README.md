# SO100 pick-and-place with FLUX 3 Action

Fine-tuned FLUX 3 Action inference on an SO100 arm, using two USB cameras,
Repoch for observations and action transport, and Modal for GPU inference.

**Step 9,500 worked well in my supervised physical setup.** The video below is
the demonstration I selected to share with this setup. This is a qualitative
result, not a measured success rate or a claim that this checkpoint is best
across different placements.

https://github.com/user-attachments/assets/be2d5465-cb53-4b53-ac72-1741ef22151b

35.32 seconds, rotated 90° left, original audio preserved. The inline player
uses a smaller full-length copy; the [higher-quality MP4 remains available](https://github.com/samisaliveagain/so100-flux3-inference/raw/refs/heads/main/media/so100-flux3-step9500-demo.mp4).

## Model and dataset

- [Complete FLUX fine-tuning archive](https://huggingface.co/Samisaliveagain/so100-flux3-pickplace-lora-full-run)
- [Step 9,500 checkpoint](https://huggingface.co/Samisaliveagain/so100-flux3-pickplace-lora-full-run/tree/main/checkpoints/step-009500)
- [SO100 source dataset](https://huggingface.co/datasets/Samisaliveagain/SO100_100-Demos_10-positions)

The archive contains all 20 checkpoints, from step 500 through step 10,000,
including raw and EMA adapters, processors and training state. Those Hugging
Face repositories are currently private: the links require access. This GitHub
repository contains no model weights, optimizer state or training videos.
The BFL base policy and shared encoders are separate dependencies.

## What is included

| Folder | Contents |
| --- | --- |
| `runtime/` | Cookbook Python package, Modal launchers, SO101-named follower used with the SO100, connection scripts, lockfile and relevant tests |
| `calibration/so100-2026-12-17/` | Exact local calibration files, fresh six-motor EEPROM calibration readback, checksums and restore notes |
| `docs/` | Hardware, setup, inference, recording and checkpoint details |
| `media/` | Rotated demonstration and preview |
| `extras/approach_offset/` | Disabled experimental correction relay; outside the documented inference route |
| `provenance/` | Source revision, file hashes, settings and video verification |
| `tools/` | CPU video-rotation helper |

## How I ran inference

Use the [complete setup and inference guide](docs/inference.md), including
authentication, USB attachment, calibration checks and Repoch connections.
These are the two main commands, run from `runtime/` in separate terminals.

**Local follower:**

```bash
make so101-follower \
  SO101_FOLLOWER_FLAGS='--robot-name so101 --hz 30 --chunk-start arrival --max-chunk-age 5 --max-step 15 --disable-torque-on-disconnect'
```

**Modal GPU:**

```bash
MODAL_POLICY=flux3 MODAL_TIMEOUT_MIN=20 uv run modal run scripts/modal/inference_cloud.py \
  --repoch-model-id 16e79560749244778ba28b893ae45719 \
  --repoch-model-version step-009500 \
  --base-model 78047a9b8be24afb9bc1e5d1af7e61e4 \
  --encoders-model 61f867fa830d4f0abd45c09ce6b46992 \
  --name modal_inference --camera-width 640 --camera-height 480 \
  --task 'Pick up the black object and place it in the paper cup.' \
  --policy-set 'num_inference_steps=8 guidance_scale=4 guidance_scale_action=1 inference_seed=42'
```

Repoch scene connections join those two processes and can record the follower's
camera, joint-position and issued-command streams. Starting the processes alone
does not create those connections. The included command-line connector is an
alternative for live wiring; see the guide before connecting it to hardware.

The artefact IDs above are the original private Repoch copies. A Hugging Face
repository ID cannot be substituted into `--repoch-model-id`; another account
needs access to these artefacts or must stage its own copies and replace the IDs.

## Hardware and calibration

See [hardware used](docs/hardware.md) and [calibration recovery](docs/calibration.md).
The saved calibration matched all six follower motors when read on 17 December
2026. Preserve both the local file and motor offsets/limits: restoring only one
side can change what a recorded joint angle means. This robot-specific backup
must be checked against the actual arm before use.

## Code and provenance

The runtime is a source snapshot of
[`soursop-robotics/repoch-cookbook`](https://github.com/soursop-robotics/repoch-cookbook),
base commit `0bbbc51b9855a5b6081c7d577d6102b5b4df5409`, including the local
inference diagnostics and steady-clock playback changes used in this workspace.
Runtime Python and shell files are preserved from that snapshot; these new
instructions describe the step-9,500 route. Historical guides are retained with
`UPSTREAM_` names where their settings differ.

The original package metadata retains `LicenseRef-Proprietary`; this repository
does not assign a new license to upstream software. Dependencies and BFL weights
retain their respective terms. No credentials or model parameters are included.
