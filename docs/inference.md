# Reproducing the inference setup

The physical robot is an SO100. `so101` in the commands is the cookbook's
follower implementation and Repoch device name, not a claim that the arm is a
different model. This guide describes the native Repoch/Modal route.

## 1. Local software

Use WSL2/Linux, Python 3.10–3.13, `uv`, and the account-gated Repoch packages.
The recorded local environment uses the included `runtime/uv.lock` and
`runtime/pyproject.toml`. The cloud launcher builds its own pinned FLUX image.

From the clone:

```bash
cd runtime
uv sync --locked
```

The Repoch package index requires an installation credential. Configure the
index and local Repoch account using the normal Repoch login flow; the cookbook
supports `repoch login --configure-index`. If the first sync cannot authenticate,
configure the index using your existing Repoch CLI or account installation
instructions, then repeat the sync. Keep `.netrc`, API keys and token files local.

The cloud FLUX image pins LeRobot commit
`f6c0f192952d0dfe5a48805f9688711294461bff`, PyTorch
`2.11.0+cu128`, torchvision `0.26.0+cu128`, torchcodec `0.11.1+cpu`
and NATTEN `0.21.6+torch2110cu128`. The local follower stays on the
LeRobot/PyTorch versions in the lockfile. These environments have different roles.

## 2. USB devices and machine configuration

Keep a WSL terminal open. In Windows PowerShell, inspect current bus IDs:

```powershell
usbipd list
```

For each robot/camera device, use `usbipd bind --busid BUSID` once if it is
not shared (administrator PowerShell), then `usbipd attach --wsl --busid BUSID`.
The observed IDs were `1-2` and `6-2` for the cameras, `6-3` for the arm;
they can change after reconnection. These are three devices, not every USB
device on the computer. Verify in WSL:

```bash
lsusb
ls -l /dev/serial/by-id/ /dev/v4l/by-id/
```

From `runtime/`, copy the recorded non-secret settings as a starting point:

```bash
cp config/Makefile.so100-recorded.example Makefile.local
```

Review the serial path, calibration ID, scene/wrist camera identities and Repoch
workspace for the actual machine. `Makefile.local` is ignored by Git. The example
contains device identifiers, not credentials. The original workspace is `Repoch`.

Check the arm's calibration before starting a follower. See
[the calibration guide](calibration.md). Do not trigger recalibration just to
make a startup prompt disappear.

## 3. Modal and model access

Authenticate the local Modal CLI using your own account. The launcher expects a
Modal secret named `repoch_prod_api`, containing `REPOCH__API_KEY` for the Repoch
workspace. Set it in Modal's secret management UI; no key is included here.
Optional `REPOCH__SERVER_HOST`, `REPOCH__SERVER_PORT` and `REPOCH__WORKSPACE`
fields can override the default cloud endpoint and workspace.

This route uses `scripts/modal/inference_cloud.py`: it connects to the Repoch
cloud mesh directly. It does not need the legacy Headscale/Tailscale setup in
the historical `UPSTREAM_MODAL_README.md`.

The original Repoch artefacts are:

| Role | Artefact |
| --- | --- |
| Fine-tuned adapter | `16e79560749244778ba28b893ae45719`, version `step-009500` |
| BFL SO101 base policy | `78047a9b8be24afb9bc1e5d1af7e61e4` |
| Shared text/video encoders | `61f867fa830d4f0abd45c09ce6b46992` |

Your account must be able to read all three. Model files are cached in Modal's
`repoch-model-cache` volume. The complete Hugging Face fine-tuning archive is
linked from the main README, including the 9,500-step folder. That archive is
private and the CLI here resolves Repoch artefacts, not Hugging Face IDs.

## 4. Start the local follower and GPU process

Use the exact two commands in the [main README](../README.md), from `runtime/`.
The Modal command starts paid compute, with a 20-minute container timeout. The
FLUX image's default GPU is A100-80GB; `MODAL_GPU` can override it. The timeout
does not establish a fixed price or a robot-motion duration.

| Setting | This configuration |
| --- | --- |
| Checkpoint | `step-009500` |
| Prompt | Pick up the black object and place it in the paper cup. |
| Inference steps | 8 |
| Video / action guidance | 4 / 1 |
| Seed | 42 |
| Camera capture | Scene and wrist, 640×480, 30 FPS requested, MJPG USB capture |
| Follower sampling/playback target | 30 Hz |
| Chunk start | On arrival |
| Old-plan rejection | 5 seconds |
| Maximum target displacement from measured position per command | 15° for arm joints; 15 normalized points for gripper |
| Additional travel bounds | Existing calibrated joint limits |

The policy predicts 42 targets. This native command does not request the
32-target horizon override: it publishes the complete predicted chunk. Requested
sampling rates are not proof that every captured frame/sample has exact cadence.
Do not confuse inference steps (8 denoising steps) with action targets (42).

## 5. Repoch wiring and recording

In the Repoch scene, wire these channels:

| Source | Destination |
| --- | --- |
| `so101/joint_positions` | `modal_inference/joint_positions` |
| `so101/issued_actions` | `modal_inference/issued_actions` |
| `so101/camera_scene` | `modal_inference/camera_scene` |
| `so101/camera_wrist` | `modal_inference/camera_wrist` |
| `modal_inference/action_chunk` | `so101/action_chunk` |

Activate the action connection only with the operator ready: accepted chunks can
move the arm immediately. Use either scene-managed wiring or the command-line
connector, rather than duplicate competing connection management. The CLI option,
from another terminal in `runtime/`, is:

```bash
uv run python scripts/so101/connect_inference.py \
  --inference-name modal_inference --robot-name so101 \
  --cameras scene,wrist --chunks
```

For platform recording, select the follower's `joint_positions`,
`issued_actions`, `camera_scene` and `camera_wrist` streams in Repoch and start
recording before the attempt. The phone video in this repository is separate
from those camera streams. Process startup alone does not start a recording.

`issued_actions` contains the goal in force after follower limiting, sampled
alongside the encoders. It is not the raw model output. The GPU sends action
chunks; this runtime does not export predicted future image latents or video.

## 6. Stop

Stop/unwire the action source and stop the Modal process to end GPU usage.
The follower can hold its last goal while the source is absent; no incoming
chunks is not a torque release. This documented follower command disables torque
on disconnect, so support the arm and anything held before stopping the follower.
Keep the physical stop available during a supervised trial.

## Diagnostics and timing

Optional diagnostic flags are documented in
`runtime/guides/so100_flux3_diagnostic_runs.md`. For the checkpoint above, add the
flags directly to the same commands if needed, rather than assuming a historical
helper's checkpoint is the same. Diagnostics are off in the main README commands.

The included follower uses a steady local playback clock so a wall-clock
correction does not rewind a chunk. This affects timing, not the learned targets
or calibration. See `runtime/guides/so100_clock_handling.md` for the original
investigation; references to private workspace logs are historical provenance.

The disabled relay in `extras/approach_offset/` is experimental and has no fitted
correction. It is not part of this documented inference wiring.
