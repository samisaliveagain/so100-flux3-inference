# FLUX 3 inference on an SO-100 or SO101

Runs a FLUX 3 Action checkpoint on a Modal GPU and plays its predictions on an arm connected
to your machine. The checkpoint runs in the same inference controller, and the arm on the same
follower, as any other policy.

**Status: experimental.** This setup has not driven a real arm yet. Keep a physical stop
within reach.

The policy looks at the last eight ticks (joint positions, issued commands and both cameras)
and predicts 42 joint targets, 1.4 seconds of motion. The example below publishes the first
32 targets before planning again. The arm moves in bursts and holds its position while the
next ones are computed.

## 1. Set up

1. Calibrate the arm ([SO101 Setup](so101_setup.md)). Use the calibration the demonstrations
   were recorded with: joint angles mean something else under another one. When the follower
   reports a mismatch, press Enter to write that file's values to the motors.
2. Create the Modal secret `repoch_prod_api` with `REPOCH__API_KEY`
   ([Modal README](../scripts/modal/README.md)). The worker defaults to `app.repoch.com:443`
   and workspace `Repoch`. Optional secret fields can override the server and workspace;
   the selected workspace must be able to read the three artefacts below.
3. In `Makefile.local`, name the cameras `scene` and `wrist`, as the checkpoint does:

   ```makefile
   SO101_CAMERAS        = {"scene": {"index_or_path": 0, "fourcc": "MJPG"}, "wrist": {"index_or_path": 2, "fourcc": "MJPG"}}
   SO101_INFERENCE_NAME = modal_inference
   SO101_FOLLOWER_FLAGS = --hz 30 --chunk-start arrival --max-chunk-age 5 --max-step 2
   SO101_CONNECT_FLAGS  = --chunks --cameras scene,wrist
   ```

   Set the port and calibration ID for the actual arm. Camera `fourcc` controls local
   USB capture; the follower still publishes H.264 to Repoch. MJPG must be supported by
   the camera. The local SO-100 trial used `--max-step 15`; choose this explicitly when
   that larger per-command displacement is intended. `Makefile.local` is ignored by Git.

## 2. Run

Start the policy. This starts a paid A100, and it is billed until you stop it or
`MODAL_TIMEOUT_MIN` passes. The first run also builds the image and downloads about 26 GB of
weights, which are kept for later runs.

```bash
MODAL_POLICY=flux3 MODAL_TIMEOUT_MIN=20 uv run modal run scripts/modal/inference_cloud.py \
    --repoch-model-id 16e79560749244778ba28b893ae45719 \
    --repoch-model-version step-007500 \
    --base-model 78047a9b8be24afb9bc1e5d1af7e61e4 \
    --encoders-model 61f867fa830d4f0abd45c09ce6b46992 \
    --camera-width 640 --camera-height 480 \
    --task "Pick up the black object and place it in the paper cup." \
    --policy-set "num_inference_steps=4 guidance_scale=4 guidance_scale_action=1 inference_seed=42" \
    --temporal-ensemble-horizon 32
```

The adapter version above is pinned to step 7,500. Base and encoder artefacts default to
their latest version; pin those with `ID@VERSION`. `--temporal-ensemble-horizon 32`
publishes the first 32 of the 42 targets. It does not enable temporal ensembling by itself.
`guidance_scale` is video guidance; `guidance_scale_action` sets action guidance separately.

On the machine with the arm:

```bash
make so101-follower            # terminal 1
make so101-connect-inference   # terminal 2: the arm moves once this connects
```

`Ctrl+C` in terminal 2 stops the motion at once and the arm holds its position. `Ctrl+C` in
terminal 1 stops the follower and leaves the motors powered, so the arm stays up; support it
before cutting the power. Stop the Modal run as well, or it keeps costing.

To record, or to watch the cameras and joints live, wire the devices from a scene in the web app
instead of running `make so101-connect-inference`: the follower's `joint_positions`,
`issued_actions`, `camera_scene` and `camera_wrist` to the policy, and its `action_chunk` back.
Activating the scene starts the motion. Select the follower's four streams for recording; chunks
themselves cannot be recorded, and `issued_actions` holds what the arm was told.

## What protects the arm

| Follower flag | Effect |
|---|---|
| `--max-step 2.0` | A command is at most this far past the measured position (degrees, or percent for the gripper). A blocked joint is not pushed further |
| `--chunk-start arrival` | A chunk starts when it arrives. Without it every chunk has already expired by then and the arm never moves |
| `--max-chunk-age 5` | A chunk computed from an observation older than this many seconds is refused |

Targets are also kept to the calibrated travel. Nothing checks whether a prediction makes
sense, or whether the scene changed while it was being computed: the arm heads for a bad
target too, at the step limit.

## If nothing moves

- **Controller logs "No observation window"**: it needs half a second of unbroken joint
  positions and frames from both cameras. Check both cameras are connected.
- **Controller logs "No issued_actions received"** while the arm has been moving: the follower's
  `issued_actions` is not wired to the controller.
- **Follower logs "Refused chunk … old"**: the round trip is longer than `--max-chunk-age`.
- **Follower logs "Refused chunk … ended"**: it was started without `--chunk-start arrival`.

`--pause-ms 300` on the Modal command makes the policy wait for the arm to settle before it
looks again.
