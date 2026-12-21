# Provenance: records of this published setup

These files document which code, settings, hardware and video were shared.
They help reproduce or verify the setup. The inference scripts do not load
this folder, and it contains no model weights or authentication credentials.

| File | What it records |
| --- | --- |
| `source-snapshot.json` | Original cookbook repository and base commit, plus SHA-256 hashes for the 81 copied runtime files; notes that local changes are included |
| `inference-settings.json` | The documented step-9,500 checkpoint, prompt, seed, guidance, inference steps, Repoch artefact IDs, cameras and follower settings |
| `host-hardware.json` | Laptop model, CPU, GPUs, memory and Windows version queried for the hardware documentation |
| `video-verification.json` | Original/rotated video dimensions, duration, frame count and hashes; verifies the left rotation and unchanged encoded audio packets |
| `readme-video.json` | Native GitHub attachment URL, optimized video's size/hash and full duration, and the higher-quality MP4's repository path |
| `validation.json` | Publication checks and local CPU test result: 116 passed, four skipped; confirms no robot motion or live inference was started to prepare the package |

The settings identify the operator's reported working configuration. The video
does not independently prove its checkpoint identity, and the local test results
are code checks rather than a measured physical success rate. The calibration
backup itself is stored separately under `calibration/`.
