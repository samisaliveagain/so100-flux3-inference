# Hardware used

## Robot and cameras

| Component | Recorded setup |
| --- | --- |
| Robot | SO100 follower arm, mounted to the tabletop |
| Motor mapping | Six STS3215 motors: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper; IDs 1–6 respectively |
| USB serial adapter | USB-Enhanced-SERIAL CH343, USB VID:PID `1a86:55d3` |
| Arm USB serial identity | `575E003250` |
| Scene camera | Sonix USB 2.0 camera, VID:PID `0c45:6366`, serial `SN0001` |
| Wrist camera | Generic USB camera, VID:PID `0bda:5844`, serial `200901010001` |
| Camera configuration | Each requests 640×480, 30 FPS, MJPG local capture |
| Manipulated object | Black tabletop object shown in the demonstration |
| Destination | Paper cup shown in the demonstration |

The original stable device paths are preserved in
`runtime/config/Makefile.so100-recorded.example`. Retail camera model names and
power-supply ratings were not recorded, so they are not inferred here.

## Local host and cloud

| Component | Recorded setup |
| --- | --- |
| Laptop | ASUS TUF Gaming A14, `FA401UU_FA401UU` |
| CPU | AMD Ryzen 7 8845HS with Radeon 780M Graphics |
| Laptop GPUs | NVIDIA GeForce RTX 4050 Laptop GPU and AMD Radeon 780M Graphics |
| System memory | 16 GB class; Windows reports 16,422,875,136 physical bytes |
| Host OS | Windows 11 Home Single Language |
| Robot interface environment | WSL2/Linux |
| Model inference | Modal cloud GPU, configured through `MODAL_POLICY=flux3` |
| Default cloud GPU | A100-80GB in the included launcher; `MODAL_GPU` can override this |
| Transport / recording | Repoch cloud mesh and scene recording |

The laptop hardware was queried on 21 December 2026; the machine-readable result
is in `provenance/host-hardware.json`. The cloud GPU row describes the launcher
configuration, rather than a GPU measurement recovered from this phone clip.
The laptop's RTX 4050 is not the GPU selected by the documented Modal command.

## Keep the visual setup consistent

The calibration and policy coordinates belong to this particular arm. Camera
placement and the `scene`/`wrist` mapping are also inputs to the policy: a rotated,
swapped or moved inference camera changes what the model sees. The 90° rotation
of the shared phone video is presentation only; no policy camera image or model
input was rotated while preparing this repository.
