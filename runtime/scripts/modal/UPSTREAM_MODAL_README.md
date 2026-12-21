# Modal Inference (via Headscale)

Run lerobot inference for a Repoch robot on a Modal cloud GPU. The Modal
container joins your Headscale-managed tailnet on startup so it can reach the
Repoch server and exchange P2P traffic with robot/leader nodes running on your
own machines. The container runs its zenoh session in client mode and dials out
to the server's embedded rendezvous (port 7447); all node↔node traffic hairpins
through that session, so nothing needs to dial into the container.

The inference loop itself is the existing
`repoch_cookbook.controllers.inference.InferenceController` — this layer just
adds the image build, Tailscale plumbing, and a CLI suitable for `modal run`.

## What you need

- A Modal account (`pip install modal && modal token new`).
- A reachable Headscale server, with both:
  - the Repoch server's host on the headnet (so `REPOCH__SERVER_HOST` resolves
    over the tailnet),
  - your robot/leader processes on the headnet (their P2P traffic meets the
    Modal node at the server's zenoh rendezvous).
- A GPU on Modal (default: `A10G`).

## One-time setup

### 1. Mint a Headscale pre-auth key

On the Headscale server:

```bash
headscale preauthkeys create --user <user> --reusable --ephemeral
```

`--reusable` means one key can register many Modal containers; `--ephemeral`
means the registered nodes auto-expire so the headnet does not accumulate
zombies.

### 2. Create the Modal secrets

```bash
modal secret create repoch-headscale \
    TAILSCALE_AUTHKEY=<preauthkey> \
    HEADSCALE_LOGIN_SERVER=https://headscale.example.com

modal secret create repoch-server \
    REPOCH__SERVER_HOST=<headnet-host-or-magicdns> \
    REPOCH__SERVER_PORT=<server-port> \
    REPOCH__API_KEY=<api-key-if-server-requires-it>
```

`REPOCH__SERVER_HOST` must be reachable from the Modal container over the
headnet — typically your Headscale MagicDNS name for the host running
`repoch server`.

### 3. Headscale ACLs

The ACL policy loaded into Headscale must permit:

- the Modal container reaching `REPOCH__SERVER_HOST` on its HTTP port,
- the Modal container reaching `REPOCH__SERVER_HOST` on the zenoh rendezvous
  port (default `7447/tcp`).

The container only ever dials out (HTTP and the zenoh client session both reach
the server), so no inbound rules towards the container are required.

## Run

From the repository root:

```bash
modal run scripts/modal/inference.py \
    --repoch-model-id <repoch-model-id>
```

CLI flags mirror `repoch-inference` (see
`src/repoch_cookbook/controllers/inference.py`); series and camera names
default to what the checkpoint was trained with, so `--series` / `--cameras` are
only needed when the robot publishes them under different names. `--device` is fixed
to `cuda` inside the container; pick a different GPU class with `--gpu L4` /
`--gpu A100` etc.

Once the container is up and you see `Waiting for connections and first
observation…` in the Modal logs, wire up the P2P channels from a peer on the
same headnet, e.g.:

```bash
uv run python scripts/so101/connect_inference.py \
    --inference-name modal_inference \
    --robot-name so101 \
    --cameras wrist
```

`Ctrl+C` the `modal run` to terminate the container.

## Verifying end-to-end without real hardware

1. Bring up `repoch server` on a headnet host.
2. Start a sim follower locally (also on the headnet):
   `REPOCH__SERVER_HOST=<headnet-host> make mujoco-pick-cube`.
3. Run `modal run scripts/modal/inference.py --repoch-model-id <sim-model>`
   (add `--cameras` / `--series` only if the sim publishes different names than
   the model was trained on).
4. Watch Modal logs for: `Headscale IPv4: 100.x.y.z`, model download, then a
   steady inference rate.
5. Wire P2P with `uv run python scripts/sim_getting_started/connect_inference.py
   --inference-name modal_inference --robot-name mujoco_sim` and confirm the
   sim arm responds.

## Notes

- The first image build pulls ~2 GB of PyTorch wheels and the Tailscale binary;
  subsequent runs hit Modal's layer cache.
- The container uses Tailscale `userspace-networking`. HTTP egress (Repoch
  server, model downloads) goes through the local SOCKS5 proxy via standard
  `HTTP(S)_PROXY` env vars; the zenoh client session reaches the rendezvous
  through the same SOCKS5 proxy (via the repoch-client `socks_proxy` setting).
  Because the container only dials out, nothing needs to be forwarded inbound.
- If your Headscale server is significantly older than the Tailscale CLI
  installed in the image, pin the Tailscale version with an explicit `apt-get
  install tailscale=<version>` step in `inference.py` to avoid protocol skew.

## Inference over the cloud router (no tailnet)

`scripts/modal/inference_cloud.py` runs `InferenceController` on a Modal GPU as an ordinary client of the
cloud mesh: it enrols a device certificate with the API key and dials the router the server advertises, so
neither Headscale nor Tailscale is involved. It uses the `repoch_prod_api` secret
with `REPOCH__API_KEY` and runs as a leaf with no listener. This inference script
defaults to `app.repoch.com:443` and workspace `Repoch`; the secret can optionally
override `REPOCH__SERVER_HOST`, `REPOCH__SERVER_PORT`, and `REPOCH__WORKSPACE`.

```shell
modal run scripts/modal/inference_cloud.py --repoch-model-id <artefact-id> \
    --repoch-model-version step-010000 --arm-id right --series <prefixed,series,names> \
    --camera-source "left=320x240:h264 right=320x240:h264 top=640x480:h264" \
    --temporal-ensemble-coeff 0.01 --temporal-ensemble-horizon 20
```

`--repoch-model-version` takes a version number or a label, not a step.

- **Rate**: the controller runs at the fps the checkpoint was trained at (`train_config.json`); `--fps`
  overrides it, and a checkpoint that records none needs it.
- **Cameras**: `--camera-source NAME=WxH[:raw|jpeg|h264]` (space-separated here; repeat the flag for
  `repoch-inference`) declares each camera as the robot advertises it, so cameras of different sizes
  and codecs can feed one policy. `--camera-width`/`--camera-height`/`--camera-jpeg` set the same for
  every camera not named. The wiring only binds when the descriptors match exactly; the connect script
  logs what the robot advertises when one does not.
- **FLUX 3**: `MODAL_POLICY=flux3` builds the image that policy needs; see
  [FLUX 3 inference](../../guides/flux3_inference.md).
- **Action chunks**: per arm the controller offers `<prefix>actions` and `<prefix>action_chunk`, and
  sends chunks while the chunk channel is wired (otherwise one action per step, as before). A chunk
  is computed every `--replan-steps` control periods from the newest joint state and each camera's
  frame captured nearest it, cut to `--temporal-ensemble-horizon` steps. With
  `--temporal-ensemble-coeff` the robot ensembles overlapping chunks and a chunk is sent every step by
  default; without it the robot plays the newest chunk, cross-fading over `--blend-ms` (default 200),
  and a chunk is sent once per published chunk length by default, so the robot holds for about one
  round trip at each boundary; set `--replan-steps` a few steps lower to overlap chunks (above the
  length is refused). Zero leaves any of these at its default.
- **Stopping**: a stopped or crashed controller leaves the robot playing at most the rest of its newest
  chunk before it holds and hands back to the leader; unwiring the chunk channel (or stopping the
  scene) clears the robot's queue at once.
An organisation-owned device created by a `member` has been seen to connect but never appear as present (#1441).

## Streaming-dataloader training on a Modal GPU

`scripts/modal/stream_train.py` runs `repoch-stream-lerobot-train` on a Modal GPU against a
Repoch server reached over public HTTPS, with the client from the Repoch index and the cookbook from
this checkout. It needs no Tailscale: create a secret with the server and an API key once,

```shell
modal secret create repoch-prod-api \
    REPOCH__SERVER_HOST=<host> REPOCH__SERVER_PORT=443 \
    REPOCH__API_KEY=<key> REPOCH__WORKSPACE=<workspace-id>
```

then run one or more configs in a single container (150 steps each, uploads off unless a
config's args turn them on):

```shell
MODAL_GPU=H100 modal run scripts/modal/stream_train.py --recipe-id <recipe-id> \
    --configs '[{"tag": "act96", "args": ["--policy.type=act", "--image_size=[96,128]", "--batch_size=64"]}]'
```

`MODAL_CPUS` and `MODAL_MEMORY_MB` size the container (16 CPUs and 64 GB by default);
the asset cache persists in the `repoch-stream-train-cache` volume between runs. Unless a
config's args set them, the app passes `--clip_cache_gb` (a third of `MODAL_MEMORY_MB`) and
`--clip_cache_dir=/tmp/repoch-clips`, keeping the memory-mapped clips on local disk rather
than the volume.
