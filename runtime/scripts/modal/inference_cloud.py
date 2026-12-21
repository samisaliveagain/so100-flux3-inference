"""Run lerobot inference on a Modal GPU as an ordinary client of the Repoch cloud mesh.

The container enrols for a device certificate with the API key, dials the cloud router
the server advertises and serves ``InferenceController`` over P2P, so no tailnet is
involved. It runs as a leaf with no listener: nothing can dial into a Modal container.
Usage (from the cookbook directory)::

    modal run scripts/modal/inference_cloud.py --repoch-model-id <artefact-id> \\
        --repoch-model-version 10000

Needs the Modal secret ``repoch_prod_api`` with ``REPOCH__API_KEY``. The server defaults
to app.repoch.com:443 and the workspace to Repoch; the corresponding REPOCH__ settings
in the secret can override these defaults. Wire the controller to a robot from the web
app's Devices page; ``Ctrl+C`` stops the container.

``MODAL_POLICY=flux3`` builds the image FLUX 3 Action needs instead, on an A100
(``guides/flux3_inference.md``). ``MODAL_GPU`` picks another GPU and ``MODAL_TIMEOUT_MIN``
how long the container may run (default 240 minutes), idle or not.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if modal.is_local():
    from importlib.metadata import version

    COOKBOOK_SRC = HERE.parents[1]
    CLIENT_PINS = f"repoch-client=={version('repoch-client')} repoch-zenoh=={version('repoch-zenoh')}"
else:
    COOKBOOK_SRC = HERE
    CLIENT_PINS = ""
# The client and its patched zenoh transport come from the Repoch index at the versions
# installed locally, so the image runs what the cookbook was locked against.
INDEX = "https://__token__:$REPOCH__API_KEY@app.repoch.com/api/pypi/simple/"
REPOCH_SECRET_NAME = "repoch_prod_api"
INDEX_SECRET = modal.Secret.from_name(REPOCH_SECRET_NAME, required_keys=["REPOCH__API_KEY"])

POLICY = os.environ.get("MODAL_POLICY", "default")
GPU = os.environ.get("MODAL_GPU", "A100-80GB" if POLICY == "flux3" else "A10G")
TIMEOUT_MIN = int(os.environ.get("MODAL_TIMEOUT_MIN", "240"))


def policy_image(policy: str) -> modal.Image:
    """The Python, torch and LeRobot ``policy`` runs on, before the client and cookbook."""
    apt = ("git", "ffmpeg", "libgl1", "libglib2.0-0")
    if policy == "default":
        return (
            modal.Image.debian_slim(python_version="3.11")
            .apt_install(*apt)
            .uv_pip_install("lerobot==0.4.4", "torch==2.8.0", "torchvision==0.23.0")
        )
    if policy == "flux3":
        # One set: natten, which the video encoder needs, is built per torch version.
        return (
            modal.Image.debian_slim(python_version="3.12")
            .apt_install(*apt, "build-essential")
            .uv_pip_install(
                "torch==2.11.0+cu128",
                "torchvision==0.26.0+cu128",
                "torchcodec==0.11.1+cpu",
                "natten==0.21.6+torch2110cu128",
                "lerobot[flux3,peft,diffusion] @ git+https://github.com/huggingface/lerobot.git"
                "@f6c0f192952d0dfe5a48805f9688711294461bff",
                find_links="https://whl.natten.org/",
                extra_options="--extra-index-url https://download.pytorch.org/whl/cu128 "
                "--extra-index-url https://download.pytorch.org/whl/cpu "
                "--index-strategy unsafe-best-match",
            )
        )
    raise ValueError(f"MODAL_POLICY={policy!r}: expected 'default' or 'flux3'")


image = (
    policy_image(POLICY)
    .run_commands(
        f'uv pip install --system --extra-index-url "{INDEX}" {CLIENT_PINS}', secrets=[INDEX_SECRET]
    )
    .add_local_dir(
        str(COOKBOOK_SRC),
        "/opt/repoch-cookbook",
        copy=True,
        ignore=[".venv", "uv.lock", "outputs", "**/__pycache__",
                "training/inference-diagnostics", "training/inference-diagnostics/**"],
    )
    .run_commands("uv pip install --system --no-deps /opt/repoch-cookbook")
    # Check imports in the actual image before allocating the inference GPU.
    # --help exits before authentication, weight downloads or model creation.
    .run_commands("python -m repoch_cookbook.controllers.inference --help")
)

app = modal.App("repoch-cloud-inference", image=image)

# Downloaded checkpoints and the client's index, kept between runs.
model_cache = modal.Volume.from_name("repoch-model-cache", create_if_missing=True)


@app.function(
    gpu=GPU,
    timeout=TIMEOUT_MIN * 60,
    volumes={"/root/.cache/repoch": model_cache},
    secrets=[
        modal.Secret.from_name(
            REPOCH_SECRET_NAME, required_keys=["REPOCH__API_KEY"]
        )
    ],
)
def run_inference(argv: list[str]) -> None:
    import subprocess
    import sys

    env = {
        "REPOCH__SERVER_HOST": "app.repoch.com",
        "REPOCH__SERVER_PORT": "443",
        "REPOCH__WORKSPACE": "Repoch",
        **os.environ,
        "REPOCH__P2P__ZENOH__MODE": "client",
        "REPOCH__P2P__ZENOH__MESH_DIRECT_LINKS": "false",
    }
    print(f"Launching: repoch_cookbook.controllers.inference {' '.join(argv)}", flush=True)
    # Commit completed sidecars while the controller runs, so Ctrl+C or a timeout
    # need not lose every trace. A hard kill can still leave the last file incomplete.
    diagnostic = "--diagnostic-dir" in argv
    from threading import Event, Thread

    stop_commit = Event()

    def commit_loop():
        while not stop_commit.wait(5):
            try:
                model_cache.commit()
            except Exception as error:
                print(f"Diagnostic volume commit failed: {type(error).__name__}", flush=True)

    committer = Thread(target=commit_loop, daemon=True) if diagnostic else None
    if committer:
        committer.start()
    try:
        subprocess.run(
            [sys.executable, "-m", "repoch_cookbook.controllers.inference", *argv],
            env=env,
            check=True,
        )
    finally:
        stop_commit.set()
        if committer:
            committer.join(timeout=10)
            try:
                model_cache.commit()
            except Exception as error:
                print(f"Final diagnostic volume commit failed: {type(error).__name__}", flush=True)


def download_diagnostics(remote_dir: str, local_dir: Path) -> int:
    """Fetch only this run's bounded sidecars, without allocating a GPU."""
    from pathlib import PurePosixPath
    from modal.volume import FileEntryType
    import hashlib
    import json

    remote = PurePosixPath(remote_dir.strip("/"))
    entries = [e for e in model_cache.iterdir(str(remote), recursive=True)
               if e.type == FileEntryType.FILE and not e.path.endswith(".tmp")]
    if not entries:
        raise ValueError("No committed diagnostic files found yet")
    if len(entries) > 1024 or sum(e.size for e in entries) > 1024**3:
        raise ValueError("Diagnostic download exceeds 1024 files or 1 GiB")
    local_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        relative = PurePosixPath(entry.path.lstrip("/")).relative_to(remote)
        path = (local_dir / str(relative)).resolve()
        if not path.is_relative_to(local_dir.resolve()):
            raise ValueError("Diagnostic path escapes destination")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".download")
        size = 0
        with temporary.open("wb") as out:
            for block in model_cache.read_file(entry.path):
                size += len(block)
                if size > entry.size:
                    raise ValueError("Diagnostic file grew during download; retry after stop")
                out.write(block)
        if size != entry.size:
            raise ValueError("Incomplete diagnostic download")
        temporary.replace(path)
    verified = 0
    incomplete = []
    for path in local_dir.rglob("chunk-*.json"):
        description = json.loads(path.read_text())
        arrays = path.with_suffix(".npz")
        if not arrays.exists():
            incomplete.append(str(path))
            continue
        digest = hashlib.sha256()
        with arrays.open("rb") as source:
            for block in iter(lambda: source.read(1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != description.get("npz_sha256"):
            raise ValueError(f"Diagnostic hash mismatch: {arrays.name}")
        if description.get("array_budget_exceeded"):
            incomplete.append(str(path))
        else:
            verified += 1
    for path in local_dir.rglob("chunk-*.npz"):
        if not path.with_suffix(".json").exists():
            incomplete.append(str(path))
    print(f"Diagnostic retrieval: {verified} hash-verified snapshots; {len(incomplete)} incomplete snapshots", flush=True)
    if not verified:
        print("No complete prediction snapshots retrieved; inspect logs before another run.", flush=True)
    return len(entries)


@app.local_entrypoint()
def main(
    repoch_model_id: str,
    repoch_model_version: str = "latest",
    name: str = "modal_inference",
    fps: float = 0.0,
    cameras: str = "{}",
    camera_map: str = "{}",
    arm_id: str = "",
    series: str = "",
    camera_width: int = 0,
    camera_height: int = 0,
    camera_jpeg: bool = False,
    camera_source: str = "",
    chunk_size: int = 0,
    temporal_ensemble_coeff: float = 0.0,
    temporal_ensemble_horizon: int = 0,
    replan_steps: int = 0,
    blend_ms: int = 0,
    pause_ms: int = 0,
    task: str = "",
    policy_set: str = "",
    base_model: str = "",
    encoders_model: str = "",
    diagnostic_run: str = "",
    diagnostic_chunks: int = 12,
    diagnostic_mib: int = 512,
    verbose: bool = False,
):
    """Launch the inference controller; args mirror ``repoch-inference``.

    Zero leaves a numeric flag to the controller's default (``fps``: the checkpoint's
    training fps; ``replan_steps``: 1 with an ensemble coefficient, else the published
    chunk length). ``camera_source`` takes space-separated ``NAME=WxH[:codec]`` specs,
    and ``policy_set`` space-separated ``NAME=VALUE`` ones.
    """
    argv = [
        "--repoch-model-id",
        repoch_model_id,
        "--repoch-model-version",
        repoch_model_version,
        "--name",
        name,
        "--device",
        "cuda",
        "--cameras",
        cameras,
        "--camera-map",
        camera_map,
    ]
    diagnostic_id = ""
    if diagnostic_run:
        import re
        from uuid import uuid4

        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", diagnostic_run):
            raise ValueError("diagnostic-run must be a short label containing letters, digits, _ or -")
        if not 1 <= diagnostic_chunks <= 64 or not 1 <= diagnostic_mib <= 2048:
            raise ValueError("diagnostic limits: 1..64 chunks and 1..2048 MiB")
        diagnostic_id = f"{diagnostic_run}-{uuid4().hex[:8]}"
        argv.extend(["--diagnostic-dir", f"/root/.cache/repoch/diagnostics/{diagnostic_id}",
                     "--diagnostic-chunks", str(diagnostic_chunks),
                     "--diagnostic-mib", str(diagnostic_mib)])
        print(f"Diagnostic volume directory: diagnostics/{diagnostic_id}", flush=True)
    if arm_id:
        argv.append("--arm-id")
        argv.extend(arm_id.split())
    if series:
        argv.extend(["--series", series])
    if camera_width:
        argv.extend(["--camera-width", str(camera_width)])
    if camera_height:
        argv.extend(["--camera-height", str(camera_height)])
    if camera_jpeg:
        argv.append("--camera-jpeg")
    for spec in camera_source.split():
        argv.extend(["--camera-source", spec])
    if fps:
        argv.extend(["--fps", str(fps)])
    if chunk_size:
        argv.extend(["--chunk-size", str(chunk_size)])
    if temporal_ensemble_coeff:
        argv.extend(["--temporal-ensemble-coeff", str(temporal_ensemble_coeff)])
    if temporal_ensemble_horizon:
        argv.extend(["--temporal-ensemble-horizon", str(temporal_ensemble_horizon)])
    if replan_steps:
        argv.extend(["--replan-steps", str(replan_steps)])
    if blend_ms:
        argv.extend(["--blend-ms", str(blend_ms)])
    if pause_ms:
        argv.extend(["--pause-ms", str(pause_ms)])
    if task:
        argv.extend(["--task", task])
    for setting in policy_set.split():
        argv.extend(["--policy-set", setting])
    if base_model:
        argv.extend(["--base-model", base_model])
    if encoders_model:
        argv.extend(["--encoders-model", encoders_model])
    if verbose:
        argv.append("--verbose")
    try:
        run_inference.remote(argv)
    finally:
        if diagnostic_id:
            local = HERE.parents[1] / "training/inference-diagnostics" / diagnostic_id / "gpu"
            try:
                count = download_diagnostics(f"diagnostics/{diagnostic_id}", local)
                print(f"Downloaded {count} diagnostic files to {local}", flush=True)
            except Exception as error:
                print(f"Diagnostic download incomplete ({type(error).__name__}). Retry without starting inference:", flush=True)
                print(f"  modal volume get repoch-model-cache diagnostics/{diagnostic_id} {local}", flush=True)
