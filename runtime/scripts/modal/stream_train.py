"""Benchmark or train with the streaming dataloader on a Modal GPU.

Runs ``repoch-stream-lerobot-train`` inside a Modal container against a Repoch server
reached over public HTTPS, with the client installed from the Repoch index and the cookbook from this checkout.
Usage (from the cookbook directory)::

    modal run scripts/modal/stream_train.py --recipe-id <id> --gpu H100 \\
        --configs '[{"tag": "act96", "args": ["--policy.type=act", "--image_size=[96,128]", "--batch_size=64"]}]'

Each config runs ``steps`` steps (or its own ``"steps"``) in the same container, one after
another, and the ``step:`` lines plus the mode/worker line are printed for each. A config
whose args carry ``--resume`` resumes the checkpoint they name under ``/root/outputs``
(a volume that persists between runs) and takes the recipe and policy from it. Needs a Modal secret
``repoch-prod-api`` with ``REPOCH__SERVER_HOST``, ``REPOCH__SERVER_PORT``,
``REPOCH__API_KEY`` and ``REPOCH__WORKSPACE``. Uploads and checkpoints are off unless
the config's args turn them on.
"""

from __future__ import annotations

import json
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
INDEX_SECRET = modal.Secret.from_name("repoch-prod-api", required_keys=["REPOCH__API_KEY"])

GPU = os.environ.get("MODAL_GPU", "H100")
CPUS = float(os.environ.get("MODAL_CPUS", "16"))
MEMORY_MB = int(os.environ.get("MODAL_MEMORY_MB", str(64 * 1024)))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .uv_pip_install("lerobot==0.4.4", "torch==2.8.0", "torchvision==0.23.0")
    .run_commands(
        f'uv pip install --system --extra-index-url "{INDEX}" {CLIENT_PINS}', secrets=[INDEX_SECRET]
    )
    .add_local_dir(
        str(COOKBOOK_SRC),
        "/opt/repoch-cookbook",
        copy=True,
        ignore=[".venv", "uv.lock", "outputs", "**/__pycache__"],
    )
    .run_commands("uv pip install --system --no-deps /opt/repoch-cookbook")
)

app = modal.App("repoch-stream-train", image=image)

# The asset cache (segments, index) survives between runs so a benchmark does not
# re-download the recipe every time.
asset_cache = modal.Volume.from_name("repoch-stream-train-cache", create_if_missing=True)
# Checkpoints and logs, so a later config or run can resume from them.
outputs = modal.Volume.from_name("repoch-stream-train-outputs", create_if_missing=True)


@app.function(
    gpu=GPU,
    cpu=CPUS,
    memory=MEMORY_MB,
    timeout=4 * 60 * 60,
    volumes={"/root/.cache/repoch": asset_cache, "/root/outputs": outputs},
    secrets=[
        modal.Secret.from_name(
            "repoch-prod-api", required_keys=["REPOCH__SERVER_HOST", "REPOCH__API_KEY"]
        )
    ],
)
def run_configs(
    recipe_id: str, configs: list[dict], steps: int, log_freq: int
) -> dict[str, list[str]]:
    import re
    import subprocess
    import sys

    import torch

    print(f"GPU: {torch.cuda.get_device_name(0)}; CPUs visible: {os.cpu_count()}", flush=True)
    results: dict[str, list[str]] = {}
    for cfg in configs:
        tag = cfg["tag"]
        # A resume config names its checkpoint in its args and takes the recipe, policy
        # and data settings from it, so those flags stay off its command line.
        resume = any(a.startswith("--resume") for a in cfg["args"])
        argv = [
            sys.executable,
            "-m",
            "repoch_cookbook.training.stream_lerobot_train",
            *(
                []
                if resume
                else [f"--recipe_id={recipe_id}", "--policy.push_to_hub=false", "--seed=1000"]
            ),
            f"--steps={cfg.get('steps', steps)}",
            f"--log_freq={log_freq}",
            "--upload_to_repoch=false",
            f"--output_dir=/root/outputs/{tag}",
            f"--job_name={tag}",
            *cfg["args"],
        ]
        if not any(a.startswith("--save_checkpoint") for a in cfg["args"]):
            argv.append("--save_checkpoint=false")
        # The model and batches sit outside the clip budget, and the sandbox may hide the
        # container's memory limit from the automatic one. /tmp is local disk; the client
        # cache is on the network volume, the wrong place for memory-mapped clips.
        defaults = {
            "--clip_cache_gb": f"{MEMORY_MB / 3 / 1024:.1f}",
            "--clip_cache_dir": "/tmp/repoch-clips",
        }
        for flag, value in defaults.items():
            if not any(a == flag or a.startswith(f"{flag}=") for a in cfg["args"]):
                argv.append(f"{flag}={value}")
        print(f"===== {tag}: {' '.join(cfg['args'])}", flush=True)
        proc = subprocess.run(argv, capture_output=True, text=True)
        lines = (proc.stdout + proc.stderr).splitlines()
        keep = [
            re.sub(r"^.*?(step:\d+ .*)$", r"\1", ln)
            for ln in lines
            if re.search(
                r"step:\d+ |clip access|Streaming dataset|Traceback|Error|Killed|WARNING - |"
                r"val/loss|held out|Resum|Sampler resumes",
                ln,
            )
            and "policies:Device" not in ln
        ]
        if proc.returncode != 0:
            keep.append(f"exit {proc.returncode}")
            keep.extend(lines[-15:])
        for ln in keep:
            print("  " + ln[:220], flush=True)
        results[tag] = keep
    asset_cache.commit()
    outputs.commit()
    return results


@app.local_entrypoint()
def main(recipe_id: str, configs: str, steps: int = 150, log_freq: int = 10, out: str = ""):
    parsed = json.loads(configs)
    results = run_configs.remote(recipe_id, parsed, steps, log_freq)
    if out:
        Path(out).write_text(json.dumps(results, indent=2))
        print(f"wrote {out}")
