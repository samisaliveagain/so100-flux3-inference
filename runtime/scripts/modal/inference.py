"""Run lerobot inference on Modal, joined to a Headscale-managed tailnet.

The container reuses :class:`repoch_cookbook.controllers.inference.InferenceController`
unmodified — the Modal layer is purely image build, Tailscale/Headscale plumbing,
and CLI glue.

Usage (from the cookbook directory)::

    modal run scripts/modal/inference.py \\
        --repoch-model-id <id> \\
        --cameras '{"wrist": {}}'

See ./README.md for one-time setup (Modal secrets + Headscale auth key).
"""

from __future__ import annotations

import os

import modal
from _common import build_image, headscale_secrets, modal_region, run_python_module

# Pick the GPU class at module load time so users can override without editing
# this file: `MODAL_GPU=L4 modal run scripts/modal/inference.py …`. Modal's
# `Function.with_options` would let us choose at call time, but it is only
# available in newer Modal releases.
GPU = os.environ.get("MODAL_GPU", "A10G")

app = modal.App("repoch-modal-inference", image=build_image())

# Persistent volume for the Repoch asset cache. ``prepare_artefact`` materialises
# each version under ``~/.cache/repoch/refs/`` from blobs it verifies by sha256 and
# tracks both in ``index.sqlite`` at the cache root, so the whole root is mounted
# rather than one directory under it: a refs tree without its index and its blobs
# is not a cache. Survives between runs.
model_cache = modal.Volume.from_name("repoch-model-cache", create_if_missing=True)


@app.function(
    gpu=GPU,
    timeout=4 * 60 * 60,
    region=modal_region(),
    volumes={"/root/.cache/repoch": model_cache},
    secrets=headscale_secrets(),
)
def run_inference(argv: list[str]) -> None:
    run_python_module("repoch_cookbook.controllers.inference", argv)


@app.local_entrypoint()
def main(
    repoch_model_id: str,
    name: str = "modal_inference",
    fps: float = 0.0,
    cameras: str = "{}",
    camera_map: str = "{}",
    arm_id: str = "",
    series: str = "",
    chunk_size: int = 0,
    temporal_ensemble_coeff: float = 0.0,
    replan_steps: int = 0,
    blend_ms: int = 0,
    verbose: bool = False,
):
    """Launch the inference controller on Modal.

    Args mirror ``repoch-inference``. ``device`` is forced to ``cuda`` because
    the Modal container always has a GPU. Override the GPU class via the
    ``MODAL_GPU`` env var (e.g. ``MODAL_GPU=L4 modal run …``); default A10G.
    Zero leaves a numeric flag to the controller's default (``fps``: the
    checkpoint's training fps; ``replan_steps``: 1 with an ensemble coefficient,
    else the published chunk length).
    """
    argv: list[str] = [
        "--repoch-model-id",
        repoch_model_id,
        "--name",
        name,
        "--device",
        "cuda",
        "--cameras",
        cameras,
        "--camera-map",
        camera_map,
    ]
    if arm_id:
        argv.append("--arm-id")
        argv.extend(arm_id.split())
    if series:
        argv.extend(["--series", series])
    if chunk_size:
        argv.extend(["--chunk-size", str(chunk_size)])
    if fps:
        argv.extend(["--fps", str(fps)])
    if temporal_ensemble_coeff:
        argv.extend(["--temporal-ensemble-coeff", str(temporal_ensemble_coeff)])
    if replan_steps:
        argv.extend(["--replan-steps", str(replan_steps)])
    if blend_ms:
        argv.extend(["--blend-ms", str(blend_ms)])
    if verbose:
        argv.append("--verbose")

    run_inference.remote(argv)
