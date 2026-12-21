"""Run the SO101 replay controller on Modal, joined to a Headscale-managed tailnet.

Mirrors :mod:`scripts.modal.inference` but invokes
:mod:`repoch_cookbook.controllers.so101.replay` instead — no model download,
no GPU, just a recorded ``actions`` stream replayed over P2P. Useful for
exercising the Modal + Headscale + P2P plumbing without paying for inference.

Note: no persistent volume is attached because replay does not download a
model. If you copy this file as a template for a new GPU-backed app, add
the model cache volume from ``inference.py``.

Usage (from the cookbook directory)::

    modal run scripts/modal/replay.py --session-id <recording_session_id>

See ./README.md for one-time setup (Modal secrets + Headscale auth key).
"""

from __future__ import annotations

import modal

from _common import build_image, headscale_secrets, modal_region, run_python_module

app = modal.App("repoch-modal-replay", image=build_image())


@app.function(
    timeout=4 * 60 * 60,
    region=modal_region(),
    secrets=headscale_secrets(),
)
def run_replay(argv: list[str]) -> None:
    run_python_module("repoch_cookbook.controllers.so101.replay", argv)


@app.local_entrypoint()
def main(
    session_id: str,
    name: str = "modal_replay",
    group: str = "actions",
    no_loop: bool = False,
    verbose: bool = False,
):
    """Launch the SO101 replay controller on Modal.

    Args mirror ``repoch-so101-replay``. The remote follower must already be
    running and reachable over the same Headscale tailnet for the action
    stream to land anywhere.
    """
    argv: list[str] = [
        "--session-id", session_id,
        "--name", name,
        "--group", group,
    ]
    if no_loop:
        argv.append("--no-loop")
    if verbose:
        argv.append("--verbose")

    run_replay.remote(argv)
