"""What a FLUX 3 Action checkpoint needs beyond any other LeRobot policy.

The checkpoint is a LoRA adapter. Its base policy, and the video and text encoders that
policy is frozen with, are separate Repoch artefacts:

    base       ``config.json`` and ``model.safetensors`` at the top level
    encoders   ``video_vae.safetensors`` and a ``text_encoder/`` directory

Needs the LeRobot release that has the ``flux3`` policy (0.6; see ``scripts/modal``).
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

POLICY_TYPE = "flux3"
ADAPTER_CONFIG = "adapter_config.json"


def parse_model_ref(ref: str) -> tuple[str, int | str]:
    """``(artefact id, version)`` of ``ID[@VERSION]``: a number, a label, or ``latest``."""
    artefact_id, _, version = ref.partition("@")
    if not artefact_id:
        raise ValueError(f"{ref!r}: expected ID[@VERSION]")
    return artefact_id, int(version) if version.isdigit() else version or "latest"


def prepare_flux3(
    repoch, policy_cfg, checkpoint_dir: Path, *, base: str | None, encoders: str | None
) -> Path:
    """Download the base policy and encoders and point the checkpoint at them.

    ``base`` and ``encoders`` are ``ID[@VERSION]`` artefact references. Sets the encoder
    paths on ``policy_cfg`` and returns the directory to load the policy from: a view of
    ``checkpoint_dir`` whose adapter names the downloaded base, since the one it was saved
    with is a path on the training machine. The cached checkpoint is not modified.

    Raises ``ValueError`` when a reference is missing or an artefact lacks its files.
    """
    if not (base and encoders):
        raise ValueError("A FLUX 3 checkpoint needs --base-model and --encoders-model")
    if not (checkpoint_dir / ADAPTER_CONFIG).is_file():
        raise ValueError(f"FLUX 3 checkpoint has no {ADAPTER_CONFIG}: expected a LoRA adapter")
    base_dir = _fetch(repoch, base, ("config.json", "model.safetensors"))
    encoders_dir = _fetch(repoch, encoders, ("video_vae.safetensors", "text_encoder/config.json"))

    policy_cfg.video_vae_id = str(encoders_dir / "video_vae.safetensors")
    policy_cfg.text_encoder_id = str(encoders_dir / "text_encoder")
    policy_cfg.use_peft = True

    view = Path(tempfile.mkdtemp(prefix="flux3-checkpoint-"))
    for item in checkpoint_dir.iterdir():
        if item.name != ADAPTER_CONFIG:
            (view / item.name).symlink_to(item.resolve())
    adapter = json.loads((checkpoint_dir / ADAPTER_CONFIG).read_text())
    adapter.update(base_model_name_or_path=str(base_dir), revision=None)
    (view / ADAPTER_CONFIG).write_text(json.dumps(adapter, indent=2))
    return view


def _fetch(repoch, ref: str, expected: tuple[str, ...]) -> Path:
    artefact_id, version = parse_model_ref(ref)
    directory, version_id = repoch.artefacts.prepare_artefact(
        artefact_id, version=version, refresh=False
    )
    missing = [name for name in expected if not (directory / name).is_file()]
    if missing:
        raise ValueError(f"Artefact {artefact_id} version {version} has no {', '.join(missing)}")
    logger.info("Using version %s of artefact %s", version_id, artefact_id)
    return directory
