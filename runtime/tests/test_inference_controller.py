"""The inference controller around small, randomly initialised policies (CPU, no mesh).

The FLUX 3 tests need the LeRobot release that has the policy (see ``scripts/modal``) and
are skipped without it; the rest run on either release.

Run from the repo root: ``uv run pytest tests``.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import make_pre_post_processors
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repoch_cookbook.controllers import inference  # noqa: E402

JOINTS = [f"joint_{i}.pos" for i in range(6)]
T0 = 1_000_000_000
HEIGHT, WIDTH = 64, 96


class _Chunks:
    def __init__(self):
        self.sent = []

    def send(self, chunk, timestamp_us=None):
        self.sent.append(chunk)


def features(*cameras):
    inputs = {
        f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, HEIGHT, WIDTH))
        for c in cameras
    }
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (6,))
    return {
        "input_features": inputs,
        "output_features": {"action": PolicyFeature(FeatureType.ACTION, (6,))},
    }


def controller(monkeypatch, model_dir, artefacts=None, **config):
    monkeypatch.setattr(inference, "Repoch", lambda: SimpleNamespace(artefacts=artefacts))
    monkeypatch.setattr(
        inference, "prepare_lerobot_model", lambda *a, **k: (model_dir, "version-id")
    )
    return inference.InferenceController(
        inference.InferenceConfig(repoch_model_id="m", device="cpu", **config)
    )


def observe(control, *, camera, ticks=60, start=T0):
    """A steady second or two of joints and frames, through the controller's own handlers."""
    joints = control._make_obs_handler(None)
    frames = control._make_camera_handler(camera)
    for i in range(ticks):
        t = start + i * 20_000
        joints(SimpleNamespace(timestamp_us=t, data=dict.fromkeys(JOINTS, 0.5)))
        image = np.full((HEIGHT, WIDTH, 3), i, dtype=np.uint8)
        frames(SimpleNamespace(timestamp_us=t, data=image))
    return start + (ticks - 1) * 20_000


# --- ACT: a policy that predicts from the newest observation -----------------------


@pytest.fixture
def act_dir(tmp_path):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    cfg = ACTConfig(
        **features("top"),
        chunk_size=5,
        n_action_steps=5,
        dim_model=32,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        pretrained_backbone_weights=None,
        device="cpu",
        push_to_hub=False,
    )
    stats = {"mean": torch.zeros(6), "std": torch.ones(6)}
    image_stats = {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)}
    pre, post = make_pre_post_processors(
        cfg,
        dataset_stats={
            "observation.state": stats,
            "action": stats,
            "observation.images.top": image_stats,
        },
    )
    for saved in (ACTPolicy(cfg), pre, post):
        saved.save_pretrained(tmp_path / "pretrained_model")
    return tmp_path


def test_act_sends_steps_and_chunks(monkeypatch, act_dir):
    control = controller(
        monkeypatch, act_dir, series=JOINTS, fps=30, camera_names=["wrist"], task="ignored"
    )
    newest = observe(control, camera="wrist")
    steps, chunks = _Chunks(), _Chunks()

    control._send_step({"": steps})
    assert list(steps.sent[0]) == JOINTS
    assert control._send_chunk({"": chunks}, 1)
    assert chunks.sent[0].t0_us == newest
    assert all(len(v) == 5 for v in chunks.sent[0].series.values())


def test_settings_the_policy_does_not_have_are_refused(monkeypatch, act_dir):
    with pytest.raises(ValueError, match="guidance_scale"):
        controller(monkeypatch, act_dir, policy_settings={"guidance_scale": 3.0})


# --- FLUX 3: a LoRA adapter conditioned on past ticks ------------------------------


class _Encoder(nn.Module):
    def forward_bucketed(self, text, *, fixed_length=None):
        seed = torch.Generator().manual_seed(sum(map(ord, text)))
        return torch.randn(1, fixed_length, 32, generator=seed).to(torch.bfloat16)


class _Vae:
    module = nn.Identity()

    def encode_task(self, video):
        video = video[:, :, : 1 + 4 * ((video.shape[2] - 1) // 4)]
        pooled = nn.functional.avg_pool3d(video.float()[:, :, ::4], (1, 32, 32))
        return pooled.repeat(1, 32, 1, 1, 1).to(torch.bfloat16)


@pytest.fixture
def flux(tmp_path, monkeypatch):
    """A tiny base and adapter laid out as the artefacts are, with stand-in encoders."""
    pytest.importorskip("lerobot.policies.flux3", reason="LeRobot without FLUX 3")
    from lerobot.policies.flux3 import Flux3Config
    from lerobot.policies.flux3.modeling_flux3 import Flux3Policy

    loaded = {}

    def build_vae(self, cfg):
        loaded["video_vae"] = cfg.video_vae_id
        return _Vae()

    def build_text_encoder(self, cfg):
        loaded["text_encoder"] = cfg.text_encoder_id
        return _Encoder()

    monkeypatch.setattr(Flux3Policy, "_build_video_vae", build_vae)
    monkeypatch.setattr(Flux3Policy, "_build_text_encoder", build_text_encoder)
    limits = {"q01": [-2.0] * 6, "q99": [2.0] * 6}
    cfg = Flux3Config(
        **features("scene", "wrist"),
        camera_layout="side_by_side",
        camera_keys=["observation.images.scene", "observation.images.wrist"],
        canvas_hw=(64, 192),
        dit_config={
            "hidden_size": 64,
            "num_heads": 2,
            "depth": 1,
            "depth_single_blocks": 1,
            "axes_dim": [8, 8, 8, 8],
            "context_in_dim": 32,
        },
        dtype="float32",
        video_vae_id=None,
        device="cpu",
        n_obs_steps=8,
        history_snapshots=2,
        condition_on_past_actions=True,
        delta_absolute_dims=[-1],
        chunk_size=42,
        n_action_steps=32,
        action_feature_names=JOINTS,
        normalization_stats={"action": limits, "state": limits},
        push_to_hub=False,
    )
    policy = Flux3Policy(cfg)
    pre, post = make_pre_post_processors(cfg)
    base, encoders, model = tmp_path / "base", tmp_path / "encoders", tmp_path / "model"
    for saved in (policy, pre, post):
        saved.save_pretrained(base)
    (encoders / "text_encoder").mkdir(parents=True)
    (encoders / "text_encoder" / "config.json").write_text("{}")
    (encoders / "video_vae.safetensors").touch()

    cfg = Flux3Config.from_pretrained(base)
    cfg.pretrained_path = str(base)
    adapted = Flux3Policy.from_pretrained(base, config=cfg).wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 2, "lora_alpha": 2}
    )
    checkpoint = model / "pretrained_model"
    for saved in (adapted, adapted.config, pre, post):
        saved.save_pretrained(checkpoint)
    adapter = checkpoint / "adapter_config.json"
    adapter.write_text(
        json.dumps({**json.loads(adapter.read_text()), "base_model_name_or_path": "/gone/base"})
    )
    directories = {"base-id": base, "encoders-id": encoders}
    artefacts = SimpleNamespace(
        prepare_artefact=lambda artefact_id, **_: (directories[artefact_id], "version-id")
    )

    def build(**config):
        return controller(
            monkeypatch,
            model,
            artefacts,
            base_model="base-id",
            encoders_model="encoders-id@3",
            **{"policy_settings": {"num_inference_steps": 1}, **config},
        )

    return SimpleNamespace(build=build, loaded=loaded, encoders=encoders)


def feed_flux(control, cameras=("scene", "wrist"), **kwargs):
    return [observe(control, camera=c, **kwargs) for c in cameras][0]


def test_flux_loads_its_adapter_over_the_downloaded_base(flux):
    from peft import PeftModel

    control = flux.build()
    assert isinstance(control.policy, PeftModel)
    assert control.policy.get_base_model().config.num_inference_steps == 1
    assert flux.loaded == {
        "video_vae": str(flux.encoders / "video_vae.safetensors"),
        "text_encoder": str(flux.encoders / "text_encoder"),
    }
    assert control.fps == 30
    assert control.series_names == JOINTS


def test_flux_predicts_a_chunk_from_each_new_window(flux):
    control = flux.build(task="pick it up", temporal_ensemble_horizon=32)
    chunks = _Chunks()
    assert not control._send_chunk({"": chunks}, 1)

    newest = feed_flux(control)
    assert control._send_chunk({"": chunks}, 1)
    assert not control._send_chunk({"": chunks}, 2)  # nothing new to predict from
    (chunk,) = chunks.sent
    assert chunk.t0_us == newest
    assert list(chunk.series) == JOINTS
    assert all(len(v) == 32 and np.isfinite(v).all() for v in chunk.series.values())


def test_flux_plans_from_the_issued_command_not_the_measured_position(flux):
    plans = []
    for issued in (None, 1.5):
        control = flux.build()
        feed_flux(control)
        if issued is not None:
            command = SimpleNamespace(timestamp_us=T0, data=dict.fromkeys(JOINTS, issued))
            control._make_command_handler("")(command)
        window = control._next_window()
        assert np.unique(window.commands).tolist() == [0.5 if issued is None else issued]
        # A policy of zero deltas repeats the goal it was anchored to.
        zero = torch.zeros(1, 42, 6)
        control.policy.predict_action_chunk = lambda batch, zero=zero: zero
        plans.append(control._predict_window(window)[:, :5])
    assert plans[1] - plans[0] == pytest.approx(1.0, abs=1e-5)


def test_flux_cameras_can_be_renamed(flux):
    control = flux.build(
        camera_names=["front", "hand"], camera_map={"front": "scene", "hand": "wrist"}
    )
    feed_flux(control, cameras=("front", "hand"))
    assert control._send_chunk({"": _Chunks()}, 1)
