"""Preparing a FLUX 3 checkpoint from its artefacts (no LeRobot, no downloads).

Run from the repo root: ``uv run pytest tests``.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repoch_cookbook.controllers.flux3 import parse_model_ref, prepare_flux3  # noqa: E402
from repoch_cookbook.controllers.inference_chunks import parse_policy_settings  # noqa: E402


@pytest.fixture
def files(tmp_path):
    def write(*names):
        for name in names:
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text("{}")

    write("base/config.json", "base/model.safetensors")
    write("enc/video_vae.safetensors", "enc/text_encoder/config.json")
    write("lora/config.json", "lora/adapter_model.safetensors")
    saved = {"base_model_name_or_path": "/training/base", "revision": "abc", "r": 32}
    (tmp_path / "lora/adapter_config.json").write_text(json.dumps(saved))
    return tmp_path


def repoch(files, asked=None):
    def prepare_artefact(artefact_id, *, version, refresh):
        if asked is not None:
            asked[artefact_id] = version
        return files / artefact_id, "version-id"

    return SimpleNamespace(artefacts=SimpleNamespace(prepare_artefact=prepare_artefact))


def test_the_adapter_is_pointed_at_the_downloaded_base(files):
    cfg, asked = SimpleNamespace(), {}
    view = prepare_flux3(repoch(files, asked), cfg, files / "lora", base="base@7", encoders="enc")

    assert asked == {"base": 7, "enc": "latest"}
    adapter = json.loads((view / "adapter_config.json").read_text())
    assert adapter == {"base_model_name_or_path": str(files / "base"), "revision": None, "r": 32}
    assert (view / "adapter_model.safetensors").is_file()
    assert cfg.use_peft
    cached = json.loads((files / "lora/adapter_config.json").read_text())
    assert cached["base_model_name_or_path"] == "/training/base"


def test_an_incomplete_artefact_is_named(files):
    (files / "enc/text_encoder/config.json").unlink()
    with pytest.raises(ValueError, match="enc .*text_encoder/config.json"):
        prepare_flux3(repoch(files), SimpleNamespace(), files / "lora", base="base", encoders="enc")


def test_both_artefacts_are_required(files):
    with pytest.raises(ValueError, match="--encoders-model"):
        prepare_flux3(repoch(files), SimpleNamespace(), files / "lora", base="base", encoders=None)


def test_model_references():
    assert parse_model_ref("a") == ("a", "latest")
    assert parse_model_ref("a@12") == ("a", 12)
    assert parse_model_ref("a@best") == ("a", "best")
    with pytest.raises(ValueError):
        parse_model_ref("@3")


def test_policy_settings_are_read_as_json_or_text():
    assert parse_policy_settings(["n=4", "g=3.0", "c=true", "s=unipc"]) == {
        "n": 4,
        "g": 3.0,
        "c": True,
        "s": "unipc",
    }
    with pytest.raises(ValueError, match="NAME=VALUE"):
        parse_policy_settings(["n"])
