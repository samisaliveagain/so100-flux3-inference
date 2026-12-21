"""The inference controller's rate, chunk, camera and wiring helpers (no policy or GPU).

Run from the repo root: ``uv run pytest tests``.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
from repoch_client.lib.p2p.action_chunk import Combine, encode
from repoch_client.lib.p2p.beacon import ChannelEndpoint
from repoch_client.lib.p2p.types import ChannelDirection
from repoch_client.protocol import parse_declaration

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repoch_cookbook.controllers.inference_chunks import (  # noqa: E402
    CameraSource,
    FrameRing,
    build_chunks,
    chunk_schedule,
    paired_observation,
    parse_camera_sources,
    resolve_fps,
    robot_action_sink,
    robot_camera_source,
    validate_horizon,
)
from repoch_cookbook.training._util import read_train_config  # noqa: E402

# --- fps -----------------------------------------------------------------------


def test_fps_comes_from_the_checkpoints_train_config(tmp_path):
    (tmp_path / "pretrained_model").mkdir()
    (tmp_path / "pretrained_model" / "train_config.json").write_text(json.dumps({"fps": 10.0}))

    assert resolve_fps(None, read_train_config(tmp_path)) == 10.0


def test_fps_flag_overrides_the_checkpoint():
    assert resolve_fps(15, {"fps": 10.0}) == 15.0


@pytest.mark.parametrize("train_config", [{}, {"fps": None}, {"fps": 0}, {"fps": "10"}])
def test_no_fps_anywhere_refuses_to_start(train_config):
    with pytest.raises(ValueError, match="--fps"):
        resolve_fps(None, train_config)


def test_missing_train_config_reads_as_empty(tmp_path):
    assert read_train_config(tmp_path) == {}


# --- combine and replan period ---------------------------------------------------


def test_ensemble_coeff_selects_ensemble_and_replans_every_step():
    combine, k = chunk_schedule(0.01, 200, None, 100)

    assert combine == Combine.ensemble(0.01)
    assert k == 1


@pytest.mark.parametrize("chunk_steps", [100, 20])
def test_latest_replans_once_per_published_chunk_by_default(chunk_steps):
    # The published length is the policy's chunk size, or the horizon when one cuts it.
    combine, k = chunk_schedule(None, 200, None, chunk_steps)

    assert combine == Combine.latest(200)
    assert k == chunk_steps


def test_replan_steps_flag_within_the_chunk_overrides_the_default():
    assert chunk_schedule(None, 150, 75, 100) == (Combine.latest(150), 75)
    assert chunk_schedule(None, 150, 100, 100)[1] == 100
    assert chunk_schedule(0.01, 200, 3, 100)[1] == 3


def test_replan_steps_beyond_the_published_chunk_is_refused():
    # The robot would starve between chunks.
    with pytest.raises(ValueError, match=r"1\.\.20"):
        chunk_schedule(None, 200, 21, 20)


@pytest.mark.parametrize("replan_steps, blend_ms", [(0, 200), (None, -1)])
def test_invalid_schedule_is_refused(replan_steps, blend_ms):
    with pytest.raises(ValueError):
        chunk_schedule(None, blend_ms, replan_steps, 100)


@pytest.mark.parametrize("horizon", [0, 101])
def test_horizon_outside_the_chunk_is_refused(horizon):
    with pytest.raises(ValueError, match="1..100"):
        validate_horizon(horizon, 100)


# --- frame/state pairing ---------------------------------------------------------


def test_each_camera_pairs_the_frame_captured_nearest_the_joint_state():
    wrist, top = FrameRing(), FrameRing()
    for t in (1_000, 1_033, 1_066, 1_100):
        wrist.push(t, f"wrist@{t}")
    for t in (1_030, 1_090):
        top.push(t, f"top@{t}")
    arm_obs = {None: (1_040, {"j.pos": 1.0})}

    t0_us, values = paired_observation(arm_obs, {"wrist": wrist, "top": top})

    assert t0_us == 1_040
    assert values == {"j.pos": 1.0, "wrist": "wrist@1033", "top": "top@1030"}


def test_bimanual_pairs_against_the_newer_arms_sample():
    ring = FrameRing()
    ring.push(100, "old")
    ring.push(200, "new")
    arm_obs = {"left": (110, {"left_j": 1.0}), "right": (190, {"right_j": 2.0})}

    t0_us, values = paired_observation(arm_obs, {"cam": ring})

    assert t0_us == 190
    assert values == {"left_j": 1.0, "right_j": 2.0, "cam": "new"}


def test_ring_keeps_only_recent_frames_and_prefers_the_newer_on_a_tie():
    ring = FrameRing(size=2)
    for t in (0, 10, 20):
        ring.push(t, t)

    assert ring.nearest(0) == (10, 10)
    assert ring.nearest(15) == (20, 20)


# --- chunk contents --------------------------------------------------------------

NAMES = ["left_a.pos", "left_b.pos", "right_a.pos", "right_b.pos"]


def _chunk(steps: int = 5) -> np.ndarray:
    # Step i, column j holds 10*i + j, so each value says where it came from.
    return np.arange(steps)[:, None] * 10.0 + np.arange(len(NAMES))[None, :]


def test_chunk_fields_carry_t0_dt_seq_and_combine():
    combine = Combine.latest(200)

    chunk = build_chunks(
        _chunk(), NAMES, ["left_"], seq=7, t0_us=1_000_000, fps=10.0, horizon=None, combine=combine
    )["left_"]

    assert (chunk.seq, chunk.t0_us, chunk.dt_us) == (7, 1_000_000, 100_000)
    assert chunk.combine is combine


def test_chunk_series_split_per_arm_unprefixed_in_action_order():
    chunks = build_chunks(
        _chunk(3),
        NAMES,
        ["left_", "right_"],
        seq=1,
        t0_us=0,
        fps=30.0,
        horizon=None,
        combine=Combine.latest(200),
    )

    assert chunks["left_"].dt_us == 33_333
    assert list(chunks["left_"].series) == ["a.pos", "b.pos"]
    assert list(chunks["right_"].series) == ["a.pos", "b.pos"]
    np.testing.assert_array_equal(chunks["left_"].series["b.pos"], [1.0, 11.0, 21.0])
    np.testing.assert_array_equal(chunks["right_"].series["a.pos"], [2.0, 12.0, 22.0])


def test_horizon_truncates_the_published_chunk():
    chunks = build_chunks(
        _chunk(100),
        NAMES,
        [""],
        seq=1,
        t0_us=0,
        fps=10.0,
        horizon=20,
        combine=Combine.ensemble(0.01),
    )

    series = chunks[""].series
    assert list(series) == NAMES
    assert all(len(values) == 20 for values in series.values())
    assert series["left_a.pos"][-1] == 190.0


def test_chunk_encodes_to_the_spec_payload():
    chunk = build_chunks(
        _chunk(2),
        NAMES[:2],
        ["left_"],
        seq=3,
        t0_us=5_000,
        fps=10.0,
        horizon=None,
        combine=Combine.latest(200),
    )["left_"]

    payload = msgpack.unpackb(encode(chunk), raw=False)

    assert payload["v"] == 1
    assert (payload["seq"], payload["t0_us"], payload["dt_us"]) == (3, 5_000, 100_000)
    assert payload["combine"] == {"mode": "latest", "blend_ms": 200}
    assert list(payload["series"]) == ["a.pos", "b.pos"]
    assert list(payload["series"]["b.pos"]) == [1.0, 11.0]


# --- cameras ---------------------------------------------------------------------


def test_camera_sources_parse_per_camera_size_and_codec():
    assert parse_camera_sources(["left=320x240:mjpeg", "wrist=64x48"]) == {
        "left": CameraSource(320, 240, "mjpeg"),
        "wrist": CameraSource(64, 48, "h264"),
    }


@pytest.mark.parametrize(
    "specs", [["left"], ["left=320"], ["left=320x240:raw"], ["=1x1"], ["a=1x1", "a=2x2"]]
)
def test_malformed_camera_sources_are_refused(specs):
    with pytest.raises(ValueError):
        parse_camera_sources(specs)


# --- wiring ----------------------------------------------------------------------


def _peers(robot: str, *channels: tuple[str, ChannelDirection, dict]) -> dict:
    endpoints = [
        ChannelEndpoint(
            parse_declaration({"name": name, "direction": str(direction), "descriptor": descriptor})
        )
        for name, direction, descriptor in channels
    ]
    beacon = SimpleNamespace(node_id="node-1", display_name=robot, channels=endpoints)
    return {"node-1": SimpleNamespace(beacon=beacon)}


_SERIES = {"kind": "timeseries", "record": "none", "series": [{"name": "a.pos"}]}
_CHUNK = {"kind": "action_chunk", "record": "none", "series": [{"name": "a.pos"}]}
_H264 = {"profile_idc": 66, "constraint_flags": 192, "level_idc": 30}


def test_actions_go_to_the_chunk_sink_when_the_robot_declares_one():
    peers = _peers(
        "box",
        ("right_actions", ChannelDirection.DESTINATION, _SERIES),
        ("right_action_chunk", ChannelDirection.DESTINATION, _CHUNK),
    )

    assert robot_action_sink(peers, "box", "right_") == "right_action_chunk"


def test_actions_go_per_step_otherwise():
    peers = _peers(
        "wxai",
        ("actions", ChannelDirection.DESTINATION, _SERIES),
        # A source of that name is not a sink.
        ("action_chunk", ChannelDirection.SOURCE, _CHUNK),
    )

    assert robot_action_sink(peers, "wxai", "") == "actions"
    assert robot_action_sink(peers, "someone_else", "") == "actions"


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({"width": 320, "height": 240, "codec": "h264", "h264": _H264}, CameraSource(320, 240)),
        ({"width": 640, "height": 480, "codec": "mjpeg"}, CameraSource(640, 480, "mjpeg")),
    ],
)
def test_advertised_camera_descriptor_reads_as_a_camera_source(fields, expected):
    descriptor = {"kind": "video", "record": "auto", **fields, "content": "color"}
    peers = _peers("box", ("camera_top", ChannelDirection.SOURCE, descriptor))

    assert robot_camera_source(peers, "box", "camera_top") == expected
    assert robot_camera_source(peers, "box", "camera_wrist") is None
