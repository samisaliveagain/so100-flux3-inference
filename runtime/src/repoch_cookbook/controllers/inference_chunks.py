"""Rate, action-chunk, camera and wiring helpers for the inference controller.

Kept free of torch and LeRobot so they can be tested without a policy.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from repoch_client.lib.p2p.action_chunk import ActionChunk, Combine

DEFAULT_BLEND_MS = 200
# Ensembling wants a fresh chunk every control step (ACT's convention).
ENSEMBLE_REPLAN_STEPS = 1
CAMERA_CODECS = ("h264", "mjpeg")
# Frames kept per camera for pairing with a joint-state sample (~0.25 s at 30 fps).
FRAME_RING_SIZE = 8


def resolve_fps(cli_fps: float | None, train_config: dict) -> float:
    """The control rate in Hz: ``cli_fps`` when given, else the checkpoint's training ``fps``.

    ``train_config`` is the checkpoint's ``train_config.json`` (``metadata.hyperparameters``
    holds the same document). Raises ``ValueError`` when neither gives a positive rate.
    """
    if cli_fps is not None:
        if cli_fps <= 0:
            raise ValueError(f"--fps must be positive, got {cli_fps}")
        return float(cli_fps)
    fps = train_config.get("fps")
    if isinstance(fps, (int, float)) and not isinstance(fps, bool) and fps > 0:
        return float(fps)
    raise ValueError(
        "The checkpoint records no training fps (train_config.json has no 'fps'); "
        "pass --fps with the rate the model was trained at."
    )


def history_ticks(policy_cfg: Any) -> int:
    """How many past ticks the policy's preprocessor takes as one window; 1 when it takes
    the newest observation.

    ``n_obs_steps`` alone does not say: policies such as Diffusion queue their own past
    observations, one call at a time.
    """
    if getattr(policy_cfg, "conditioning", None) != "history":
        return 1
    return int(policy_cfg.n_obs_steps)


def parse_policy_settings(specs: list[str]) -> dict[str, Any]:
    """``NAME=VALUE`` specs by name, each value read as JSON, or as text when it is not.

    Raises ``ValueError`` on a malformed spec.
    """
    settings = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not (sep and name):
            raise ValueError(f"--policy-set {spec!r}: expected NAME=VALUE")
        try:
            settings[name] = json.loads(value)
        except ValueError:
            settings[name] = value
    return settings


def apply_policy_settings(policy_cfg: Any, settings: dict[str, Any]) -> None:
    """Set ``settings`` on the policy's config. Raises ``ValueError`` on a name it lacks."""
    for name, value in settings.items():
        if not hasattr(policy_cfg, name):
            raise ValueError(f"--policy-set {name}: the policy has no such setting")
        setattr(policy_cfg, name, value)


def chunk_schedule(
    ensemble_coeff: float | None, blend_ms: int, replan_steps: int | None, chunk_steps: int
) -> tuple[Combine, int]:
    """The combine mode and replan period ``K`` (in control steps) for chunk mode.

    ``chunk_steps`` is the length of each published chunk (the horizon when set, else the
    policy's chunk size). An ensemble coefficient selects ``ensemble`` with ``K``
    defaulting to 1; otherwise ``latest`` over ``blend_ms`` with ``K`` defaulting to
    ``chunk_steps``, so the robot plays each chunk through. Raises ``ValueError`` on a
    ``replan_steps`` outside ``1..chunk_steps`` (above it the robot would starve between
    chunks) or a negative ``blend_ms``.
    """
    if replan_steps is not None and not 1 <= replan_steps <= chunk_steps:
        raise ValueError(
            f"--replan-steps must be within 1..{chunk_steps} (the published chunk length), "
            f"got {replan_steps}"
        )
    if blend_ms < 0:
        raise ValueError(f"--blend-ms must not be negative, got {blend_ms}")
    if ensemble_coeff is not None:
        return Combine.ensemble(ensemble_coeff), replan_steps or ENSEMBLE_REPLAN_STEPS
    return Combine.latest(blend_ms), replan_steps or chunk_steps


def validate_horizon(horizon: int | None, chunk_size: int) -> None:
    """Raise ``ValueError`` unless ``horizon`` is unset or within ``1..chunk_size``."""
    if horizon is not None and not 1 <= horizon <= chunk_size:
        raise ValueError(f"--temporal-ensemble-horizon must be within 1..{chunk_size}")


def build_chunks(
    actions: np.ndarray,
    action_names: list[str],
    prefixes: list[str],
    *,
    seq: int,
    t0_us: int,
    fps: float,
    horizon: int | None,
    combine: Combine,
) -> dict[str, ActionChunk]:
    """Per arm prefix, the ``ActionChunk`` for one predicted chunk.

    ``actions`` is the unnormalised ``(steps, len(action_names))`` chunk, column ``i``
    being ``action_names[i]``. Each arm keeps its own columns, keyed by the name without
    its prefix in action order, cut to the first ``horizon`` steps (all when ``None``).
    """
    steps = actions[:horizon] if horizon is not None else actions
    dt_us = round(1e6 / fps)
    chunks = {}
    for prefix in prefixes:
        series = {
            name.removeprefix(prefix): np.asarray(steps[:, i], dtype=np.float64)
            for i, name in enumerate(action_names)
            if name.startswith(prefix)
        }
        chunks[prefix] = ActionChunk(
            seq=seq, t0_us=int(t0_us), dt_us=dt_us, combine=combine, series=series
        )
    return chunks


class FrameRing:
    """The most recent frames of one camera, each with its capture time (epoch µs)."""

    def __init__(self, size: int = FRAME_RING_SIZE):
        self._frames: deque[tuple[int, Any]] = deque(maxlen=size)

    def __bool__(self) -> bool:
        return bool(self._frames)

    def push(self, sample_time_us: int, frame: Any) -> None:
        self._frames.append((sample_time_us, frame))

    def latest(self) -> Any:
        """The newest frame; ``IndexError`` when empty."""
        return self._frames[-1][1]

    def nearest(self, t_us: int) -> tuple[int, Any]:
        """``(capture_time_us, frame)`` of the frame captured nearest ``t_us``; the newer
        one on a tie. ``IndexError`` when empty."""
        if not self._frames:
            raise IndexError("no frames")
        best = None
        for t, frame in reversed(self._frames):
            if best is None or abs(t - t_us) < abs(best[0] - t_us):
                best = (t, frame)
        return best


def latest_observation(
    arm_obs: dict[Any, tuple[int, dict[str, float]]], frames: dict[str, FrameRing]
) -> dict[str, Any]:
    """Every arm's newest joint state (``arm_obs``: arm → (sample time, values)) and every
    camera's newest frame, as one observation."""
    values = {k: v for _t, obs in arm_obs.values() for k, v in obs.items()}
    values.update({name: ring.latest() for name, ring in frames.items()})
    return values


def paired_observation(
    arm_obs: dict[Any, tuple[int, dict[str, float]]], frames: dict[str, FrameRing]
) -> tuple[int, dict[str, Any]]:
    """``(t0_us, observation)``: the newest joint-state sample time, every arm's newest
    joint state and, per camera, the frame captured nearest ``t0_us``.

    With several arms the newer arm's sample time stands for the observation.
    """
    t0_us = max(t for t, _obs in arm_obs.values())
    values = {k: v for _t, obs in arm_obs.values() for k, v in obs.items()}
    values.update({name: ring.nearest(t0_us)[1] for name, ring in frames.items()})
    return t0_us, values


@dataclass(frozen=True)
class CameraSource:
    """What a robot streams one camera as: the coded size and the codec. Only the
    codec decides wiring (``specs/stream-channels.md`` §8)."""

    width: int
    height: int
    codec: str = "h264"

    def __str__(self) -> str:
        return f"{self.width}x{self.height}:{self.codec}"


def parse_camera_sources(specs: list[str]) -> dict[str, CameraSource]:
    """``NAME=WxH[:h264|mjpeg]`` specs (codec defaults to h264) by camera name.

    Raises ``ValueError`` on a malformed spec, an unknown codec or a repeated name.
    """
    sources: dict[str, CameraSource] = {}
    for spec in specs:
        name, sep, rest = spec.partition("=")
        size, _, codec = rest.partition(":")
        w, x, h = size.lower().partition("x")
        codec = codec or "h264"
        if not (sep and name and x and w.isdigit() and h.isdigit()) or codec not in CAMERA_CODECS:
            raise ValueError(
                f"--camera-source {spec!r}: expected NAME=WxH[:{'|'.join(CAMERA_CODECS)}]"
            )
        if name in sources:
            raise ValueError(f"--camera-source names {name!r} twice")
        sources[name] = CameraSource(int(w), int(h), codec)
    return sources


def advertised_camera_source(descriptor) -> CameraSource | None:
    """The :class:`CameraSource` a colour video source's descriptor stands for, else ``None``."""
    if descriptor.kind != "video" or descriptor.content != "color":
        return None
    return CameraSource(descriptor.width, descriptor.height, descriptor.codec)


def _robot_channel(peers: dict, robot_name: str, channel: str, direction: str):
    """The robot's declaration of ``channel`` in ``direction``, or ``None``."""
    for info in peers.values():
        beacon = info.beacon
        if robot_name not in (beacon.node_id, beacon.display_name):
            continue
        for endpoint in beacon.channels:
            decl = endpoint.declaration
            if decl is not None and decl.name == channel and decl.direction == direction:
                return decl
    return None


def robot_action_sink(peers: dict, robot_name: str, prefix: str) -> str:
    """The robot sink inference actions go to: ``<prefix>action_chunk`` when the robot
    declares it, else ``<prefix>actions``. ``peers`` is ``repoch.p2p.get_peers()``."""
    chunk_sink = f"{prefix}action_chunk"
    if _robot_channel(peers, robot_name, chunk_sink, "destination") is not None:
        return chunk_sink
    return f"{prefix}actions"


def robot_camera_source(peers: dict, robot_name: str, channel: str) -> CameraSource | None:
    """What the robot advertises its camera source ``channel`` as, or ``None``."""
    decl = _robot_channel(peers, robot_name, channel, "source")
    return advertised_camera_source(decl.descriptor) if decl is not None else None
