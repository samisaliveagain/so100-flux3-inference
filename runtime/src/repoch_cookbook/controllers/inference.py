"""
Robot-agnostic inference controller — runs a lerobot policy over P2P.

Uses the high-level Controller API: subscribes to a robot's observations
and camera frames via P2P inputs, runs policy inference, and sends
predicted actions via P2P output. No recording — that's the Robot's job.

Per arm it offers ``<prefix>actions`` (one action per control step) and
``<prefix>action_chunk`` (whole chunks the robot plays on its own clock,
``specs/cloud-inference.md`` §4, §7). Chunks are computed while a chunk
channel has a consumer; otherwise per-step actions are.

A policy conditioned on past ticks (FLUX 3) also takes ``<prefix>issued_actions``,
the commands the robot was given, and sends chunks only.

Usage:
    repoch-inference --repoch-model-id abc123
"""

import argparse
import json
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Any

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.utils import make_robot_action, prepare_observation_for_inference
from lerobot.utils.constants import ACTION, OBS_STR
from repoch_client import Repoch
from repoch_client.client_api.p2p import Qos

from repoch_cookbook.controllers.flux3 import POLICY_TYPE as FLUX3
from repoch_cookbook.controllers.flux3 import prepare_flux3
from repoch_cookbook.controllers.inference_chunks import (
    DEFAULT_BLEND_MS,
    CameraSource,
    FrameRing,
    apply_policy_settings,
    build_chunks,
    chunk_schedule,
    history_ticks,
    latest_observation,
    paired_observation,
    parse_camera_sources,
    parse_policy_settings,
    resolve_fps,
    validate_horizon,
)
from repoch_cookbook.controllers.observation_history import ObservationHistory, ObservationWindow
from repoch_cookbook.training._util import (
    prepare_lerobot_model,
    read_feature_names,
    read_train_config,
)
from repoch_cookbook.utils import FaultLog, setup_logging
from repoch_cookbook.diagnostics import DiagnosticTrace, small_file_manifest

try:  # LeRobot 0.6, which FLUX 3 needs
    from lerobot.common.control_utils import predict_action
    from lerobot.utils.device_utils import get_safe_torch_device
    from lerobot.utils.feature_utils import (
        build_dataset_frame,
        combine_feature_dicts,
        hw_to_dataset_features,
    )
except ImportError:  # LeRobot 0.4, which the cookbook is locked to
    from lerobot.datasets.utils import (
        build_dataset_frame,
        combine_feature_dicts,
        hw_to_dataset_features,
    )
    from lerobot.utils.control_utils import predict_action
    from lerobot.utils.utils import get_safe_torch_device

logger = logging.getLogger(__name__)

# Per-step actions are latency-critical and small: queue rather than drop, ahead of bulk
# traffic (spec §5). Chunks take the client's own CHUNK_QOS default.
ACTIONS_QOS = Qos(congestion="block", priority="interactive_high", express=True)


# --- Feature helpers ---------------------------------------------------------


@dataclass
class SimpleDatasetMeta:
    """Minimal metadata to satisfy make_policy requirements."""

    features: dict


def build_dataset_features(
    series_names: list[str],
    camera_shapes: dict[str, tuple[int, int, int]],
) -> dict:
    """Build a lerobot dataset features dict from joint names and camera info."""
    joint_features: dict = dict.fromkeys(series_names, float)
    observation_features: dict = {**joint_features}
    for cam_name, shape in camera_shapes.items():
        observation_features[cam_name] = shape

    return combine_feature_dicts(
        hw_to_dataset_features(joint_features, ACTION),
        hw_to_dataset_features(observation_features, OBS_STR),
    )


def get_model_camera_names(policy_cfg: PreTrainedConfig) -> list[str]:
    """Extract expected camera names from the model's input features."""
    prefix = "observation.images."
    return [
        key.removeprefix(prefix)
        for key, ft in (policy_cfg.input_features or {}).items()
        if ft.type == FeatureType.VISUAL
    ]


def get_model_series_names(
    policy_cfg: PreTrainedConfig,
    series_override: list[str] | None = None,
) -> list[str]:
    """Extract expected state series names from the model's input features.

    If the model has per-joint features (observation.state.<name>), those names
    are returned directly.  If it has a single combined observation.state vector,
    *series_override* supplies the robot's joint series names (from ``--series`` or the
    checkpoint's recorded ``feature_names``) so the P2P channel can accept them and map
    values positionally.
    """
    prefix = "observation.state."
    state_features = {
        key: ft
        for key, ft in (policy_cfg.input_features or {}).items()
        if ft.type == FeatureType.STATE
    }

    # Per-joint features: observation.state.joint_0, observation.state.joint_1, ...
    named = [key.removeprefix(prefix) for key in state_features if key.startswith(prefix)]
    if named:
        return named

    # Single combined state vector: observation.state with shape [N]
    if "observation.state" in state_features:
        n = state_features["observation.state"].shape[0]
        if series_override:
            if len(series_override) != n:
                raise ValueError(
                    f"--series provides {len(series_override)} names but "
                    f"model state vector has {n} elements"
                )
            return series_override
        raise ValueError(
            f"Model has a combined observation.state vector of size {n} and its "
            f"checkpoint records no feature names. Use --series to specify the "
            f"robot's {n} joint series names (e.g. shoulder_pan.pos,...)."
        )

    return []


def resolve_camera_map(
    p2p_camera_names: list[str],
    model_camera_names: list[str],
    explicit_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a mapping from P2P camera name -> model camera name."""
    if explicit_map:
        return explicit_map

    if set(p2p_camera_names) == set(model_camera_names):
        return {}

    if len(p2p_camera_names) == len(model_camera_names):
        mapping = dict(zip(p2p_camera_names, model_camera_names, strict=True))
        logger.info(f"Auto-mapped cameras: {mapping}")
        return mapping

    raise ValueError(
        f"Camera name mismatch: P2P cameras {p2p_camera_names} vs "
        f"model cameras {model_camera_names}. "
        f"Use --camera-map to provide an explicit mapping."
    )


# --- Inference controller ----------------------------------------------------


@dataclass
class InferenceConfig:
    repoch_model_id: str
    # Which snapshot of that model to run: an integer, a label or "latest". It is
    # resolved once at load, and the id it resolved to is what the device declares,
    # so a checkpoint sealed mid-session never changes what this process is running.
    repoch_model_version: str = "latest"
    controller_name: str = "inference"
    # Control rate; None takes the checkpoint's training fps (start is refused without one).
    fps: float | None = None
    device: str = "cuda"
    camera_names: list[str] = field(default_factory=list)
    camera_map: dict[str, str] = field(default_factory=dict)
    arm_ids: list[str] = field(default_factory=list)
    series: list[str] | None = None
    temporal_ensemble_coeff: float | None = None
    chunk_size: int | None = None
    # Leading steps of each predicted chunk that are used (default: all): chunk mode
    # publishes only these; per-step mode ensembles only these (with an ensemble coeff).
    temporal_ensemble_horizon: int | None = None
    # Chunk mode: control periods between chunks (default 1 when ensembling, else the
    # published chunk length) and the cross-fade the robot applies between ``latest`` chunks.
    replan_steps: int | None = None
    blend_ms: int = DEFAULT_BLEND_MS
    # Chunk mode: wait this much longer before the next observation, so that a robot which
    # plays each chunk through has finished and come to rest.
    pause_ms: int = 0
    # What to do, for language-conditioned policies.
    task: str | None = None
    # Overrides of the checkpoint's own policy config, by field name.
    policy_settings: dict[str, Any] = field(default_factory=dict)
    # FLUX 3: the artefacts (ID[@VERSION]) holding the adapter's base and its encoders.
    base_model: str | None = None
    encoders_model: str | None = None
    # Source camera resolution the robot streams (the P2P decode size). If set and it
    # differs from the policy's expected image size, frames are resized to the model
    # shape before inference — so the robot streams its native size and one robot can
    # serve policies trained at different resolutions without reconfiguring it.
    camera_width: int | None = None
    camera_height: int | None = None
    camera_jpeg: bool = False  # bind to MJPEG camera sources rather than H.264
    # Per-camera source size and codec, overriding the three fields above for that camera.
    camera_sources: dict[str, CameraSource] = field(default_factory=dict)
    # Local sidecars only; disabled unless a directory is supplied.
    diagnostic_dir: str | None = None
    diagnostic_chunks: int = 12
    diagnostic_mib: int = 512


class InferenceController:
    """Robot-agnostic P2P inference controller.

    Subscribes to a robot's observations and cameras via Controller inputs,
    runs a lerobot policy, and publishes predicted actions via Controller output.
    """

    def __init__(self, config: InferenceConfig):
        self.config = config

        # Download model and load config
        logger.info(
            "Preparing model '%s' version %s from Repoch...",
            config.repoch_model_id,
            config.repoch_model_version,
        )
        # A cached copy is reused without contacting the server (works offline).
        repoch = Repoch()
        self.model_dir, self.model_version_id = prepare_lerobot_model(
            repoch,
            config.repoch_model_id,
            version=config.repoch_model_version,
            refresh=False,
        )
        logger.info("Running version %s of model %s", self.model_version_id, config.repoch_model_id)
        self.pretrained_model_dir = self.model_dir / "pretrained_model"

        self.policy_cfg = PreTrainedConfig.from_pretrained(str(self.pretrained_model_dir))
        apply_policy_settings(self.policy_cfg, config.policy_settings)
        if self.policy_cfg.type == FLUX3:
            self.pretrained_model_dir = prepare_flux3(
                repoch,
                self.policy_cfg,
                self.pretrained_model_dir,
                base=config.base_model,
                encoders=config.encoders_model,
            )
        self.policy_cfg.pretrained_path = self.pretrained_model_dir

        # The policy's steps are one training frame apart, so it runs at the training rate.
        train_config = read_train_config(self.model_dir)
        if not train_config.get("fps"):  # some policies record it in their own config
            train_config = {"fps": getattr(self.policy_cfg, "fps", None)}
        self.fps = resolve_fps(config.fps, train_config)
        logger.info(
            "Control rate %s Hz (%s)",
            self.fps,
            "--fps" if config.fps is not None else "the checkpoint's training fps",
        )

        action_feature = self.policy_cfg.action_feature
        if action_feature is None:
            raise ValueError("Policy config has no action feature defined")
        self.action_dim = action_feature.shape[0]

        # Series names: --series wins, else the names the checkpoint was trained with.
        recorded = read_feature_names(self.model_dir)
        series = (
            config.series
            or recorded.get("observation.state")
            or getattr(self.policy_cfg, "action_feature_names", None)
        )
        if not config.series and series:
            logger.info("Using state series names recorded in the checkpoint")
        self.series_names = get_model_series_names(self.policy_cfg, series)
        logger.info(f"Series names ({len(self.series_names)}): {self.series_names}")

        if len(self.series_names) != self.action_dim:
            raise ValueError(
                f"Model has {len(self.series_names)} state features but "
                f"action dim {self.action_dim}"
            )

        # Camera setup. Without --cameras, subscribe to the model's own camera names
        # (the robot streams them as camera_<name>, as it did when they were recorded).
        self.model_camera_names = get_model_camera_names(self.policy_cfg)
        if not config.camera_names and self.model_camera_names:
            config.camera_names = list(self.model_camera_names)
            logger.info(f"Using the model's camera names: {config.camera_names}")
        self.camera_map = resolve_camera_map(
            config.camera_names,
            self.model_camera_names,
            config.camera_map or None,
        )
        logger.info(f"Model cameras: {self.model_camera_names}")

        self.camera_shapes: dict[str, tuple[int, int, int]] = {}
        for key, ft in (self.policy_cfg.input_features or {}).items():
            if ft.type == FeatureType.VISUAL:
                cam_name = key.removeprefix("observation.images.")
                c, h, w = ft.shape
                self.camera_shapes[cam_name] = (h, w, c)

        # Chunk size override
        if config.chunk_size is not None:
            self.policy_cfg.chunk_size = config.chunk_size
            self.policy_cfg.n_action_steps = config.chunk_size
            logger.info(f"Chunk size overridden to {config.chunk_size}")

        # Temporal ensembling override (requires n_action_steps=1)
        if config.temporal_ensemble_coeff is not None:
            self.policy_cfg.temporal_ensemble_coeff = config.temporal_ensemble_coeff
            self.policy_cfg.n_action_steps = 1
            logger.info(
                f"Temporal ensembling enabled: coeff={config.temporal_ensemble_coeff}, "
                f"n_action_steps forced to 1"
            )

        if config.temporal_ensemble_horizon is not None:
            validate_horizon(config.temporal_ensemble_horizon, self.policy_cfg.chunk_size)
        # Steps per published chunk: ``predict_action_chunk`` returns ``chunk_size`` steps
        # (``n_action_steps`` for policies without one, e.g. Diffusion).
        self.chunk_steps = config.temporal_ensemble_horizon or (
            getattr(self.policy_cfg, "chunk_size", None) or self.policy_cfg.n_action_steps
        )
        self.combine, self.replan_steps = chunk_schedule(
            config.temporal_ensemble_coeff, config.blend_ms, config.replan_steps, self.chunk_steps
        )

        self.device = get_safe_torch_device(config.device)
        self.policy_cfg.device = str(self.device)

        # Build dataset features and policy
        p2p_camera_shapes: dict[str, tuple[int, int, int]] = {}
        for p2p_name in config.camera_names:
            model_name = self.camera_map.get(p2p_name, p2p_name)
            if model_name in self.camera_shapes:
                p2p_camera_shapes[p2p_name] = self.camera_shapes[model_name]
            else:
                logger.warning(f"No shape info for camera '{model_name}', using 480x640x3")
                p2p_camera_shapes[p2p_name] = (480, 640, 3)

        self.dataset_features = build_dataset_features(self.series_names, p2p_camera_shapes)

        rename_map: dict[str, str] = {}
        for p2p_name, model_name in self.camera_map.items():
            rename_map[f"observation.images.{p2p_name}"] = f"observation.images.{model_name}"

        ds_meta = SimpleDatasetMeta(features=self.dataset_features)

        logger.info("Creating policy...")
        self.policy = make_policy(
            self.policy_cfg,
            ds_meta=ds_meta,
            rename_map=rename_map if rename_map else None,
        )

        # Per-step mode ensembles here; chunk mode cuts the published chunk instead, and
        # the robot ensembles.
        if (
            config.temporal_ensemble_horizon is not None
            and config.temporal_ensemble_coeff is not None
        ):
            self._limit_ensemble_horizon(config.temporal_ensemble_horizon)

        preprocessor_overrides: dict = {
            "device_processor": {"device": str(self.device)},
        }
        if rename_map:
            preprocessor_overrides["rename_observations_processor"] = {"rename_map": rename_map}

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy_cfg,
            pretrained_path=self.policy_cfg.pretrained_path,
            preprocessor_overrides=preprocessor_overrides,
        )

        # Observation buffers: per arm its newest (sample time, prefixed values), and per
        # camera its recent frames with their capture times.
        self._obs_lock = Lock()
        self._arm_obs: dict[str | None, tuple[int, dict[str, float]]] = {}
        self._frames: dict[str, FrameRing] = {name: FrameRing() for name in config.camera_names}
        self._history: ObservationHistory | None = None
        self._last_window_us = 0
        ticks = history_ticks(self.policy_cfg)
        if ticks > 1:
            self._history = ObservationHistory(
                {p: self._arm_series(p) for p in self._prefixes()},
                config.camera_names,
                ticks=ticks,
                fps=self.fps,
            )
            logger.info(f"The policy sees the last {ticks} ticks, commands included")
        self._window_faults = FaultLog("No observation window", log=logger)
        self._stop_event = Event()

        self._diagnostics = None
        if config.diagnostic_dir:
            from importlib.metadata import PackageNotFoundError, version

            packages = {}
            for package in ("lerobot", "torch", "repoch-client", "repoch-cookbook"):
                try:
                    packages[package] = version(package)
                except PackageNotFoundError:
                    packages[package] = None
            self._diagnostics = DiagnosticTrace(
                config.diagnostic_dir, "inference",
                dict(config=config, resolved_model_version=self.model_version_id,
                     policy=self.policy_cfg, fps=self.fps, device=str(self.device),
                     series_names=self.series_names, camera_map=self.camera_map,
                     chunk_steps=self.chunk_steps, replan_steps=self.replan_steps,
                     packages=packages,
                     checkpoint_files=small_file_manifest(self.pretrained_model_dir),
                     identity_note="Resolved adapter version and small-file hashes; large weight files are not rehashed. Base/encoder arguments and resolved paths are recorded, not independently verified content hashes."),
                max_chunks=config.diagnostic_chunks, max_array_mib=config.diagnostic_mib,
            )

        # Repoch Controller (set up in run())
        self.controller = None

    def _prefixes(self) -> list[str]:
        """Each arm's channel and series prefix; a single unnamed arm's is empty."""
        return [f"{arm_id}_" if arm_id else "" for arm_id in self.config.arm_ids or [None]]

    def _arm_series(self, prefix: str) -> list[str]:
        """One arm's series under the robot's own names, without ``prefix``."""
        return [s.removeprefix(prefix) for s in self.series_names if s.startswith(prefix)]

    def _limit_ensemble_horizon(self, horizon: int) -> None:
        """Ensemble only the first ``horizon`` steps of each predicted chunk.

        The chunk length is fixed by the trained weights, so the model keeps predicting
        full chunks; they are cut to ``horizon`` before ensembling. Needs the ensemble
        coefficient set on the policy config.
        """
        coeff = self.policy_cfg.temporal_ensemble_coeff
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

        self.policy.temporal_ensembler = ACTTemporalEnsembler(coeff, horizon)
        predict_chunk = self.policy.predict_action_chunk
        self.policy.predict_action_chunk = lambda batch: predict_chunk(batch)[:, :horizon]
        logger.info(f"Temporal ensembling over the first {horizon} steps of each chunk")

    def _make_obs_handler(self, arm_id: str | None):
        """Create an observation handler, optionally prefixed for an arm."""
        prefix = f"{arm_id}_" if arm_id else ""
        # Per-arm series (without prefix) for mapping array data
        arm_series = (
            [s.removeprefix(prefix) for s in self.series_names if s.startswith(prefix)]
            if prefix
            else list(self.series_names)
        )

        def handler(ctx):
            try:
                data = ctx.data
                # Convert array-like data to dict using series names
                if not isinstance(data, dict):
                    arr = np.asarray(data).ravel()
                    if len(arr) == len(arm_series):
                        data = {name: float(arr[i]) for i, name in enumerate(arm_series)}
                    else:
                        logger.warning(
                            f"Observation array length {len(arr)} != "
                            f"expected {len(arm_series)} series"
                        )
                        return

                if data:
                    prefixed = {f"{prefix}{k}": v for k, v in data.items()}
                    with self._obs_lock:
                        self._arm_obs[arm_id] = (ctx.timestamp_us, prefixed)
                        if self._history is not None:
                            self._history.push_state(prefix, ctx.timestamp_us, data)
            except Exception as e:
                logger.warning(f"Error processing observation: {e}")

        return handler

    def _make_command_handler(self, prefix: str):
        def handler(ctx):
            with self._obs_lock:
                self._history.push_command(prefix, ctx.timestamp_us, ctx.data)

        return handler

    def _camera_source_for(self, camera_name: str) -> tuple[CameraSource, tuple[int, int, int]]:
        """Return (source, model_shape) for a P2P camera, the shape as (h, w, c).

        ``source`` is what the robot streams (size and codec, which the input channel
        declares so the wiring binds); ``model_shape`` is what the policy expects. They
        differ when the policy was trained at a different resolution — frames get resized
        between them.
        """
        model_name = self.camera_map.get(camera_name, camera_name)
        mh, mw, c = self.camera_shapes.get(model_name, (480, 640, 3))
        source = self.config.camera_sources.get(camera_name) or CameraSource(
            self.config.camera_width or mw,
            self.config.camera_height or mh,
            "mjpeg" if self.config.camera_jpeg else "h264",
        )
        return source, (mh, mw, c)

    def _make_camera_handler(self, camera_name: str):
        _source, (mh, mw, _c) = self._camera_source_for(camera_name)
        ring = self._frames[camera_name]

        def handler(ctx):
            try:
                data = ctx.data
                # Resize the robot's native frame to the policy's expected size.
                if data.shape[0] != mh or data.shape[1] != mw:
                    import cv2

                    data = cv2.resize(data, (mw, mh), interpolation=cv2.INTER_AREA)
                with self._obs_lock:
                    ring.push(ctx.timestamp_us, data)
                    if self._history is not None:
                        self._history.push_frame(camera_name, ctx.timestamp_us, data)
            except Exception as e:
                logger.warning(f"Error processing camera frame '{camera_name}': {e}")

        return handler

    def _declare_model(self) -> None:
        """Tell the server which checkpoint this device is running.

        Best effort: a server that predates the declaration route, or a
        credential without ``devices.update``, must not stop a policy running.
        The declaration is what a recording later snapshots as this run's
        lineage, not something inference depends on.
        """
        try:
            self.controller.declare_artefacts(
                [
                    {
                        "artefact_id": self.config.repoch_model_id,
                        "version_id": self.model_version_id,
                        "role": "inference",
                    }
                ]
            )
        except Exception as e:
            logger.warning("Could not declare the running model to Repoch: %s", e)

    def _clear_declaration(self) -> None:
        """Withdraw the declaration; this device is running nothing."""
        try:
            self.controller.clear_artefacts()
        except Exception as e:
            logger.warning("Could not clear the model declaration: %s", e)

    def run(self) -> None:
        """Start inference. Blocks until interrupted."""
        ctrl_name = self.config.controller_name
        arm_ids = self.config.arm_ids or [None]

        # Create controller — channels are advertised over P2P but
        # connections are wired externally via a connect script.
        self._repoch = Repoch()
        self.controller = self._repoch.device(ctrl_name)
        self._declare_model()

        # Observation inputs via high-level API
        for arm_id in arm_ids:
            prefix = f"{arm_id}_" if arm_id else ""
            # Per-arm series: strip the arm prefix from model series names
            arm_series = (
                [s.removeprefix(prefix) for s in self.series_names if s.startswith(prefix)]
                if prefix
                else list(self.series_names)
            )
            self.controller.input.time_series(
                f"{prefix}joint_positions",
                series=arm_series,
                on_data=self._make_obs_handler(arm_id),
            )
            if self._history is not None:
                self.controller.input.time_series(
                    f"{prefix}issued_actions",
                    series=arm_series,
                    on_data=self._make_command_handler(prefix),
                )

        # Camera inputs via P2P — declared as the robot streams each camera (size and
        # codec) so the channel matches; frames are resized to the model shape inside
        # the handler.
        for cam_name in self.config.camera_names:
            source, _model = self._camera_source_for(cam_name)
            logger.info(f"Camera {cam_name}: {source}")
            self.controller.input.image(
                f"camera_{cam_name}",
                codec=source.codec,
                on_data=self._make_camera_handler(cam_name),
            )

        # Per-arm action outputs (connected externally by connect script), keyed by arm
        # prefix: per-step actions and whole chunks, with the arm prefix stripped from
        # the series so the follower gets its own names.
        prefixes = [f"{arm_id}_" if arm_id else "" for arm_id in arm_ids]
        actions_channels = {}
        chunk_channels = {}
        for prefix in prefixes:
            arm_series = [s.removeprefix(prefix) for s in self.series_names if s.startswith(prefix)]
            # Written only while the policy runs: event-driven, never a lost source.
            actions_channels[prefix] = self.controller.output.time_series(
                f"{prefix}actions", series=arm_series, qos=ACTIONS_QOS, event_driven=True
            )
            chunk_channels[prefix] = self.controller.output.action_chunk(
                f"{prefix}action_chunk", series=arm_series
            )

        # Wait for first observation from all arms
        n_arms = len(arm_ids)
        logger.info(f"Waiting for connections and first observation from {n_arms} arm(s)...")
        while not self._stop_event.is_set():
            with self._obs_lock:
                if len(self._arm_obs) == n_arms:
                    break
            time.sleep(0.01)

        if self._stop_event.is_set():
            self.shutdown()
            return

        # Wait for first camera frame before starting inference loop
        if self.config.camera_names:
            logger.info("Waiting for first camera frame...")
            while not self._stop_event.is_set():
                with self._obs_lock:
                    if all(self._frames.values()):
                        break
                time.sleep(0.01)

            if self._stop_event.is_set():
                self.shutdown()
                return

        logger.info(
            f"Starting inference at {self.fps} Hz; chunks: {self.combine.mode}, "
            f"{self.chunk_steps} step(s) each, one every {self.replan_steps} step(s)"
        )
        self._reset_policy()
        if self._history is not None:
            logger.info("This policy sends chunks only: wire action_chunk to start it")

        loop_period = 1.0 / self.fps
        pause_ticks = round(self.config.pause_ms / 1000 * self.fps)
        chunk_mode = False
        tick = 0
        seq = 0

        try:
            while not self._stop_event.is_set():
                start_t = time.perf_counter()

                demand = {p: ch.has_demand() for p, ch in chunk_channels.items()}
                if any(demand.values()) != chunk_mode:
                    chunk_mode = not chunk_mode
                    self._log_mode(chunk_mode, demand)
                    # Chunk mode bypasses the policy's queue and ensembler; start them afresh.
                    self._reset_policy()
                    tick = 0

                if not chunk_mode:
                    if self._history is None:
                        self._send_step(actions_channels)
                elif tick % (self.replan_steps + pause_ticks) == 0:
                    if self._send_chunk(chunk_channels, seq + 1):
                        seq += 1
                    else:
                        tick -= 1  # try again next period
                tick += 1

                elapsed = time.perf_counter() - start_t
                sleep_time = loop_period - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            pass

        self.shutdown()

    def _reset_policy(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    @staticmethod
    def _log_mode(chunk_mode: bool, demand: dict[str, bool]) -> None:
        if not chunk_mode:
            logger.info("No chunk consumer: sending per-step actions")
            return
        logger.info("Chunk consumer present: sending action chunks")
        idle = [p.rstrip("_") or "(single arm)" for p, wanted in demand.items() if not wanted]
        if idle:
            logger.warning(f"No chunk consumer for {idle}: those arms get no actions in chunk mode")

    def _observation_frame(self, values: dict) -> dict:
        return build_dataset_frame(self.dataset_features, values, prefix=OBS_STR)

    def _send_step(self, actions_channels: dict) -> None:
        """One step of the policy on the newest observation and frames, sent per arm."""
        with self._obs_lock:
            values = latest_observation(self._arm_obs, self._frames)

        action_tensor = predict_action(
            observation=self._observation_frame(values),
            policy=self.policy,
            device=self.device,
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
            use_amp=self.policy_cfg.use_amp,
            task=self.config.task,
        )
        action_dict = make_robot_action(action_tensor, self.dataset_features)

        for prefix, ch in actions_channels.items():
            ch.send(
                {k.removeprefix(prefix): v for k, v in action_dict.items() if k.startswith(prefix)}
            )

    def _send_chunk(self, chunk_channels: dict, seq: int) -> bool:
        """One chunk, stamped with the sample time of the joint state it starts from and
        sent per arm. False when there is no new observation window to predict from.

        The observation is the newest joint state and, per camera, the frame captured
        nearest it; or, for a policy conditioned on past ticks, the newest whole window.
        """
        if self._history is None:
            with self._obs_lock:
                t0_us, values = paired_observation(self._arm_obs, self._frames)
            actions = self._predict_chunk(self._observation_frame(values))
        else:
            window = self._next_window()
            if window is None:
                return False
            t0_us = window.t0_us
            if self._diagnostics is None:
                actions = self._predict_window(window)
            else:
                actions = self._predict_window(window, diagnostic_context={
                    "seq": seq, "t0_us": t0_us, "sample_times_us": window.sample_times_us,
                })

        chunks = build_chunks(
            actions,
            self.dataset_features[ACTION]["names"],
            list(chunk_channels),
            seq=seq,
            t0_us=t0_us,
            fps=self.fps,
            horizon=self.config.temporal_ensemble_horizon,
            combine=self.combine,
        )
        for prefix, ch in chunk_channels.items():
            ch.send(chunks[prefix], timestamp_us=t0_us)
        if self._diagnostics is not None:
            self._diagnostics.event("chunks_published", seq=seq, t0_us=t0_us,
                                    chunks=chunks)
        return True

    def _next_window(self) -> ObservationWindow | None:
        """The newest window of the history, if it is newer than the last one used."""
        with self._obs_lock:
            window = (self._history.window() if self._diagnostics is None else
                      self._history.window(include_timestamps=True))
            has_commands = self._history.has_commands()
        if window is None or window.t0_us <= self._last_window_us:
            self._window_faults.fault("joint readings or camera frames are missing or stopped")
            return None
        self._window_faults.clear()
        if self._last_window_us == 0 and not has_commands:
            logger.warning(
                "No issued_actions received: using measured positions as the command history. "
                "That is right only for an arm that has not been commanded yet"
            )
        self._last_window_us = window.t0_us
        return window

    def _predict_window(self, window: ObservationWindow, *, diagnostic_context=None) -> np.ndarray:
        """``_predict_chunk`` for a policy conditioned on past ticks."""
        names = [f"{p}{s}" for p in self._prefixes() for s in self._arm_series(p)]
        order = [names.index(n) for n in self.series_names]
        batch = {
            "observation.state": torch.from_numpy(window.state[:, order])[None],
            "observation.command_history": torch.from_numpy(window.commands[:, order])[None],
            "task": [self.config.task or ""],
        }
        for camera, frames in window.frames.items():
            images = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2)
            batch[f"observation.images.{camera}"] = images.float()[None] / 255
        # The window is complete, so nothing carries over from the last prediction.
        self._reset_policy()
        return self._predict(batch, diagnostic_context=diagnostic_context)

    def _predict_chunk(self, observation: dict) -> np.ndarray:
        """The policy's whole action chunk for one observation, unnormalised, as
        ``(steps, action_dim)`` in the order of the dataset's action names.

        ``predict_action`` with ``predict_action_chunk`` in place of ``select_action``:
        the postprocessor's unnormaliser broadcasts over the last axis, so it treats
        every step of a ``(1, steps, action_dim)`` chunk alike.
        """
        batch = prepare_observation_for_inference(dict(observation), self.device, self.config.task)
        return self._predict(batch)

    def _predict(self, batch: dict, *, diagnostic_context=None) -> np.ndarray:
        amp = self.device.type == "cuda" and self.policy_cfg.use_amp
        trace = getattr(self, "_diagnostics", None)
        capture = trace.begin(diagnostic_context or {}) if trace is not None else None
        if capture is not None:
            capture.take("input", batch)
        with (
            torch.inference_mode(),
            torch.autocast(device_type=self.device.type) if amp else nullcontext(),
        ):
            if capture is None:
                chunk = self.postprocessor(self.policy.predict_action_chunk(self.preprocessor(batch)))
            else:
                prepared = self.preprocessor(batch)
                capture.take("preprocessed", prepared)
                anchors = [step.output_anchor for step in self.preprocessor.steps
                           if hasattr(step, "output_anchor")]
                capture.take("output_anchors", anchors)
                # Preserve actual loaded quantiles/configuration, not just filenames.
                states = {}
                for side, pipeline in (("pre", self.preprocessor), ("post", self.postprocessor)):
                    for index, step in enumerate(getattr(pipeline, "steps", [])):
                        if type(step).__name__ in (
                            "ObservationHistoryNormalizerProcessorStep",
                            "ActionTargetNormalizerProcessorStep",
                            "ActionHistoryUnnormalizerProcessorStep",
                        ):
                            states[f"{side}.{index}.{type(step).__name__}"] = {
                                "config": step.get_config(), "statistics": step.state_dict(),
                            }
                capture.take("processor_state", states)
                normalized = self.policy.predict_action_chunk(prepared)
                capture.take("normalized_prediction", normalized)
                chunk = self.postprocessor(normalized)
                capture.take("decoded_targets", chunk)
        if capture is not None:
            trace.submit(capture)
        return chunk.squeeze(0).float().cpu().numpy()

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down inference controller...")
        self._stop_event.set()

        if self.controller is not None:
            self._clear_declaration()
            self.controller.close()

        if self._diagnostics is not None:
            self._diagnostics.close()

        logger.info("Inference controller shut down")


# --- CLI ---------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Robot-agnostic inference controller — runs a lerobot policy over P2P",
    )
    parser.add_argument(
        "--repoch-model-id",
        required=True,
        help="Repoch model ID to download and run",
    )
    parser.add_argument(
        "--repoch-model-version",
        default="latest",
        help="Which checkpoint of that model to run: a version number, a label "
        "(e.g. step-020000) or 'latest'. Resolved once at load.",
    )
    parser.add_argument("--name", default="inference", help="Controller name (P2P namespace)")
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Control rate in Hz. Defaults to the fps the checkpoint was trained at; "
        "required when the checkpoint does not record one.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device (cuda, cpu, mps)")
    parser.add_argument(
        "--cameras",
        type=str,
        default="{}",
        help="Camera config JSON with P2P camera names, e.g. '{\"wrist\": {}}'. "
        "Defaults to the model's camera names.",
    )
    parser.add_argument(
        "--camera-map",
        type=str,
        default="{}",
        help="Map P2P camera names to model camera names when they differ.",
    )
    parser.add_argument(
        "--arm-id",
        nargs="+",
        default=None,
        help="Arm ID(s) for bimanual: 'left right'. Creates per-arm channels.",
    )
    parser.add_argument(
        "--series",
        type=str,
        default=None,
        help="Comma-separated joint series names matching the robot's published "
        "series (e.g. 'shoulder_pan.pos,shoulder_lift.pos,...'). Defaults to the "
        "names recorded in the checkpoint; required for older checkpoints with a "
        "combined state vector.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override the policy's action chunk size (also sets n_action_steps).",
    )
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="Temporal ensemble coefficient for ACT policies (e.g. 0.01). Per-step mode "
        "ensembles here (n_action_steps forced to 1); chunk mode asks the robot to "
        "ensemble (combine: ensemble) and replans every step by default.",
    )
    parser.add_argument(
        "--temporal-ensemble-horizon",
        type=int,
        default=None,
        help="Use only the first N steps of each predicted chunk: chunk mode publishes "
        "only those; per-step mode ensembles only those (with --temporal-ensemble-coeff). "
        "The model keeps predicting its full chunk.",
    )
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=None,
        help="Chunk mode: control periods between chunks, at most the published chunk "
        "length (default 1 with --temporal-ensemble-coeff, else that length: the robot "
        "plays each chunk through; a few steps lower overlaps chunks).",
    )
    parser.add_argument(
        "--blend-ms",
        type=int,
        default=DEFAULT_BLEND_MS,
        help="Chunk mode without --temporal-ensemble-coeff: how long the robot cross-fades "
        "from one chunk to the next (combine: latest).",
    )
    parser.add_argument(
        "--pause-ms",
        type=int,
        default=0,
        help="Chunk mode: wait this much longer before the next observation, for a robot "
        "that plays each chunk through and should come to rest first.",
    )
    parser.add_argument(
        "--task", default=None, help="Instruction for a language-conditioned policy"
    )
    parser.add_argument(
        "--policy-set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Override one field of the checkpoint's policy config, e.g. "
        "num_inference_steps=4. Repeat per field.",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        metavar="ID[@VERSION]",
        help="FLUX 3: the artefact holding the base policy the checkpoint adapts",
    )
    parser.add_argument(
        "--encoders-model",
        default=None,
        metavar="ID[@VERSION]",
        help="FLUX 3: the artefact holding its video and text encoders",
    )
    parser.add_argument(
        "--camera-width",
        type=int,
        default=None,
        help="Source width the robot streams cameras at (P2P decode size). If it "
        "differs from the policy's image size, frames are resized to the model "
        "shape. Defaults to the model's expected width.",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=None,
        help="Source height the robot streams cameras at (see --camera-width).",
    )
    parser.add_argument(
        "--camera-jpeg",
        action="store_true",
        help="The robot streams cameras as MJPEG rather than H.264: declare the matching "
        "channel so the wiring binds.",
    )
    parser.add_argument(
        "--camera-source",
        action="append",
        default=[],
        metavar="NAME=WxH[:h264|mjpeg]",
        help="How the robot streams one camera, overriding --camera-width/--camera-height/"
        "--camera-jpeg for it (e.g. wrist=320x240:h264). Repeat per camera; it must match "
        "the robot's advertised channel for the wiring to bind.",
    )
    parser.add_argument("--diagnostic-dir", default=None, help="Opt-in bounded diagnostic sidecars; may add latency")
    parser.add_argument("--diagnostic-chunks", type=int, default=12, help="First N predictions to trace (1..64); does not stop inference")
    parser.add_argument("--diagnostic-mib", type=int, default=512, help="Total captured array budget in MiB (1..2048)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    cameras_raw = json.loads(args.cameras)
    camera_names = list(cameras_raw.keys())
    camera_map = json.loads(args.camera_map)
    try:
        camera_sources = parse_camera_sources(args.camera_source)
        policy_settings = parse_policy_settings(args.policy_set)
    except ValueError as e:
        parser.error(str(e))

    config = InferenceConfig(
        repoch_model_id=args.repoch_model_id,
        repoch_model_version=args.repoch_model_version,
        controller_name=args.name,
        fps=args.fps,
        device=args.device,
        camera_names=camera_names,
        camera_map=camera_map,
        arm_ids=args.arm_id or [],
        series=args.series.split(",") if args.series else None,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        chunk_size=args.chunk_size,
        temporal_ensemble_horizon=args.temporal_ensemble_horizon,
        replan_steps=args.replan_steps,
        blend_ms=args.blend_ms,
        pause_ms=args.pause_ms,
        task=args.task,
        policy_settings=policy_settings,
        base_model=args.base_model,
        encoders_model=args.encoders_model,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_jpeg=args.camera_jpeg,
        camera_sources=camera_sources,
        diagnostic_dir=args.diagnostic_dir,
        diagnostic_chunks=args.diagnostic_chunks,
        diagnostic_mib=args.diagnostic_mib,
    )

    import signal

    node = InferenceController(config)

    def handle_signal(signum, frame):
        node.shutdown()

    signal.signal(signal.SIGTERM, handle_signal)

    node.run()


if __name__ == "__main__":
    main()
