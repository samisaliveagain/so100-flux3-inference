"""Present Repoch's episode-aware datasets through LeRobot's dataset contract.

LeRobot policies expect ``dataset.meta.{features, stats, episodes, fps}`` and samples of
*raw* tensors with ``delta_timestamps`` stacking and ``*_is_pad`` masks (the policy's
preprocessor normalises). :class:`LeRobotSegmentDataset` wraps
:class:`~repoch_client.client_api.training.EpisodeSegmentDataset`;
:class:`ProgressiveLeRobotSegmentDataset` wraps the progressive sibling. Both serve raw
samples and reshape :class:`DatasetInfo` into that ``meta``; use
:func:`make_lerobot_segment_dataset` to pick one.

Constraints: segment stats carry no quantiles, so quantile-normalised policies (pi0)
won't normalise correctly; MEAN_STD / MIN_MAX policies (ACT, diffusion) are fine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from repoch_client.client_api.training import (
    DatasetInfo,
    EpisodeSegmentDataset,
    NoNormalization,
    Normalization,
    ProgressiveEpisodeSegmentDataset,
    Recipe,
)

try:
    from torch.utils.data import IterableDataset as _IterableDataset
except ImportError:  # pragma: no cover
    _IterableDataset = object


class LeRobotSegmentMeta:
    """``LeRobotDatasetMetadata`` stand-in built from a :class:`DatasetInfo`."""

    def __init__(self, info: DatasetInfo):
        self._info = info
        self.fps = info.fps
        self.features = {}
        for name, spec in info.features.items():
            if spec.kind == "video":
                self.features[name] = {
                    "dtype": "video",
                    "shape": spec.shape,
                    "names": ["channels", "height", "width"],
                }
            else:
                self.features[name] = {"dtype": "float32", "shape": spec.shape, "names": spec.names}
        self.stats = {}
        for name, st in info.stats.items():
            shape = (-1, 1, 1) if info.features[name].kind == "video" else (-1,)
            self.stats[name] = {
                "mean": np.asarray(st.mean, dtype=np.float32).reshape(shape),
                "std": np.asarray(st.std, dtype=np.float32).reshape(shape),
                "min": np.asarray(st.min, dtype=np.float32).reshape(shape),
                "max": np.asarray(st.max, dtype=np.float32).reshape(shape),
                "count": np.array([st.count], dtype=np.float32),
            }

    @property
    def episodes(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "episode_index": e.episode_index,
                    "dataset_from_index": e.dataset_from_index,
                    "dataset_to_index": e.dataset_to_index,
                    "length": e.length,
                }
                for e in self._info.episodes
            ],
            columns=["episode_index", "dataset_from_index", "dataset_to_index", "length"],
        )

    @property
    def total_episodes(self) -> int:
        return self._info.num_episodes

    @property
    def total_frames(self) -> int:
        return self._info.num_frames


class _LeRobotSegmentBase:
    """What both adapters share: LeRobot-facing configuration over an inner dataset."""

    _inner: EpisodeSegmentDataset | ProgressiveEpisodeSegmentDataset

    def _init_meta(self, recipe: Recipe) -> None:
        self.meta = LeRobotSegmentMeta(self._inner.info)
        self.fps = recipe.fps

    def set_delta_timestamps(self, delta_timestamps: dict | None) -> None:
        """Seconds-based ``delta_timestamps`` (from ``resolve_delta_timestamps``) -> lattice offsets.

        Any feature may be stacked, images included (e.g. diffusion's observation history):
        a stacked image is served ``(T, C, H, W)`` while ``meta.features`` keeps the
        per-frame ``(C, H, W)`` LeRobot expects.
        """
        self._inner.set_temporal_offsets(
            {
                feat: [round(d * self.fps) for d in deltas]
                for feat, deltas in (delta_timestamps or {}).items()
            }
        )

    def set_drop_n_last_frames(self, n: int) -> None:
        self._inner.set_drop_n_last_frames(n)

    @property
    def num_frames(self) -> int:
        return self._inner.info.num_frames

    @property
    def num_episodes(self) -> int:
        return self._inner.info.num_episodes

    @property
    def clip_access(self) -> str:
        """How camera frames are read once settled: ``cache``, ``seek`` or ``windowed``."""
        return self._inner.clip_access

    @staticmethod
    def _to_lerobot(sample: dict) -> dict:
        import torch

        sample["task_index"] = torch.tensor(0, dtype=torch.int64)
        return sample


class LeRobotSegmentDataset(_LeRobotSegmentBase):
    """Map-style: resolves every segment up front; any sampler / ``shuffle=True`` works."""

    progressive = False

    def __init__(self, repoch, recipe: Recipe, **kw):
        self._inner = EpisodeSegmentDataset(repoch, recipe, normalization=NoNormalization(), **kw)
        self._init_meta(recipe)

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, i: int) -> dict:
        return self._to_lerobot(self._inner[i])

    def sampler(self, **kw):
        """The inner dataset's decode-friendly ``DataLoader`` sampler (segment windows)."""
        return self._inner.sampler(**kw)

    def sequential_sampler(self, episodes):
        """The inner dataset's in-order sampler over ``episodes``, for validation."""
        return self._inner.sequential_sampler(episodes)


class ProgressiveLeRobotSegmentDataset(_LeRobotSegmentBase, _IterableDataset):
    """Iterable: streams as segments become ready; ``meta.stats`` are fixed from the first
    ``stats_warmup_segments`` (``<= 0`` waits for all). Use ``shuffle=False``, no sampler."""

    progressive = True

    def __init__(self, repoch, recipe: Recipe, *, stats_warmup_segments: int = 1, **kw):
        super().__init__()
        # LeRobot bakes stats into its preprocessor once, so meta.stats are fixed from the
        # warm-up segments; samples stay raw (the preprocessor normalises).
        self._inner = ProgressiveEpisodeSegmentDataset(
            repoch, recipe, normalization=_RawAfterWarmup(stats_warmup_segments), **kw
        )
        self._init_meta(recipe)

    def __iter__(self):
        return (self._to_lerobot(s) for s in self._inner)


def make_lerobot_segment_dataset(
    repoch,
    recipe: Recipe,
    *,
    progressive: bool = False,
    stats_warmup_segments: int = 1,
    image_stats_samples: int = 200,
    image_stats_clips: int | None = 16,
    image_size: tuple[int, int] | None = None,
    seed: int | None = None,
    clip_cache_bytes: int | None = None,
    clip_cache_dir: str | None = None,
    window_segments: int | None = None,
    prefetch_threads: int | None = None,
    resize_backend: str = "auto",
    clip_access: str = "auto",
    image_dtype: str = "float32",
    image_transforms=None,
    poll_interval: float = 2.0,
    timeout: float = 1800.0,
    max_parallel: int = 8,
) -> LeRobotSegmentDataset | ProgressiveLeRobotSegmentDataset:
    """A recipe's segments shaped for ``make_policy`` / ``make_pre_post_processors``.

    Call ``set_delta_timestamps`` and ``set_drop_n_last_frames`` on the result before
    iterating; for the map-style result, pass ``sampler=dataset.sampler()`` to the
    ``DataLoader`` so clips decode ahead of the batches. Pixel stats come from up to
    ``image_stats_clips`` segments per camera (``0`` = every segment); ``window_segments``
    and ``resize_backend="pyav"`` opt into faster start-up. ``clip_access`` picks whole-clip
    caching, single-frame seeking or windowed decoding (``"auto"``: cache if the decoded
    clips fit, else seek; both shuffle uniformly). The video knobs are documented
    on :class:`~repoch_client.client_api.training.EpisodeSegmentDataset`; with
    ``image_dtype="uint8"`` the caller converts images to float in ``[0, 1]`` (see
    :func:`~repoch_cookbook.training._util.uint8_images_to_float`) before the preprocessor.
    ``image_transforms`` is LeRobot's ``ImageTransformsConfig`` (``--dataset.image_transforms``
    in ``lerobot-train``); when its ``enable`` is true, each camera tensor passes through
    LeRobot's ``ImageTransforms`` in the worker, in ``image_dtype``.
    """
    image_transform = None
    if image_transforms is not None and image_transforms.enable:
        from lerobot.datasets.transforms import ImageTransforms

        image_transform = ImageTransforms(image_transforms)
    common = {
        "image_size": image_size,
        "image_stats_samples": image_stats_samples,
        "image_stats_clips": image_stats_clips,
        "seed": seed,
        "clip_cache_bytes": clip_cache_bytes,
        "clip_cache_dir": clip_cache_dir,
        "window_segments": window_segments,
        "prefetch_threads": prefetch_threads,
        "resize_backend": resize_backend,
        "clip_access": clip_access,
        "image_dtype": image_dtype,
        "image_transform": image_transform,
        "poll_interval": poll_interval,
        "timeout": timeout,
        "max_parallel": max_parallel,
    }
    if progressive:
        return ProgressiveLeRobotSegmentDataset(
            repoch, recipe, stats_warmup_segments=stats_warmup_segments, **common
        )
    return LeRobotSegmentDataset(repoch, recipe, **common)


class _RawAfterWarmup(Normalization):
    """Raw samples; only sets how many segments ``info.stats`` are built from (``<= 0`` = all)."""

    def __init__(self, warmup_segments: int):
        self.warmup_segments = warmup_segments if warmup_segments > 0 else None
