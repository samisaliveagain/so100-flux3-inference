#!/usr/bin/env python3
"""Train a LeRobot policy (e.g. ACT) directly on the streaming dataloader.

Like ``repoch-train``, but instead of generating + downloading a LeRobot dataset it
takes a saved :class:`Recipe` (authored in the web app), resolves each label to a
cached, synchronised segment, and feeds the policy through
:func:`make_lerobot_segment_dataset`. All the LeRobot wiring (policy, processors, optimizer,
action-chunk sampling, checkpointing, repoch upload) is reused from ``train.py``; only
the data source changes.

Flags use draccus (like ``repoch-train``): field names verbatim with underscores.

```shell
uv run --project cookbook repoch-stream-lerobot-train \
    --recipe_id 30d30d09... \
    --repoch_url http://localhost:8000 \
    --policy.type act --batch_size 8 --steps 2000
```

Without a saved recipe, ``--recording_session_id`` + ``--state_streams`` /
``--action_streams`` / ``--cameras`` build a one-session recipe ad hoc.

Notes:
  * Targets MEAN_STD / MIN_MAX policies (ACT, diffusion). Segment stats have no
    quantiles, so quantile-normalised policies (pi0) won't normalise correctly.
  * Mapping cameras makes the server re-encode their video. ``--clip_access`` says how
    frames are read: ``cache`` decodes each clip once, at ``--image_size``, into a cache
    shared by the workers (``--clip_cache_gb``, default half the available memory);
    ``seek`` decodes each frame from the keyframe before it and needs no cache;
    ``windowed`` decodes clips a window of segments at a time. ``auto`` (the default)
    caches when the decoded clips fit and seeks when they do not, and logs its choice.
  * Each epoch is one uniform shuffle in cache and seek access, on every machine.
    ``windowed`` is opt-in throughput at the cost of a window-local shuffle (each batch
    mixes fewer episodes; a warning says how many).
  * Camera normalisation stats come from up to ``--image_stats_clips`` segments per
    camera (16 by default; ``0`` = every segment, slower to start on large recipes).
  * ``--num_workers`` defaults to automatic: 0 below 8 CPUs, else min(8, CPUs // 4).
  * ``--image_transforms.enable=true`` turns on LeRobot's camera augmentation (the
    ``--dataset.image_transforms`` of ``lerobot-train``), applied per sample in the workers.
  * ``--resume true`` with ``--resume_path`` (a local checkpoint) or ``--repoch_model_id``
    restores the policy, optimiser, scheduler and step, and continues the sample order
    where the checkpoint left it; unset recipe fields come from the checkpoint. Without
    ``--resume``, ``--repoch_model_id`` fine-tunes as a new run. The progressive dataset
    does not resume.
  * ``--val_episodes`` holds episodes out of training (chosen from ``--seed``) and
    ``--eval_freq`` logs their loss as ``val/loss``.
"""

import datetime as dt
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat

import draccus
import torch
from lerobot.configs import parser
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import format_big_number, init_logging
from repoch_client.client_api.repoch import Repoch
from repoch_client.client_api.training import Recipe
from repoch_client.client_api.training.sampling import holdout_episodes

from ._util import (
    TRAIN_CONFIG_NAME,
    adhoc_recipe,
    collect_feature_names,
    lerobot_schema_mapping,
    load_recipe,
    tracker_averages,
    uint8_images_to_float,
)
from .lerobot_adapter import make_lerobot_segment_dataset
from .train import (
    RepochTrainConfig,
    load_resume_checkpoint,
    make_processors,
    start_training_run,
    update_policy,
)

logger = logging.getLogger(__name__)


@dataclass
class StreamTrainConfig(RepochTrainConfig):
    """RepochTrainConfig + streaming-dataloader fields (recipe from a session's labels)."""

    # Train from a saved recipe (its labels + fps + schema_mapping define everything below).
    # Mutually exclusive with the session/stream fields, which build a recipe ad-hoc.
    recipe_id: str | None = None
    recording_session_id: str | None = None
    fps: float = 10.0
    cameras: list[str] = field(default_factory=list)
    state_streams: str = "observation.state"  # comma-separated source stream names
    action_streams: str = "action"
    label_filter: str | None = None
    image_stats_samples: int = 200
    image_size: list[int] | None = None  # [height, width] to downscale camera frames to
    # Camera normalisation stats from up to N segments per camera (None = 16; 0 = every one).
    image_stats_clips: int | None = None
    clip_cache_gb: float | None = None  # decoded-clip budget per process (None = automatic)
    clip_cache_dir: str | None = None  # parent of the shared clip files (None = client cache)
    # Shuffle within windows of N segments, which starts sooner (None = as many as fit).
    window_segments: int | None = None
    prefetch_threads: int | None = None  # clip decode-ahead threads (None = automatic)
    # Frame scaler: cv2 (INTER_AREA, exact), pyav (faster) or auto (cv2 unless windowed
    # access overflows the cache).
    resize_backend: str = "auto"
    # How frames are read: auto, cache (whole clips), seek (single frames) or windowed.
    clip_access: str = "auto"
    num_workers: int | None = None  # DataLoader workers (None = automatic, from the CPU count)
    # Train-immediately: start on ready segments and stream the rest in the background.
    progressive: bool = False
    # Progressive only: freeze normalisation stats from the first N ready segments
    # (1 = truly immediate; <=0 = wait for all segments => exact combined stats).
    stats_warmup_segments: int = 1
    # The dataset serves frames as uint8 and the loop divides by 255 on the device.
    uint8_images: bool = True
    # Episodes held out of training for validation: below 1 a fraction of the episodes
    # (rounded, at least one), 1 or more a count. Chosen by a permutation seeded with
    # --seed; at least one episode always trains. Map-style dataset only.
    val_episodes: float | None = None
    # Mean loss over the held-out episodes every N steps, logged as val/loss (0 = off).
    eval_freq: int = 0

    # Where the training sampler stood at the last checkpoint, so a resume continues it.
    sampler_epoch: int = field(init=False, default=0)
    sampler_offset: int = field(init=False, default=0)
    train_samples: int | None = field(init=False, default=None)


# Recipe fields a resume takes from the checkpoint when neither recipe flag is given.
_RECIPE_FIELDS = (
    "recipe_id",
    "recording_session_id",
    "fps",
    "cameras",
    "state_streams",
    "action_streams",
    "label_filter",
)


def _build_recipe(repoch: Repoch, cfg: StreamTrainConfig) -> Recipe:
    if cfg.recipe_id and cfg.recording_session_id:
        raise SystemExit("Provide only one of --recipe_id / --recording_session_id, not both")
    adhoc = None
    if cfg.recording_session_id:
        adhoc = adhoc_recipe(
            repoch,
            cfg.recording_session_id,
            fps=cfg.fps,
            schema_mapping=lerobot_schema_mapping(
                _split(cfg.state_streams), _split(cfg.action_streams), cfg.cameras
            ),
            label_filter=cfg.label_filter,
        )
    return load_recipe(repoch, recipe_id=cfg.recipe_id, adhoc=adhoc)


def _split(csv: str) -> list[str]:
    return [s.strip() for s in csv.split(",") if s.strip()]


def _saved_train_config(checkpoint_path: Path | None) -> dict:
    """The ``train_config.json`` a checkpoint was saved with (``{}`` if absent)."""
    if checkpoint_path is None:
        return {}
    path = Path(checkpoint_path) / "pretrained_model" / TRAIN_CONFIG_NAME
    return json.loads(path.read_text()) if path.is_file() else {}


# Fields that define what the policy trains on. A resume takes each from the checkpoint
# unless the command line sets it, so a restart never silently changes the data.
# Machine-specific knobs (workers, clip access, budgets, device) always come from the
# command line.
_DATA_FIELDS = (
    "image_size",
    "image_stats_samples",
    "image_stats_clips",
    "val_episodes",
    "seed",
    "uint8_images",
    "batch_size",
    "image_transforms",
)


def _given_on_command_line(name: str, argv: list[str]) -> bool:
    """Whether ``--name`` (or ``--name=`` / a nested ``--name.``) appears in ``argv``."""
    flag = f"--{name}"
    return any(a == flag or a.startswith((flag + "=", flag + ".")) for a in argv)


def _adopt_saved_recipe(cfg: StreamTrainConfig, saved: dict) -> None:
    """Take the recipe fields from ``saved`` when ``cfg`` names no recipe or session."""
    if cfg.recipe_id or cfg.recording_session_id:
        return
    for name in _RECIPE_FIELDS:
        if name in saved:
            setattr(cfg, name, saved[name])
    logger.info(
        "Resuming on the checkpoint's data: recipe %s, session %s",
        cfg.recipe_id,
        cfg.recording_session_id,
    )


def _adopt_saved_data(cfg: StreamTrainConfig, saved: dict, argv: list[str]) -> list[str]:
    """Take the data-defining fields from ``saved`` that ``argv`` does not set; returns them."""
    adopted: list[str] = []
    for name in _DATA_FIELDS:
        if name not in saved or _given_on_command_line(name, argv):
            continue
        value = saved[name]
        if name == "image_transforms" and isinstance(value, dict):
            try:
                value = draccus.decode(type(cfg.image_transforms), value)
            except Exception as exc:  # noqa: BLE001 - keep the command line's transforms
                logger.warning("Could not read the checkpoint's image_transforms (%s)", exc)
                continue
        setattr(cfg, name, value)
        adopted.append(name)
    if adopted:
        logger.info("Resuming with the checkpoint's %s", ", ".join(adopted))
    return adopted


def resume_position(saved: dict, step: int, batch_size: int, train_samples: int) -> tuple[int, int]:
    """The training sampler's ``(epoch, offset)`` after ``step`` steps of a checkpoint.

    Uses the position the checkpoint recorded when it is for the same ``train_samples``;
    otherwise (an older checkpoint) counts ``step`` batches of ``batch_size``, each epoch
    ending in a partial batch. A checkpoint over a different number of samples restarts
    its epoch at 0, with a warning, since its order cannot be continued.
    """
    recorded = saved.get("train_samples")
    if recorded is None:
        per_epoch = math.ceil(train_samples / batch_size)
        return step // per_epoch, (step % per_epoch) * batch_size
    epoch, offset = int(saved.get("sampler_epoch", 0)), int(saved.get("sampler_offset", 0))
    if recorded != train_samples:
        logger.warning(
            "The checkpoint trained on %d samples per epoch and this run has %d, so its "
            "sample order cannot continue; starting epoch %d from the beginning.",
            recorded,
            train_samples,
            epoch,
        )
        return epoch, 0
    return epoch, offset


def _warn_on_changed_order(cfg: StreamTrainConfig, saved: dict) -> None:
    for name in ("seed", "val_episodes"):
        if name in saved and saved[name] != getattr(cfg, name):
            logger.warning(
                "--%s is %r but the checkpoint used %r: the sample order and held-out "
                "episodes will differ from the run being resumed.",
                name,
                getattr(cfg, name),
                saved[name],
            )


def _policy_batch(batch: dict, device: torch.device, uint8_images: bool, preprocessor) -> dict:
    """A loader batch on ``device``, images as float, through the policy's preprocessor."""
    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    if uint8_images:
        batch = uint8_images_to_float(batch)
    return preprocessor(batch)


def validation_loss(policy, loader, *, device, uint8_images: bool, preprocessor, use_amp: bool):
    """The policy's mean loss per frame over ``loader``, in eval mode and without gradients.

    Leaves the policy in train mode.
    """
    policy.eval()
    if getattr(policy.config, "use_vae", False) and hasattr(policy, "model"):
        # ACT's eval-mode forward skips the VAE encoder and cannot compute its loss; the
        # model flag alone keeps the posterior (the original ACT validation) while every
        # dropout stays off.
        policy.model.training = True
    total, frames = 0.0, 0
    try:
        with torch.no_grad():
            for raw in loader:
                batch = _policy_batch(raw, device, uint8_images, preprocessor)
                n = len(raw["index"])
                if use_amp and device.type == "cuda":
                    with torch.autocast(device_type="cuda"):
                        loss, _ = policy.forward(batch)
                else:
                    loss, _ = policy.forward(batch)
                total += float(loss) * n
                frames += n
    finally:
        policy.train()
    return total / max(frames, 1)


def _resolve_num_workers(requested: int | None) -> int:
    """``requested`` if set, else a worker count for this machine's CPUs."""
    if requested is not None:
        return requested
    cpus = os.cpu_count() or 1
    # Workers share the decoded clips, so they cost CPU, not memory: none on a small
    # machine, else a quarter of the CPUs up to 8 (augmentation is CPU-bound in them).
    return 0 if cpus < 8 else min(8, cpus // 4)


@parser.wrap()
def repoch_stream_lerobot_train(cfg: StreamTrainConfig):
    """Train a LeRobot policy on the streaming segment dataloader."""
    init_logging()
    logger.info(pformat(vars(cfg)))

    if cfg.resume and cfg.progressive:
        raise SystemExit(
            "The progressive dataset does not resume; drop --progressive to resume this run."
        )
    if cfg.resume and not (cfg.resume_path or cfg.repoch_model_id):
        raise SystemExit("--resume needs --resume_path or --repoch_model_id.")
    if cfg.val_episodes and cfg.progressive:
        raise SystemExit("--val_episodes needs the map-style dataset; drop --progressive.")
    if cfg.repoch_url:
        os.environ["REPOCH_BASE_URL"] = cfg.repoch_url

    source_version_id = load_resume_checkpoint(cfg)
    saved = _saved_train_config(cfg.checkpoint_path) if cfg.resume else {}
    if cfg.resume:
        _adopt_saved_recipe(cfg, saved)
        _adopt_saved_data(cfg, saved, sys.argv[1:])
        _warn_on_changed_order(cfg, saved)
    if cfg.eval_freq > 0 and not cfg.val_episodes:
        raise SystemExit("--eval_freq needs held-out episodes; set --val_episodes.")

    if cfg.policy is None:
        raise SystemExit("A policy is required, e.g. --policy.type=act")

    if cfg.seed is None:
        # Recorded in the checkpoints, so the run can resume its order and split.
        cfg.seed = random.randrange(2**31)
    set_seed(cfg.seed)

    if cfg.device is None:
        cfg.device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    device = torch.device(cfg.device)

    if not cfg.job_name:
        cfg.job_name = f"stream_{cfg.policy.type}"
    if not cfg.output_dir:
        now = dt.datetime.now()
        cfg.output_dir = Path("outputs/train") / f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{cfg.job_name}"
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.use_policy_training_preset and cfg.optimizer is None:
        cfg.optimizer = cfg.policy.get_optimizer_preset()
        cfg.scheduler = cfg.policy.get_scheduler_preset()

    repoch = Repoch()
    run = None
    try:
        # --- Streaming dataset (the swap) ---
        recipe = _build_recipe(repoch, cfg)
        # A saved recipe sets the rate; the checkpoint records it for inference to run at.
        cfg.fps = recipe.fps
        drop_n = getattr(cfg.policy, "drop_n_last_frames", None)
        if cfg.progressive:
            logger.info(
                "Resolving recipe (progressive): training starts as soon as the first "
                "segment is ready; the rest stream in the background."
            )
        else:
            logger.info("Resolving recipe and building/fetching segments...")
        optional = {}
        if cfg.image_stats_clips is not None:
            optional["image_stats_clips"] = cfg.image_stats_clips
        dataset = make_lerobot_segment_dataset(
            repoch,
            recipe,
            progressive=cfg.progressive,
            stats_warmup_segments=cfg.stats_warmup_segments,
            image_stats_samples=cfg.image_stats_samples,
            image_size=tuple(cfg.image_size) if cfg.image_size else None,
            image_dtype="uint8" if cfg.uint8_images else "float32",
            seed=cfg.seed,
            clip_cache_bytes=int(cfg.clip_cache_gb * 2**30) if cfg.clip_cache_gb else None,
            clip_cache_dir=cfg.clip_cache_dir,
            window_segments=cfg.window_segments,
            prefetch_threads=cfg.prefetch_threads,
            resize_backend=cfg.resize_backend,
            clip_access=cfg.clip_access,
            image_transforms=cfg.image_transforms,
            **optional,
        )
        logger.info(
            "Streaming dataset: %d frames across %d episodes%s; features=%s",
            dataset.num_frames,
            dataset.num_episodes,
            " (est.)" if cfg.progressive else "",
            {k: v["shape"] for k, v in dataset.meta.features.items()},
        )

        cfg.feature_names = collect_feature_names(dataset.meta.features)

        # --- Policy + processors + optimizer (LeRobot) ---
        policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta).to(device)
        dataset.set_delta_timestamps(resolve_delta_timestamps(cfg.policy, dataset.meta))

        preprocessor, postprocessor = make_processors(cfg, policy, dataset.meta.stats, device)
        optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)
        start_step = 0
        if cfg.resume:
            start_step, optimizer, lr_scheduler = load_training_state(
                cfg.checkpoint_path, optimizer, lr_scheduler
            )
            logger.info("Resumed from step %d", start_step)

        # --- DataLoader ---
        # The dataset drops each episode's trailing frames itself (what LeRobot's
        # EpisodeAwareSampler does). The map-style path shuffles through the dataset's
        # segment-window sampler so decoded clips stay hot; the progressive IterableDataset
        # shuffles inline.
        if drop_n is not None:
            dataset.set_drop_n_last_frames(drop_n)
        cfg.num_workers = _resolve_num_workers(cfg.num_workers)
        logger.info(
            "DataLoader workers: %d; clip access: %s (the client's INFO log has the reason)",
            cfg.num_workers,
            dataset.clip_access,
        )
        held_out = []
        if cfg.val_episodes:
            held_out = holdout_episodes(dataset.num_episodes, cfg.val_episodes, cfg.seed).tolist()
            logger.info(
                "Validation: %d of %d episodes held out (%s)",
                len(held_out),
                dataset.num_episodes,
                held_out,
            )
        sampler = None
        epoch = offset = 0
        train_samples, train_episodes = dataset.num_frames, dataset.num_episodes
        if not cfg.progressive:
            sampler = dataset.sampler(exclude_episodes=held_out)
            train_samples, train_episodes = len(sampler), dataset.num_episodes - len(held_out)
            if cfg.resume:
                epoch, offset = resume_position(
                    saved, start_step, int(saved.get("batch_size") or cfg.batch_size), train_samples
                )
                logger.info("Sampler resumes at epoch %d, sample %d", epoch, offset)
            sampler.set_position(epoch, offset)
        loader_kw = {
            "num_workers": cfg.num_workers,
            "batch_size": cfg.batch_size,
            "pin_memory": device.type == "cuda",
            "drop_last": False,
            "prefetch_factor": 2 if cfg.num_workers > 0 else None,
        }
        dataloader = torch.utils.data.DataLoader(dataset, sampler=sampler, **loader_kw)
        dl_iter = cycle(dataloader)
        val_loader = None
        if held_out and cfg.eval_freq > 0:
            val_loader = torch.utils.data.DataLoader(
                dataset,
                sampler=dataset.sequential_sampler(held_out),
                persistent_workers=cfg.num_workers > 0,
                **loader_kw,
            )

        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
        train_tracker = MetricsTracker(
            cfg.batch_size, train_samples, train_episodes, train_metrics, initial_step=start_step
        )

        # --- The run as a Repoch artefact, with the recipe it streamed from ---
        if cfg.upload_to_repoch:
            run = start_training_run(repoch, cfg, source_version_id)
            # A resumed artefact already records its recipe.
            if cfg.recipe_id and not (cfg.resume and cfg.repoch_model_id):
                run.trained_on_recipe(cfg.recipe_id)

        # --- Training loop ---
        logger.info("Starting training (steps %d to %d)", start_step + 1, cfg.steps)
        logger.info(
            "Learnable params: %s", format_big_number(sum(p.numel() for p in policy.parameters()))
        )
        policy.train()
        position = [epoch, offset] if sampler is not None else None
        for step in range(start_step + 1, cfg.steps + 1):
            start_time = time.perf_counter()
            raw = next(dl_iter)
            if position is not None:
                # Batches never straddle an epoch (drop_last=False), so this tracks the
                # sampler exactly; checkpoints record it for a resume.
                position[1] += len(raw["index"])
                if position[1] >= train_samples:
                    position[:] = [position[0] + 1, 0]
            batch = _policy_batch(raw, device, cfg.uint8_images, preprocessor)
            train_tracker.dataloading_s = time.perf_counter() - start_time

            train_tracker, _ = update_policy(
                train_tracker,
                policy,
                batch,
                optimizer,
                cfg.optimizer.grad_clip_norm,
                device=device,
                lr_scheduler=lr_scheduler,
                use_amp=cfg.use_amp,
            )
            train_tracker.step()

            is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
            is_saving_step = cfg.save_checkpoint and (
                step % cfg.save_freq == 0 or step == cfg.steps
            )
            # Read before reset_averages(): a step that both logs and saves would
            # otherwise summarise the checkpoint with meters that have just been zeroed.
            averages = (
                tracker_averages(train_metrics)
                if run is not None and (is_log_step or is_saving_step)
                else {}
            )

            if is_log_step:
                logger.info(train_tracker)
                if run is not None:
                    run.log(averages, step=step)
                train_tracker.reset_averages()

            if val_loader is not None and step % cfg.eval_freq == 0:
                val_loss = validation_loss(
                    policy,
                    val_loader,
                    device=device,
                    uint8_images=cfg.uint8_images,
                    preprocessor=preprocessor,
                    use_amp=cfg.use_amp,
                )
                logger.info("step:%s val/loss:%.4f", format_big_number(step), val_loss)
                if run is not None:
                    run.log({"val/loss": val_loss}, step=step)

            if is_saving_step:
                if position is not None:
                    cfg.sampler_epoch, cfg.sampler_offset = position
                    cfg.train_samples = train_samples
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                save_checkpoint(
                    checkpoint_dir=checkpoint_dir,
                    step=step,
                    cfg=cfg,
                    policy=policy,
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                )
                update_last_checkpoint(checkpoint_dir)
                if run is not None:
                    run.save_checkpoint(checkpoint_dir, step=step, summary=averages)

        logger.info("Training complete")
    finally:
        # The run waits for its queued checkpoints, then Repoch.close() flushes
        # what the metric buffers still hold.
        if run is not None:
            run.close()
        repoch.close()


def main():
    """Entry point for the repoch-stream-lerobot-train command."""
    repoch_stream_lerobot_train()


if __name__ == "__main__":
    main()
