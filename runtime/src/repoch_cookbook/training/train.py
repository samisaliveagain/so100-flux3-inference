#!/usr/bin/env python3
"""
Simplified Repoch training script for LeRobot models.

This script provides a simplified training interface with Repoch integration for:
- Loading datasets from Repoch or local directories
- Uploading trained models to Repoch
- Resuming training from Repoch models

Example training with Repoch dataset:

```shell
repoch-train \
    --repoch_dataset_id=my_dataset_id \
    --policy.type=act \
    --batch_size=8 \
    --steps=50000 \
    --upload_to_repoch=true \
    --repoch_model_name=my_trained_model
```

Example training with local dataset:

```shell
repoch-train \
    --dataset.repo_id=lerobot/aloha_sim_transfer_cube \
    --policy.type=act \
    --batch_size=8 \
    --steps=50000
```

Example resuming from Repoch model (dataset is loaded from the checkpoint config):

```shell
repoch-train \
    --repoch_model_id=abc123 \
    --resume=true \
    --steps=100000
```

Example resuming from local checkpoint (dataset is loaded from the checkpoint config):

```shell
repoch-train \
    --resume_path=outputs/train/2026-02-05/21-20-54_act/checkpoints/000050 \
    --resume=true \
    --steps=100000
```

Example fine-tuning on a different dataset (a new run, forked from that checkpoint):

```shell
repoch-train \
    --repoch_model_id=abc123 \
    --repoch_dataset_id=new_dataset_id \
    --steps=100000
```

With `--upload_to_repoch=true` the run is one Repoch artefact and each checkpoint is a
version of it: `--resume` continues that artefact, anything else starts a new one with a
`forked_from` edge to the checkpoint it began at.
"""

import datetime as dt
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat
from typing import Any

import draccus
import torch
from lerobot.configs import parser
from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.sampler import EpisodeAwareSampler
from lerobot.datasets.transforms import ImageTransformsConfig
from lerobot.datasets.utils import cycle
from lerobot.optim import OptimizerConfig
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.optim.schedulers import LRSchedulerConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.hub import HubMixin
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import format_big_number, has_method, init_logging
from repoch_client import Repoch

from ._util import (
    TRAIN_CONFIG_NAME,
    TrainingRun,
    collect_feature_names,
    prepare_lerobot_model,
    tracker_averages,
    uint8_images_to_float,
)

logger = logging.getLogger(__name__)


def prepare_repoch_dataset(dataset_id: str, repoch_url: str | None = None) -> Path:
    """Download a dataset artefact from Repoch (cached) and return its local directory."""
    if repoch_url:
        os.environ["REPOCH_BASE_URL"] = repoch_url
    dataset_root, _version_id = Repoch().artefacts.prepare_artefact(dataset_id)
    return dataset_root


def prepare_repoch_model(
    model_id: str, repoch_url: str | None = None, version: int | str = "latest"
) -> tuple[Path, str]:
    """Download a model checkpoint artefact from Repoch (cached).

    Returns its directory and the id of the version that was resolved, which is
    what the run records as the checkpoint it continued or forked from.
    """
    if repoch_url:
        os.environ["REPOCH_BASE_URL"] = repoch_url
    return prepare_lerobot_model(Repoch(), model_id, version=version)


def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: dict,
    optimizer: torch.optim.Optimizer,
    grad_clip_norm: float,
    device: torch.device,
    lr_scheduler=None,
    use_amp: bool = False,
) -> tuple[MetricsTracker, dict]:
    """Perform a single training step to update the policy's weights.

    Args:
        train_metrics: MetricsTracker for logging
        policy: The policy to train
        batch: Input batch dictionary
        optimizer: The optimizer
        grad_clip_norm: Maximum gradient norm for clipping (0 = no clipping)
        device: Device to run on
        lr_scheduler: Optional learning rate scheduler
        use_amp: Whether to use automatic mixed precision

    Returns:
        Updated train_metrics and output dictionary from policy forward
    """
    start_time = time.perf_counter()
    policy.train()

    # Forward pass with optional AMP
    if use_amp and device.type == "cuda":
        with torch.autocast(device_type="cuda"):
            loss, output_dict = policy.forward(batch)
    else:
        loss, output_dict = policy.forward(batch)

    # Backward pass
    loss.backward()

    # Gradient clipping
    if grad_clip_norm > 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(
            policy.parameters(), float("inf"), error_if_nonfinite=False
        )

    # Optimizer step
    optimizer.step()
    optimizer.zero_grad()

    # Scheduler step
    if lr_scheduler is not None:
        lr_scheduler.step()

    # Policy-specific update (e.g., EMA for diffusion models)
    if has_method(policy, "update"):
        policy.update()

    # Update metrics
    train_metrics.loss = loss.item()
    train_metrics.grad_norm = float(grad_norm)
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time

    return train_metrics, output_dict


@dataclass
class RepochTrainConfig(HubMixin):
    """Configuration for simplified Repoch training."""

    # Repoch settings
    repoch_url: str | None = None
    repoch_dataset_id: str | None = None  # Download dataset from Repoch
    repoch_model_id: str | None = None  # Resume from Repoch model
    upload_to_repoch: bool = False  # Upload checkpoints to Repoch
    repoch_model_name: str | None = None
    repoch_model_description: str | None = None
    repoch_model_tags: list[str] | None = None
    # Ignored. A run is one artefact and its checkpoints are that artefact's
    # versions, so there is nothing left for a grouping tag to group. Kept so an
    # existing command line and a saved train_config.json still parse.
    repoch_series_name: str | None = None
    # Which version of --repoch_model_id to start from: an integer, a label or "latest".
    repoch_model_version: str = "latest"

    # Dataset settings (flat fields to avoid draccus nested config issues)
    # Use --dataset_repo_id for local datasets, --repoch_dataset_id for Repoch
    dataset_repo_id: str | None = None  # Local dataset repo_id (e.g., lerobot/aloha_sim)
    dataset_root: str | None = None  # Local dataset root path
    video_backend: str = "pyav"  # Video backend: pyav or opencv
    tolerance_s: float = 0.0001  # Time tolerance for frame alignment
    # Camera augmentation, LeRobot's --dataset.image_transforms under a top-level name
    # (``dataset`` is built by the trainer, not parsed): --image_transforms.enable=true.
    image_transforms: ImageTransformsConfig = field(default_factory=ImageTransformsConfig)

    # Policy settings
    policy: PreTrainedConfig | None = None
    peft: Any | None = None  # Parameter-efficient fine-tuning config
    output_dir: Path | None = None
    job_name: str | None = None
    resume: bool = False
    seed: int | None = 1000

    # Training parameters
    num_workers: int = 4
    # Copy each batch into page-locked RAM so the H2D transfer can be async
    # DMA. Set false to skip that copy and let the driver stage the transfer
    # itself; A/B per host class.
    pin_memory: bool = True
    # DataLoader prefetch factor (per worker). 2 is the PyTorch default.
    # Bump higher (e.g. 4) when each batch fetch is slow (network-backed
    # storage, CPU video decode) so workers stay ahead of the GPU.
    prefetch_factor: int = 2
    # Transport video frames as uint8 through collate/pin/H2D and convert to
    # float [0,1] on the GPU — 4x fewer bytes through the dataloader tail,
    # which is the measured data_s bottleneck on fast GPUs. Numerically
    # exact: sources are 8-bit so uint8 IS native fidelity.
    uint8_images: bool = False
    batch_size: int = 8
    steps: int = 200_000
    log_freq: int = 200
    save_checkpoint: bool = True
    save_freq: int = 20000

    # Optimizer settings (use policy presets by default)
    use_policy_training_preset: bool = True
    optimizer: OptimizerConfig | None = None
    scheduler: LRSchedulerConfig | None = None

    # Device settings
    device: str | None = None  # Auto-detect if None
    use_amp: bool = True  # Use automatic mixed precision

    # Resume from local checkpoint path
    resume_path: str | None = (
        None  # Local checkpoint dir (e.g., outputs/train/.../checkpoints/000050)
    )

    # Internal state (constructed during training, not user-configurable)
    dataset: DatasetConfig | None = field(init=False, default=None)
    checkpoint_path: Path | None = field(init=False, default=None)
    # Series names per non-image feature, recorded from the dataset so inference can map
    # the policy's combined state/action vectors onto the robot's series without --series.
    feature_names: dict[str, list[str]] | None = field(init=False, default=None)

    def _save_pretrained(self, save_directory: Path) -> None:
        """Save config to a directory for checkpoint compatibility."""
        with open(save_directory / TRAIN_CONFIG_NAME, "w") as f, draccus.config_type("json"):
            draccus.dump(self, f, indent=4)


def load_resume_checkpoint(cfg: RepochTrainConfig) -> str | None:
    """Point ``cfg`` at the checkpoint it starts from, downloading a Repoch one.

    With ``repoch_model_id`` the policy weights come from that artefact's
    ``repoch_model_version``; with ``resume`` (from that artefact or a local
    ``resume_path``) ``cfg.checkpoint_path`` is set too, so the optimiser, scheduler and
    step are restored beside the weights. A fine-tune (no ``resume``) takes the weights
    only and starts its own schedule at step 0. Returns the Repoch version id the weights
    came from, for the run's lineage, or ``None`` for a local or fresh start. Raises
    ``ValueError`` when ``resume_path`` has no ``pretrained_model``.
    """
    source_version_id: str | None = None
    if cfg.repoch_model_id:
        logger.info(f"Downloading model from Repoch: {cfg.repoch_model_id}")
        model_dir, source_version_id = prepare_repoch_model(
            cfg.repoch_model_id, cfg.repoch_url, cfg.repoch_model_version
        )
        pretrained_path = model_dir / "pretrained_model"
        if cfg.policy is None:
            cfg.policy = PreTrainedConfig.from_pretrained(str(pretrained_path))
        cfg.policy.pretrained_path = pretrained_path
        if cfg.resume:
            cfg.checkpoint_path = model_dir
        logger.info(f"Model downloaded to: {model_dir} (version {source_version_id})")
    elif cfg.resume and cfg.resume_path:
        local_checkpoint = Path(cfg.resume_path)
        if not local_checkpoint.exists():
            raise ValueError(f"Resume path does not exist: {local_checkpoint}")
        pretrained_path = local_checkpoint / "pretrained_model"
        if not pretrained_path.exists():
            raise ValueError(f"No pretrained_model directory found in: {local_checkpoint}")
        if cfg.policy is None:
            cfg.policy = PreTrainedConfig.from_pretrained(str(pretrained_path))
        cfg.policy.pretrained_path = pretrained_path
        cfg.checkpoint_path = local_checkpoint
        logger.info(f"Resuming from local checkpoint: {local_checkpoint}")
    return source_version_id


def make_processors(cfg: RepochTrainConfig, policy: PreTrainedPolicy, dataset_stats, device):
    """The policy's pre- and postprocessor, normalising with ``dataset_stats``.

    From a pretrained policy the saved processors are loaded with the device and the
    normaliser stats overridden; otherwise they are built fresh.
    """
    processor_kwargs = {}
    postprocessor_kwargs = {}
    if (cfg.policy.pretrained_path and not cfg.resume) or not cfg.policy.pretrained_path:
        processor_kwargs["dataset_stats"] = dataset_stats

    if cfg.policy.pretrained_path is not None:
        processor_kwargs["preprocessor_overrides"] = {
            "device_processor": {"device": device.type},
            "normalizer_processor": {
                "stats": dataset_stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
        }
        postprocessor_kwargs["postprocessor_overrides"] = {
            "unnormalizer_processor": {
                "stats": dataset_stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            },
        }

    return make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )


def start_training_run(
    client: Repoch, cfg: RepochTrainConfig, source_version_id: str | None
) -> TrainingRun:
    """The run as a Repoch artefact: its checkpoints are the artefact's versions.

    A resume continues the artefact it resumed from, and its first new checkpoint's
    parent is the resumed one; a fine-tune from ``repoch_model_id`` starts a new
    artefact with a ``forked_from`` edge (a parent has to be a version of the same
    artefact). The caller records what the run trained on.
    """
    if cfg.repoch_series_name:
        logger.warning(
            "--repoch_series_name is ignored: this run's checkpoints are versions "
            "of one artefact, so they need no grouping tag."
        )
    resumed = cfg.resume and cfg.repoch_model_id
    run = TrainingRun.start(
        client,
        name=cfg.repoch_model_name or f"{cfg.job_name}_{dt.datetime.now():%Y%m%d-%H%M%S}",
        cfg=cfg,
        policy_type=cfg.policy.type,
        description=cfg.repoch_model_description,
        tags=cfg.repoch_model_tags,
        resumed_artefact_id=cfg.repoch_model_id if resumed else None,
        resumed_version_id=source_version_id if resumed else None,
    )
    if cfg.repoch_model_id and not cfg.resume:
        run.forked_from(cfg.repoch_model_id, source_version_id)
    return run


@parser.wrap()
def repoch_train(cfg: RepochTrainConfig):
    """Main function to train a policy with Repoch integration."""
    init_logging()
    logger.info(pformat(vars(cfg)))

    source_version_id = load_resume_checkpoint(cfg)

    # If no dataset was explicitly provided, load it from the checkpoint config
    if cfg.resume and not cfg.repoch_dataset_id and not cfg.dataset_repo_id and cfg.checkpoint_path:
        checkpoint_config_path = cfg.checkpoint_path / "pretrained_model" / TRAIN_CONFIG_NAME
        if checkpoint_config_path.exists():
            import json

            with open(checkpoint_config_path) as f:
                saved_cfg = json.load(f)
            if saved_cfg.get("repoch_dataset_id"):
                cfg.repoch_dataset_id = saved_cfg["repoch_dataset_id"]
                logger.info(f"Using dataset from checkpoint config: {cfg.repoch_dataset_id}")
            elif saved_cfg.get("dataset_repo_id"):
                cfg.dataset_repo_id = saved_cfg["dataset_repo_id"]
                cfg.dataset_root = saved_cfg.get("dataset_root") or (
                    saved_cfg.get("dataset", {}).get("root")
                )
                logger.info(f"Using dataset from checkpoint config: {cfg.dataset_repo_id}")

    # Determine dataset source and build DatasetConfig
    if cfg.repoch_dataset_id:
        # Download from Repoch
        logger.info(f"Downloading dataset from Repoch: {cfg.repoch_dataset_id}")
        dataset_root = prepare_repoch_dataset(cfg.repoch_dataset_id, cfg.repoch_url)
        cfg.dataset = DatasetConfig(
            repo_id=cfg.repoch_dataset_id,
            root=str(dataset_root),
            video_backend=cfg.video_backend,
            image_transforms=cfg.image_transforms,
        )
        logger.info(f"Dataset downloaded to: {dataset_root}")
    elif cfg.dataset_repo_id:
        # Use local dataset
        cfg.dataset = DatasetConfig(
            repo_id=cfg.dataset_repo_id,
            root=cfg.dataset_root,
            video_backend=cfg.video_backend,
            image_transforms=cfg.image_transforms,
        )
        logger.info(f"Using local dataset: {cfg.dataset_repo_id}")
    else:
        raise ValueError(
            "Dataset is not configured. Please specify either:\n"
            "  --repoch_dataset_id=<id>  (download from Repoch)\n"
            "  --dataset_repo_id=<repo>  (use local dataset)"
        )

    # Validate policy configuration
    if cfg.policy is None:
        raise ValueError(
            "Policy is not configured. Please specify a policy with `--policy.type` "
            "or resume from a Repoch model with `--repoch_model_id` and `--resume=true`."
        )

    # Set job name
    if not cfg.job_name:
        cfg.job_name = f"{cfg.policy.type}"

    # Set output directory
    if not cfg.output_dir:
        now = dt.datetime.now()
        train_dir = f"{now:%Y-%m-%d}/{now:%H-%M-%S}_{cfg.job_name}"
        cfg.output_dir = Path("outputs/train") / train_dir

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {cfg.output_dir}")

    # Set optimizer/scheduler from policy presets
    if cfg.use_policy_training_preset and cfg.optimizer is None:
        cfg.optimizer = cfg.policy.get_optimizer_preset()
        cfg.scheduler = cfg.policy.get_scheduler_preset()

    # Set device
    if cfg.device is None:
        if torch.cuda.is_available():
            cfg.device = "cuda"
        elif torch.backends.mps.is_available():
            cfg.device = "mps"
        else:
            cfg.device = "cpu"
    device = torch.device(cfg.device)
    logger.info(f"Using device: {device}")

    # Set seed
    if cfg.seed is not None:
        set_seed(cfg.seed)

    # Enable CUDA optimizations
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    # Create dataset
    logger.info("Creating dataset")
    if cfg.uint8_images:
        # Ship decoded frames as uint8 through the dataloader tail; the float
        # conversion happens on-GPU in the train loop. Wrapping the decode
        # function keeps this backend-agnostic (both lerobot backends end with
        # frames/255 -> float32, so the x255 round-trip is bit-exact). The
        # patch targets the name the dataset call-site uses; DataLoader workers
        # inherit it via fork (Linux) — a spawn start-method would lose it.
        from lerobot.datasets import lerobot_dataset as _lds

        _orig_decode = _lds.decode_video_frames

        def _decode_uint8(*args, **kwargs):
            frames = _orig_decode(*args, **kwargs)
            return (frames * 255.0).round().clamp_(0, 255).to(torch.uint8)

        _lds.decode_video_frames = _decode_uint8
        logger.info("uint8_images: frames transported as uint8; float conversion on GPU")
    dataset = make_dataset(cfg)
    cfg.feature_names = collect_feature_names(dataset.meta.features)

    # Create policy
    logger.info("Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
    )
    policy = policy.to(device)

    # Create processors
    preprocessor, postprocessor = make_processors(cfg, policy, dataset.meta.stats, device)

    # Create optimizer and scheduler
    logger.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)

    # Load training state if resuming
    step = 0
    if cfg.resume and cfg.checkpoint_path:
        step, optimizer, lr_scheduler = load_training_state(
            cfg.checkpoint_path, optimizer, lr_scheduler
        )
        logger.info(f"Resumed from step {step}")

    # Log training info
    num_learnable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    num_total_params = sum(p.numel() for p in policy.parameters())
    logger.info(f"Steps: {cfg.steps} ({format_big_number(cfg.steps)})")
    logger.info(f"Dataset frames: {dataset.num_frames} ({format_big_number(dataset.num_frames)})")
    logger.info(f"Dataset episodes: {dataset.num_episodes}")
    logger.info(f"Batch size: {cfg.batch_size}")
    logger.info(
        f"Learnable parameters: {num_learnable_params} ({format_big_number(num_learnable_params)})"
    )
    logger.info(f"Total parameters: {num_total_params} ({format_big_number(num_total_params)})")

    # Create dataloader
    if hasattr(cfg.policy, "drop_n_last_frames"):
        shuffle = False
        sampler = EpisodeAwareSampler(
            dataset.meta.episodes["dataset_from_index"],
            dataset.meta.episodes["dataset_to_index"],
            drop_n_last_frames=cfg.policy.drop_n_last_frames,
            shuffle=True,
        )
    else:
        shuffle = True
        sampler = None

    dataloader = torch.utils.data.DataLoader(
        dataset,
        num_workers=cfg.num_workers,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        pin_memory=cfg.pin_memory and device.type == "cuda",
        drop_last=False,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
    )
    dl_iter = cycle(dataloader)

    # Initialize metrics tracking
    train_metrics = {
        "loss": AverageMeter("loss", ":.3f"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "update_s": AverageMeter("updt_s", ":.3f"),
        "dataloading_s": AverageMeter("data_s", ":.3f"),
    }
    train_tracker = MetricsTracker(
        cfg.batch_size,
        dataset.num_frames,
        dataset.num_episodes,
        train_metrics,
        initial_step=step,
    )

    # The run as a Repoch artefact: its checkpoints are this artefact's versions,
    # its loss curve is this artefact's metrics, and what it trained on is an edge.
    repoch_client = None
    run = None
    if cfg.upload_to_repoch:
        if cfg.repoch_url:
            os.environ["REPOCH_BASE_URL"] = cfg.repoch_url
        repoch_client = Repoch()
        run = start_training_run(repoch_client, cfg, source_version_id)
        if cfg.repoch_dataset_id:
            run.trained_on_artefact(cfg.repoch_dataset_id)

    # Training loop
    logger.info("Starting training")
    policy.train()

    try:
        _train_loop(
            cfg,
            step=step,
            device=device,
            dl_iter=dl_iter,
            policy=policy,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            train_tracker=train_tracker,
            train_metrics=train_metrics,
            run=run,
        )
    finally:
        # Telemetry buffered by the last steps goes out whether the run finished
        # or fell over, since a crashed run's curve is the one worth reading.
        if run is not None:
            run.close()

    logger.info("Training complete")


def _train_loop(
    cfg: RepochTrainConfig,
    *,
    step: int,
    device,
    dl_iter,
    policy,
    optimizer,
    lr_scheduler,
    preprocessor,
    postprocessor,
    train_tracker,
    train_metrics: dict,
    run: TrainingRun | None,
) -> int:
    """Run the training steps, returning the step reached.

    Split out of :func:`repoch_train` so the run's metric flush is one ``finally``
    around the whole loop rather than a branch per exit.
    """
    for _ in range(step, cfg.steps):
        # Load batch
        start_time = time.perf_counter()
        batch = next(dl_iter)

        # Move batch to device. non_blocking is the other half of pin_memory's
        # bargain (async DMA from pinned RAM); with an unpinned source it
        # silently degrades to a normal copy, so it is safe in both pin
        # configurations.
        batch = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        if cfg.uint8_images:
            batch = uint8_images_to_float(batch)

        # Apply preprocessor
        batch = preprocessor(batch)
        train_tracker.dataloading_s = time.perf_counter() - start_time

        # Training step
        train_tracker, output_dict = update_policy(
            train_tracker,
            policy,
            batch,
            optimizer,
            cfg.optimizer.grad_clip_norm,
            device=device,
            lr_scheduler=lr_scheduler,
            use_amp=cfg.use_amp,
        )

        step += 1
        train_tracker.step()

        # Logging
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0
        is_saving_step = step % cfg.save_freq == 0 or step == cfg.steps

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

        # Checkpointing
        if cfg.save_checkpoint and is_saving_step:
            logger.info(f"Saving checkpoint at step {step}")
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

            # Upload to Repoch as the run's next version
            if run is not None:
                run.save_checkpoint(checkpoint_dir, step=step, summary=averages)

    return step


def main():
    """Entry point for repoch-train command."""
    repoch_train()


if __name__ == "__main__":
    main()
