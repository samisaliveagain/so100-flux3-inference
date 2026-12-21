"""Cookbook-side glue between Repoch's client API and LeRobot's on-disk conventions."""

from __future__ import annotations

import io
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import httpx
from repoch_client import Repoch
from repoch_client.client_api.training import Recipe, RecipeLabel

logger = logging.getLogger(__name__)

# LeRobot's checkpoint layout: what we upload as a model artefact and expect back.
CHECKPOINT_SUBDIRS = ("pretrained_model", "training_state")
TRAIN_CONFIG_NAME = "train_config.json"


def collect_feature_names(features: dict) -> dict[str, list[str]]:
    """Per-feature series names from a LeRobot-shaped ``meta.features`` (video features have none).

    Recorded into the checkpoint's ``train_config.json`` so inference knows which robot
    series a combined ``observation.state`` / ``action`` vector holds, and in what order —
    LeRobot's own ``config.json`` keeps only shapes.
    """
    return {
        name: list(spec["names"])
        for name, spec in features.items()
        if spec.get("dtype") != "video" and spec.get("names")
    }


def uint8_images_to_float(batch: dict) -> dict:
    """``batch`` with every uint8 tensor as float32 in ``[0, 1]`` (``/ 255``), others as-is.

    The device-side half of uint8 image transport: only image tensors travel as uint8, so
    this converts exactly those. Call it after moving the batch to the device and before the
    policy's preprocessor, whose image stats are in ``[0, 1]``.
    """
    import torch

    return {
        k: v.float().div_(255.0) if isinstance(v, torch.Tensor) and v.dtype == torch.uint8 else v
        for k, v in batch.items()
    }


def read_train_config(model_dir: Path) -> dict:
    """A checkpoint's ``train_config.json`` (``{}`` if absent or unreadable)."""
    path = Path(model_dir) / "pretrained_model" / TRAIN_CONFIG_NAME
    if not path.is_file():
        return {}
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def read_feature_names(model_dir: Path) -> dict[str, list[str]]:
    """``feature_names`` recorded in a checkpoint's ``train_config.json`` (``{}`` if absent)."""
    return read_train_config(model_dir).get("feature_names") or {}


def lerobot_schema_mapping(
    state_streams: list[str], action_streams: list[str], cameras: list[str] = ()
) -> dict[str, list[str]]:
    """A recipe ``schema_mapping`` using LeRobot's feature names."""
    mapping = {"observation.state": list(state_streams), "action": list(action_streams)}
    for cam in cameras:
        mapping[f"observation.images.{cam}"] = [cam]
    return mapping


def adhoc_recipe(
    repoch: Repoch,
    recording_session_id: str,
    *,
    fps: float,
    schema_mapping: dict[str, list[str]],
    label_filter: str | None = None,
) -> Recipe:
    """A one-session recipe from that session's existing timeslice labels.

    A shortcut for "I just recorded something and want to try training on it". Recipes
    are normally authored in the web app (they usually span many sessions) and loaded
    with ``Recipe.from_repoch``.
    """
    labels = repoch.labels.list_for_session(recording_session_id)
    if label_filter:
        labels = [lab for lab in labels if label_filter in (lab.get("label") or "")]
    if not labels:
        raise SystemExit(
            f"No timeslice labels for session {recording_session_id}"
            + (f" matching {label_filter!r}" if label_filter else "")
            + ". Record + label a session first, or save a recipe in the web app."
        )
    return Recipe(
        labels=[
            RecipeLabel(
                recording_session_id=recording_session_id,
                label_id=str(lab["id"]),
                start_s=float(lab["start_time"]),
                end_s=float(lab["end_time"]),
                text=lab.get("label") or "",
            )
            for lab in labels
        ],
        fps=fps,
        schema_mapping=schema_mapping,
    )


def load_recipe(repoch: Repoch, *, recipe_id: str | None, adhoc: Recipe | None = None) -> Recipe:
    """The recipe to train on: a saved one by id, else the caller's ad-hoc fallback."""
    if recipe_id:
        recipe = Recipe.from_repoch(repoch, recipe_id)
        logger.info(
            "Loaded recipe %s: fps=%s, schema_mapping=%s",
            recipe_id,
            recipe.fps,
            recipe.schema_mapping,
        )
        return recipe
    if adhoc is None:
        raise SystemExit("Provide --recipe_id <id> (or a recording session to build one ad hoc).")
    return adhoc


def _nested_files(subdir: Path) -> list[tuple[Path, Path]]:
    """``(wrapper directory, the file inside it)`` for each ``name/name`` wrapper."""
    pairs: list[tuple[Path, Path]] = []
    for item in sorted(subdir.iterdir()):
        if not item.is_dir():
            continue
        candidate = item
        while candidate.is_dir() and (candidate / candidate.name).exists():
            candidate = candidate / candidate.name
        if candidate.is_file():
            pairs.append((item, candidate))
    return pairs


def checkpoint_needs_flattening(model_dir: Path) -> bool:
    """Whether *model_dir* holds the legacy ``name/name`` nesting."""
    return any(
        _nested_files(model_dir / subdir_name)
        for subdir_name in CHECKPOINT_SUBDIRS
        if (model_dir / subdir_name).is_dir()
    )


def flatten_lerobot_checkpoint(model_dir: Path) -> None:
    """Undo ``name/name/name`` nesting in a checkpoint's sub-directories, in place.

    Older uploads stored some files under a directory of the same name; LeRobot expects
    ``pretrained_model/config.json`` etc. to be plain files.

    Rewrites *model_dir*, so pass a directory you own. The asset cache verifies a
    materialised version against the manifest's shas, so editing one of its
    directories would leave a copy the next fetch has to repair.
    """
    for subdir_name in CHECKPOINT_SUBDIRS:
        subdir = model_dir / subdir_name
        if not subdir.exists():
            continue
        for item, candidate in _nested_files(subdir):
            temp_file = subdir / f".tmp_{item.name}"
            shutil.copy2(str(candidate), str(temp_file))
            shutil.rmtree(str(item))
            temp_file.rename(subdir / item.name)


def _repaired_copy(repoch: Repoch, source: Path, version_id: str) -> Path:
    """A private, writable copy of a cached checkpoint, keyed by the version it is."""
    destination = Path(repoch.artefacts.cache.root) / "work" / "lerobot" / version_id
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Repairing the legacy layout of version %s in %s", version_id, destination)
    # symlinks=False dereferences the cache's links, so the copy owns its bytes.
    shutil.copytree(source, destination, symlinks=False)
    return destination


def prepare_lerobot_model(
    repoch: Repoch,
    model_id: str,
    *,
    version: int | str = "latest",
    refresh: bool = True,
    root: Path | None = None,
) -> tuple[Path, str]:
    """Download (or reuse) a LeRobot checkpoint; return its directory and version id.

    ``version`` is an integer, a label or ``"latest"``. The resolved version id
    comes back beside the directory so a caller records the snapshot it actually
    loaded rather than the alias it asked for. ``root`` mirrors the files into a
    directory of your own instead of handing back the cache's.

    A checkpoint uploaded under the legacy ``name/name`` layout is repaired in a
    private copy, never in the cache.

    Raises ``FileNotFoundError`` if it doesn't contain ``pretrained_model/config.json``.
    """
    model_dir, version_id = repoch.artefacts.prepare_artefact(
        model_id, version=version, refresh=refresh, root=root
    )
    if checkpoint_needs_flattening(model_dir):
        if root is None:
            model_dir = _repaired_copy(repoch, model_dir, version_id)
        flatten_lerobot_checkpoint(model_dir)
    if not (model_dir / "pretrained_model" / "config.json").is_file():
        raise FileNotFoundError(
            f"Model '{model_id}' has no pretrained_model/config.json. "
            "Check the model ID exists on Repoch and has files uploaded."
        )
    return model_dir, version_id


def resolved_config(cfg) -> dict:
    """A draccus training config as the JSON document ``metadata.hyperparameters`` holds.

    The serialisation the checkpoint's own ``train_config.json`` gets, so the run
    artefact and the files under it agree on what was configured. An empty
    document rather than an exception when the config will not serialise: losing
    the record of a run is not a reason to refuse to train it.
    """
    import draccus

    buffer = io.StringIO()
    try:
        with draccus.config_type("json"):
            draccus.dump(cfg, buffer)
        return json.loads(buffer.getvalue())
    except Exception:
        logger.warning("Could not serialise the training config", exc_info=True)
        return {}


def lerobot_framework(policy_type: str | None) -> dict:
    """``metadata.framework``: which trainer produced the run, and at what version."""
    framework: dict[str, str] = {"name": "lerobot"}
    try:
        import lerobot

        version = getattr(lerobot, "__version__", None)
    except ImportError:
        version = None
    if version:
        framework["version"] = str(version)
    if policy_type:
        framework["policy"] = policy_type
    return framework


def tracker_averages(metrics: dict) -> dict[str, float]:
    """The mean of each of LeRobot's ``AverageMeter``s since its last reset.

    Namespaced ``train/<name>`` because a run's metrics share one table with
    whatever evaluates it later. Read this *before* ``reset_averages()``.
    """
    averages: dict[str, float] = {}
    for name, meter in metrics.items():
        value = getattr(meter, "avg", None)
        if value is None:
            continue
        averages[f"train/{name}"] = float(value)
    return averages


def _is_label_conflict(exc: Exception) -> bool:
    """Whether a failed upload was the server refusing a label it already holds.

    A version label is unique per artefact, so a resumed run re-saving a step it
    had already uploaded gets 409 on the create; a 409 from any later request is
    some other refusal.
    """
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code != 409:
        return False
    return exc.request.method == "POST" and exc.request.url.path.endswith("/versions")


class TrainingRun:
    """A training run recorded as one artefact whose versions are its checkpoints.

    Built by :meth:`start` at the top of a run and closed at the end of it, on the
    way out of an exception as much as a clean finish, so the last checkpoint and
    metrics are flushed. The chain of ``parent_version_id``s is kept here because
    only the trainer knows which snapshot each checkpoint descends from: the
    resumed one for the first, then the one before it.

    Checkpoints upload on one background thread, in the order they were saved, so
    the training loop never waits on the network and every version's parent is
    the checkpoint before it. ``max_pending_uploads`` bounds the queue: saving
    past it waits for the oldest upload, since a link slower than the checkpoint
    cadence must slow training rather than fill the disk with unsent snapshots.
    """

    def __init__(
        self,
        repoch: Repoch,
        artefact_id: str,
        *,
        parent_version_id: str | None = None,
        max_pending_uploads: int = 2,
    ):
        self.repoch = repoch
        self.artefact_id = artefact_id
        self._parent_version_id = parent_version_id
        self._max_pending = max(1, max_pending_uploads)
        self._queue: queue.Queue[tuple[Future, Path, str, dict] | None] = queue.Queue()
        self._pending: deque[Future] = deque()
        # A daemon so an abandoned upload cannot hold the interpreter open.
        self._worker = threading.Thread(target=self._drain, name="checkpoint-upload", daemon=True)
        self._worker.start()

    @classmethod
    def start(
        cls,
        repoch: Repoch,
        *,
        name: str,
        cfg,
        policy_type: str | None,
        description: str | None = None,
        tags: list[str] | None = None,
        resumed_artefact_id: str | None = None,
        resumed_version_id: str | None = None,
    ) -> TrainingRun:
        """The artefact this run writes its checkpoints to.

        A resume continues the artefact it resumed from, so one run's loss curve
        stays contiguous across a restart; anything else is a new artefact. The
        resumed checkpoint becomes the first new one's parent.
        """
        if resumed_artefact_id:
            logger.info("Continuing Repoch run %s", resumed_artefact_id)
            return cls(repoch, resumed_artefact_id, parent_version_id=resumed_version_id)
        created = repoch.artefacts.create_artefact(
            name,
            description,
            tags or ["model", "lerobot", *([policy_type] if policy_type else [])],
            kind="model",
            metadata={
                "hyperparameters": resolved_config(cfg),
                "framework": lerobot_framework(policy_type),
            },
        )
        artefact_id = created.get("id") or (created.get("artefact") or {}).get("id")
        if not artefact_id:
            raise RuntimeError(f"Repoch did not return an id for the run artefact {name!r}")
        logger.info("Recording this run as Repoch artefact %s (%s)", artefact_id, name)
        return cls(repoch, artefact_id, parent_version_id=resumed_version_id)

    def trained_on_artefact(self, dataset_id: str, *, version: int | str = "latest") -> None:
        """Record the dataset artefact this run trained on, pinned to one version."""
        self.repoch.artefacts.link(
            self.artefact_id,
            "artefact",
            dataset_id,
            role="trained_on",
            target_version=version,
        )

    def trained_on_recipe(self, recipe_id: str) -> None:
        """Record the recipe this run streamed its data from."""
        self.repoch.artefacts.link(self.artefact_id, "recipe", recipe_id, role="trained_on")

    def forked_from(self, source_artefact_id: str, source_version_id: str) -> None:
        """Record the checkpoint this run started from without continuing."""
        self.repoch.artefacts.link(
            self.artefact_id,
            "artefact",
            source_artefact_id,
            role="forked_from",
            target_version=source_version_id,
        )

    def log(self, values: dict[str, float], *, step: int) -> None:
        """Buffer one point per named value. Rank 0 only; never blocks the step."""
        if values:
            self.repoch.artefacts.log_metrics(self.artefact_id, values, step=step)

    def save_checkpoint(
        self, checkpoint_dir: Path, *, step: int, summary: dict[str, float] | None = None
    ) -> Future[str | None]:
        """Queue a LeRobot checkpoint as the run's next version.

        Returns at once; the future resolves to the version id, or None when
        nothing was uploaded. The label is the step, zero-padded so the versions
        sort; the step itself lives in ``metadata.step`` so the label stays free
        for a human to rename. ``checkpoint_dir`` must not change after this call:
        the upload reads it later. The local checkpoint is already written and
        recording it is telemetry, so no failure here stops the run.
        """
        label = f"step-{step:06d}"
        metadata = {
            "step": step,
            "wall_time_us": time.time_ns() // 1000,
            "summary": dict(summary or {}),
        }
        self._reap()
        while len(self._pending) >= self._max_pending:
            logger.warning(
                "%d checkpoint upload(s) still pending; waiting for the oldest before queueing %s",
                len(self._pending),
                label,
            )
            _wait(self._pending[0])
            self._reap()
        future: Future[str | None] = Future()
        self._pending.append(future)
        self._queue.put((future, checkpoint_dir, label, metadata))
        return future

    def wait(self) -> None:
        """Block until every queued checkpoint upload has finished."""
        while self._pending:
            _wait(self._pending[0])
            self._reap()

    def _reap(self) -> None:
        while self._pending and self._pending[0].done():
            self._pending.popleft()

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, checkpoint_dir, label, metadata = item
            try:
                future.set_result(self._upload(checkpoint_dir, label, metadata))
            except BaseException as exc:  # noqa: BLE001 - the future carries it
                future.set_exception(exc)

    def _upload(self, checkpoint_dir: Path, label: str, metadata: dict) -> str | None:
        logger.info("Uploading %s of run %s", label, self.artefact_id)
        try:
            manifest = self._send(checkpoint_dir, label, metadata)
        except FileNotFoundError:
            logger.warning("No files found in checkpoint directory: %s", checkpoint_dir)
            return None
        except Exception as exc:
            logger.warning(
                "Could not upload checkpoint %s of run %s; training continues: %s",
                label,
                self.artefact_id,
                exc,
            )
            return None
        if manifest is None:
            return None
        self._parent_version_id = manifest.get("id") or self._parent_version_id
        logger.info("Uploaded %s as version %s", label, self._parent_version_id)
        return self._parent_version_id

    def _send(self, checkpoint_dir: Path, label: str, metadata: dict) -> dict | None:
        """Upload one checkpoint as a new version; the manifest, or None when skipped.

        A resumed run re-saves steps the first attempt already reached, and the
        label is unique per artefact. A version under that label whose upload
        stopped is still pending and is resumed from this checkpoint, or replaced
        when the checkpoint no longer matches it; a sealed one is that step
        already, so nothing is sent.
        """
        artefacts = self.repoch.artefacts
        include = list(CHECKPOINT_SUBDIRS)
        try:
            return artefacts.upload_version_directory(
                self.artefact_id,
                checkpoint_dir,
                label=label,
                metadata=metadata,
                parent_version_id=self._parent_version_id,
                include=include,
            )
        except Exception as exc:
            if not _is_label_conflict(exc):
                raise
        state = artefacts.get_upload_state(self.artefact_id, label)
        if state["status"] == "pending":
            logger.info("Resuming the stopped upload of checkpoint %s", label)
            try:
                manifest = artefacts.upload_version_directory(
                    self.artefact_id, checkpoint_dir, include=include, resume=state["version_id"]
                )
            except ValueError:
                # Training is not bitwise reproducible, so a re-trained step rarely
                # matches the files its stopped upload registered. That version is
                # cancelled and the step uploaded afresh; a trainer that may not
                # delete leaves it to the reaper and takes a label of its own.
                logger.info(
                    "Checkpoint %s differs from its stopped upload; uploading it anew", label
                )
                try:
                    artefacts.delete_version(self.artefact_id, state["version_id"])
                except Exception:
                    label = f"{label}-{uuid.uuid4().hex[:6]}"
                return artefacts.upload_version_directory(
                    self.artefact_id,
                    checkpoint_dir,
                    label=label,
                    metadata=metadata,
                    parent_version_id=self._parent_version_id,
                    include=include,
                )
            # The resumed version still carries the stopped attempt's summary.
            try:
                artefacts.update_version(self.artefact_id, state["version_id"], metadata=metadata)
            except Exception as exc:
                logger.warning("Could not refresh the metadata of checkpoint %s: %s", label, exc)
            return manifest
        logger.warning(
            "Checkpoint %s of run %s is already on the server; not re-uploading it",
            label,
            self.artefact_id,
        )
        return None

    def close(self) -> None:
        """Finish the queued checkpoint uploads, then post the buffered metrics.

        A KeyboardInterrupt while waiting cancels the futures of the uploads not
        yet started and propagates; the upload in flight is left to the daemon
        thread. Nothing else raises.
        """
        try:
            self.wait()
        except KeyboardInterrupt:
            abandoned = 0
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    item[0].cancel()
                    abandoned += 1
            logger.warning(
                "Abandoning %d pending checkpoint upload(s) of run %s",
                abandoned,
                self.artefact_id,
            )
            raise
        finally:
            self._queue.put(None)
            self.repoch.artefacts.flush_metrics(self.artefact_id)


def _wait(future: Future) -> None:
    """Block on ``future`` in short slices so Ctrl-C is honoured promptly."""
    while True:
        try:
            future.result(timeout=0.5)
            return
        except FutureTimeout:
            continue
        except Exception:  # noqa: BLE001 - _upload never raises; a bug there is logged by it
            return
