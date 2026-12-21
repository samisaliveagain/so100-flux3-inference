#!/usr/bin/env python3
"""Streaming-dataloader quickstart: train directly on a recording session.

This is the minimal end-to-end example of Repoch's streaming segment dataloader.
Instead of generating a dataset, it takes a saved :class:`Recipe` (or builds a
one-session one from that session's labels), resolves each label to a server-built,
cached, synchronised *segment*, and trains a tiny MLP that predicts the action
feature from the state feature — all on plain ``torch`` (no LeRobot), so it runs
anywhere including CPU.

What it demonstrates:

  * **Train immediately** — no dataset-generation job; resolve a recipe and start.
  * **Overlapping-label de-duplication** — overlapping labels in a session coalesce
    into one segment, so shared frames aren't duplicated (logged as a dedup ratio).
  * **Exact normalisation** — each segment's exact per-feature stats are combined
    (Welford) and batches normalised against them; ``--progressive`` refines them
    cold -> warm instead so training starts on the first ready segment.

Example:

```shell
uv run --project cookbook repoch-stream-train --recipe-id 1234abcd-... --steps 500
```
"""

from __future__ import annotations

import argparse
import logging
import os
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("repoch-stream-train")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Streaming-dataloader training quickstart.")
    p.add_argument(
        "--recipe-id",
        default=None,
        help="Train from a saved recipe (its labels + fps + schema_mapping). Mutually "
        "exclusive with --recording-session-id and the stream/feature flags.",
    )
    p.add_argument(
        "--recording-session-id",
        default=None,
        help="Session to train on (build a recipe ad-hoc from its labels).",
    )
    p.add_argument("--repoch-url", default=None, help="Server URL (else REPOCH_BASE_URL/env).")
    p.add_argument("--fps", type=float, default=10.0, help="Target synchronisation frame rate.")
    p.add_argument("--state-feature", default="observation.state")
    p.add_argument("--action-feature", default="action")
    p.add_argument(
        "--state-streams",
        default="observation.state",
        help="Ad-hoc recipe only: comma-separated source streams for the state feature.",
    )
    p.add_argument(
        "--action-streams",
        default="action",
        help="Ad-hoc recipe only: comma-separated source streams for the action feature.",
    )
    p.add_argument(
        "--label-filter",
        default=None,
        help="Only include labels whose text contains this substring.",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--progressive",
        action="store_true",
        help=(
            "Train immediately on segments as each finishes building, fetching the rest in "
            "the background (normalisation refines cold->warm over the first epoch). Default "
            "is the blocking path: wait for every segment, then train with exact stats."
        ),
    )
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--device", default=None, help="cuda|mps|cpu (auto-detected if unset).")
    return p.parse_args()


def _select_device(requested: str | None):
    import torch

    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_recipe(repoch, args: argparse.Namespace):
    from ._util import adhoc_recipe, load_recipe

    if args.recipe_id and args.recording_session_id:
        raise SystemExit("Provide only one of --recipe-id / --recording-session-id, not both")
    adhoc = None
    if args.recording_session_id:
        adhoc = adhoc_recipe(
            repoch,
            args.recording_session_id,
            fps=args.fps,
            schema_mapping={
                args.action_feature: _split(args.action_streams),
                args.state_feature: _split(args.state_streams),
            },
            label_filter=args.label_filter,
        )
    return load_recipe(repoch, recipe_id=args.recipe_id, adhoc=adhoc)


def _split(csv: str) -> list[str]:
    return [s.strip() for s in csv.split(",") if s.strip()]


def _log_dataset_summary(recipe, dataset, args: argparse.Namespace) -> None:
    n_labels = len(recipe.labels)
    n_segments = len(recipe.labels_by_session())  # one canonical segment per session
    unique_frames = len(dataset)
    # Naive (no-dedup) frame total if each label were materialised independently.
    naive_frames = sum(
        max(0, round((lab.end_s - lab.start_s) * recipe.fps) + 1) for lab in recipe.labels
    )
    logger.info(
        "Resolved %d label(s) across %d session(s) -> %d segment(s).",
        n_labels,
        n_segments,
        n_segments,
    )
    if naive_frames:
        saved = 100.0 * (1.0 - unique_frames / naive_frames)
        logger.info(
            "Trainable frames: %d (naive per-label total %d -> %.0f%% saved by coalescing "
            "overlapping labels).",
            unique_frames,
            naive_frames,
            saved,
        )
    logger.info("Normalisation: exact combined per-feature stats (Welford across segments).")


def main() -> None:
    args = _parse_args()

    import torch
    from repoch_client.client_api.repoch import Repoch
    from repoch_client.client_api.training import (
        EpisodeSegmentDataset,
        ProgressiveEpisodeSegmentDataset,
        RunningNormalization,
    )
    from torch import nn

    if args.repoch_url:
        os.environ["REPOCH_BASE_URL"] = args.repoch_url

    repoch = Repoch()
    try:
        recipe = _build_recipe(repoch, args)

        if args.progressive:
            logger.info(
                "Resolving recipe (progressive): training starts as each segment finishes "
                "building; remaining segments fetch in the background."
            )
            dataset = ProgressiveEpisodeSegmentDataset(
                repoch, recipe, normalization=RunningNormalization(), decode_video=False
            )
            # IterableDataset: shuffle is handled internally; the cold->warm running stats
            # are single-process, so keep num_workers=0.
            if args.num_workers:
                logger.info("--progressive runs single-process; ignoring --num-workers.")
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False
            )
        else:
            logger.info(
                "Resolving recipe and building/fetching segments (this may build on the server)..."
            )
            dataset = EpisodeSegmentDataset(repoch, recipe, decode_video=False)
            _log_dataset_summary(recipe, dataset, args)
            loader = torch.utils.data.DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.num_workers,
                drop_last=False,
            )

        device = _select_device(args.device)
        logger.info("Training on device: %s", device)

        # Infer dims from the first batch; build a tiny state -> action MLP. For the
        # progressive path this blocks only until the *first* segment is ready.
        try:
            first = next(iter(loader))
        except StopIteration:
            raise SystemExit(
                "No trainable frames after resolution; check labels/stream names."
            ) from None
        for feat in (args.state_feature, args.action_feature):
            if feat not in first:
                raise SystemExit(
                    f"Feature {feat!r} missing from samples; got {sorted(first)}. "
                    "Check --state-streams / --action-streams map to recorded streams."
                )
        state_dim = first[args.state_feature].shape[1]
        action_dim = first[args.action_feature].shape[1]
        logger.info("state_dim=%d -> action_dim=%d", state_dim, action_dim)

        model = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        loss_fn = nn.MSELoss()

        model.train()
        step = 0
        running = 0.0
        t0 = time.perf_counter()
        while step < args.steps:
            for batch in loader:
                if step >= args.steps:
                    break
                state = batch[args.state_feature].to(device, dtype=torch.float32)
                action = batch[args.action_feature].to(device, dtype=torch.float32)
                pred = model(state)
                loss = loss_fn(pred, action)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running += loss.item()
                step += 1
                if step % args.log_every == 0:
                    logger.info("step %d/%d  loss %.4f", step, args.steps, running / args.log_every)
                    running = 0.0

        logger.info("Done: %d steps in %.1fs.", args.steps, time.perf_counter() - t0)
    finally:
        repoch.close()


if __name__ == "__main__":
    main()
