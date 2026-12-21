"""
SO101 Replay — pretend-inference controller that re-broadcasts a recorded
``actions`` stream.

Exercises the same plumbing as a real inference controller (REST fetch from
the Repoch server + P2P send to the SO101 follower) without downloading or
running a model. Useful for testing connectivity end-to-end and as a stand-in
when wrapping with Modal.

Usage:
    repoch-so101-replay --session-id <recording_session_id>
"""

import argparse
import io
import json
import logging
import time
import zipfile
from dataclasses import dataclass
from threading import Event, Thread

import pyarrow.ipc as ipc
from repoch_client import Repoch

from repoch_cookbook.robots.so101.follower import SERIES_NAMES
from repoch_cookbook.utils import run_until_stopped, setup_logging

logger = logging.getLogger(__name__)


@dataclass
class SO101ReplayConfig:
    recording_session_id: str
    controller_name: str = "so101_replay"
    group_name: str = "actions"
    loop: bool = True


class SO101ReplayController:
    """
    Replays a recorded ``actions`` timeseries from the Repoch server over
    P2P, at the original sample rate, in a loop.
    """

    def __init__(self, config: SO101ReplayConfig):
        self.config = config

        self._repoch = Repoch()
        self.controller = self._repoch.device(config.controller_name)

        # Quiet once a replay ends: event-driven, so that is not a lost source.
        self._actions = self.controller.output.time_series(
            "actions",
            series=SERIES_NAMES,
            event_driven=True,
        )

        self._frames: list[dict[str, float]] = []
        self._timestamps: list[float] = []

        self._thread: Thread | None = None
        self._stop_event = Event()

    def _load_frames(self) -> None:
        """Fetch the recording's timeseries ZIP and decode the chosen group."""
        logger.info(f"Fetching recorded timeseries for session {self.config.recording_session_id}")
        archive = self._repoch.recording.get_timeseries(
            self.config.recording_session_id,
        )

        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            metadata = json.loads(zf.read("metadata.json"))
            groups: dict[str, list[str]] = metadata.get("groups", {})

            if self.config.group_name not in groups:
                raise RuntimeError(
                    f"Group {self.config.group_name!r} not found in session "
                    f"{self.config.recording_session_id}. "
                    f"Available groups: {sorted(groups)}"
                )

            arrow_name = f"{self.config.group_name}.arrow"
            with zf.open(arrow_name) as f:
                table = ipc.open_stream(f).read_all()

        columns = table.column_names
        missing = [s for s in SERIES_NAMES if s not in columns]
        if missing:
            raise RuntimeError(
                f"Group {self.config.group_name!r} is missing expected SO101 "
                f"series: {missing}. Columns present: {columns}"
            )
        if "timestamp" not in columns:
            raise RuntimeError(
                f"Group {self.config.group_name!r} has no 'timestamp' column. "
                f"Columns present: {columns}"
            )

        self._timestamps = [float(t) for t in table.column("timestamp").to_pylist()]
        series_cols = {s: table.column(s).to_pylist() for s in SERIES_NAMES}
        n = len(self._timestamps)
        self._frames = [{s: float(series_cols[s][i]) for s in SERIES_NAMES} for i in range(n)]

        if not self._frames:
            raise RuntimeError(f"Group {self.config.group_name!r} contains no frames")

        duration = self._timestamps[-1] - self._timestamps[0]
        logger.info(
            f"Loaded {len(self._frames)} frames spanning {duration:.2f}s "
            f"from group {self.config.group_name!r}"
        )

    def _replay_loop(self) -> None:
        """Background loop: send recorded actions paced by their timestamps."""
        t0 = self._timestamps[0]
        # Back off after repeated send failures so a broken channel doesn't
        # spam the log at the original sample rate.
        consecutive_errors = 0
        max_consecutive_errors = 10
        backoff_s = 1.0

        while not self._stop_event.is_set():
            loop_wall_start = time.perf_counter()

            for i, frame in enumerate(self._frames):
                if self._stop_event.is_set():
                    return
                target = loop_wall_start + (self._timestamps[i] - t0)
                sleep_for = target - time.perf_counter()
                if sleep_for > 0 and self._stop_event.wait(timeout=sleep_for):
                    return
                try:
                    self._actions.send(frame)
                    consecutive_errors = 0
                except Exception as e:
                    consecutive_errors += 1
                    if consecutive_errors <= max_consecutive_errors:
                        logger.warning(f"Error sending action: {e}")
                    elif consecutive_errors == max_consecutive_errors + 1:
                        logger.warning(
                            f"Suppressing further send-error logs after "
                            f"{max_consecutive_errors} consecutive failures; "
                            f"backing off {backoff_s:.1f}s between attempts"
                        )
                    if consecutive_errors > max_consecutive_errors and self._stop_event.wait(
                        timeout=backoff_s
                    ):
                        return

            if not self.config.loop:
                logger.info("Replay finished (loop disabled)")
                return
            logger.info("Replay finished — restarting from frame 0")

    def start(self) -> None:
        """Load the recording and start the replay thread."""
        self._load_frames()

        self._stop_event.clear()
        self._thread = Thread(
            target=self._replay_loop,
            daemon=True,
            name="so101_replay",
        )
        self._thread.start()
        logger.info(
            f"Replaying session {self.config.recording_session_id} "
            f"as controller {self.config.controller_name!r}"
        )

    def run(self) -> None:
        """Start and block until interrupted."""
        run_until_stopped(self, stop_event=self._stop_event)

    def shutdown(self) -> None:
        """Clean shutdown."""
        logger.info("Shutting down replay controller...")
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.controller.close()
        logger.info("Replay controller shut down")


def main():
    parser = argparse.ArgumentParser(description="SO101 Replay — Pretend-Inference Controller")
    parser.add_argument("--session-id", required=True, help="Recording session ID to replay")
    parser.add_argument("--name", default="so101_replay", help="Controller name (P2P namespace)")
    parser.add_argument("--group", default="actions", help="Timeseries group to replay")
    parser.add_argument("--no-loop", action="store_true", help="Stop after one playback")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    config = SO101ReplayConfig(
        recording_session_id=args.session_id,
        controller_name=args.name,
        group_name=args.group,
        loop=not args.no_loop,
    )

    SO101ReplayController(config).run()


if __name__ == "__main__":
    main()
