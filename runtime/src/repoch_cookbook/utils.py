"""Shared utilities for repoch-cookbook implementations."""

from __future__ import annotations

import json
import logging
import signal
import time
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from repoch_cookbook.cameras import CameraConfig

logger = logging.getLogger(__name__)

WARNING_INTERVAL_S = 10.0  # a fault that recurs every cycle is logged at most this often
FAULT_SETTLE_S = 1.0  # how long a per-cycle fault must stay clear to count as over


def parse_cameras(raw_json: str) -> dict[str, CameraConfig]:
    """Parse a JSON string of camera configs into CameraConfig objects.

    Expected format: '{"wrist": {"index_or_path": 0, "width": 640, "height": 480}}'
    """
    # Imported here: the cameras module loads OpenCV, which bundles its own
    # FFmpeg and clashes with PyAV's in any controller that has no camera.
    from repoch_cookbook.cameras import CameraConfig

    raw = json.loads(raw_json)
    result = {}
    for name, cfg in raw.items():
        result[name] = CameraConfig(
            index_or_path=cfg.get("index_or_path", cfg.get("index", 0)),
            width=cfg.get("width", 640),
            height=cfg.get("height", 480),
            fps=cfg.get("fps", 30),
            stream_name=cfg.get("stream_name"),
            fourcc=cfg.get("fourcc"),
        )
    return result


def setup_logging(verbose: bool = False) -> None:
    """Configure logging with a standard format."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def run_until_stopped(node, *, stop_event: Event | None = None) -> None:
    """Block until KeyboardInterrupt or SIGTERM, then call node.shutdown().

    If the node has a start() method, it is called first. Otherwise assumes
    the node is already running.
    """
    if hasattr(node, "start"):
        node.start()

    _stop = stop_event or Event()

    def _handle_signal(_signum, _frame):
        _stop.set()

    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        while not _stop.is_set():
            _stop.wait(timeout=1.0)
    except KeyboardInterrupt:
        pass

    node.shutdown()


class FaultLog:
    """Logs a fault that can recur every cycle: a warning when it starts, then at most one
    per WARNING_INTERVAL_S with the count of repeats in between.

    The fault is over, with an info line carrying any repeats not yet reported, once
    ``clear()`` calls have run for ``settle_s`` without another fault. A fault after that
    starts afresh and is logged at once; one inside it is a repeat of the same fault.
    Logs to ``log``, the caller's logger, so the lines name where the fault is.
    """

    def __init__(
        self, what: str, *, log: logging.Logger = logger, settle_s: float = FAULT_SETTLE_S
    ) -> None:
        self._what = what
        self._log = log
        self._settle_s = settle_s
        self._logged_at: float | None = None  # None while no fault is going on
        self._repeats = 0
        self._clear_since: float | None = None

    def fault(self, message: str) -> None:
        now = time.monotonic()
        self._settle(now)
        self._clear_since = None
        if self._logged_at is not None and now - self._logged_at < WARNING_INTERVAL_S:
            self._repeats += 1
            return
        self._log.warning(f"{self._what}: {message}{self._repeats_note()}")
        self._logged_at, self._repeats = now, 0

    def clear(self) -> None:
        if self._logged_at is None:
            return
        now = time.monotonic()
        if self._clear_since is None:
            self._clear_since = now
        self._settle(now)

    def _settle(self, now: float) -> None:
        if self._clear_since is not None and now - self._clear_since >= self._settle_s:
            self._log.info(f"{self._what}: working again{self._repeats_note()}")
            self._logged_at, self._repeats, self._clear_since = None, 0, None

    def _repeats_note(self) -> str:
        return f" ({self._repeats} more since the last warning)" if self._repeats else ""


def serial_gone(error: BaseException) -> bool:
    """Whether ``error`` means a serial adapter is gone (pyserial's SerialException and
    other OSErrors) rather than one failed transaction: a timeout (TimeoutError,
    pyserial's SerialTimeoutException) or the ConnectionError lerobot and the Dynamixel
    driver report."""
    # GPU controllers import shared logging helpers without the arm's serial SDK.
    import serial

    return isinstance(error, OSError) and not isinstance(
        error, (ConnectionError, TimeoutError, serial.SerialTimeoutException)
    )
