"""
Minimal OpenCV camera with Repoch high-level API integration.

Accepts an OutputImage channel and streams frames through it.
"""

import logging
from dataclasses import dataclass
from threading import Event, Lock, Thread

import cv2
import numpy as np

from repoch_cookbook.utils import FaultLog

logger = logging.getLogger(__name__)

READ_RETRY_S = 0.01  # wait after a failed read before the next, rather than spin


@dataclass
class CameraConfig:
    """Camera configuration."""

    index_or_path: int | str
    width: int = 640
    height: int = 480
    fps: int = 30
    stream_name: str | None = None
    fourcc: str | None = None

    def __post_init__(self) -> None:
        if self.fourcc is not None and (not isinstance(self.fourcc, str) or len(self.fourcc) != 4):
            raise ValueError("Camera fourcc must be a four-character capture format, e.g. MJPG")


class SimpleCamera:
    """
    Minimal OpenCV camera that streams frames via a Repoch OutputImage channel.

    Captures frames in a background thread and provides non-blocking
    async_read() for the latest frame.
    """

    def __init__(
        self,
        config: CameraConfig,
        output_image=None,
    ):
        self.config = config
        self.index_or_path = config.index_or_path
        self.width = config.width
        self.height = config.height
        self.fps = config.fps
        self._output_image = output_image

        self._capture: cv2.VideoCapture | None = None
        self._thread: Thread | None = None
        self._stop_event = Event()
        self._frame_lock = Lock()
        self._latest_frame: np.ndarray | None = None
        self._new_frame_event = Event()
        self._read_faults = FaultLog(f"Camera {self.index_or_path}", log=logger)

    @property
    def is_connected(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def connect(self) -> None:
        """Open the camera and start the background capture thread."""
        if self.is_connected:
            raise RuntimeError("Camera already connected")

        self._capture = cv2.VideoCapture(self.index_or_path)
        if not self._capture.isOpened():
            self._capture = None
            raise ConnectionError(f"Failed to open camera {self.index_or_path}")

        if self.config.fourcc is not None:
            requested = cv2.VideoWriter_fourcc(*self.config.fourcc)
            accepted = self._capture.set(cv2.CAP_PROP_FOURCC, requested)
            actual = int(self._capture.get(cv2.CAP_PROP_FOURCC))
            if not accepted or actual != requested:
                self._capture.release()
                self._capture = None
                raise ConnectionError(
                    f"Camera {self.index_or_path} did not accept capture format {self.config.fourcc}"
                )

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        self._capture.set(cv2.CAP_PROP_FPS, float(self.fps))

        self._stop_event.clear()
        self._thread = Thread(
            target=self._read_loop, daemon=True, name=f"camera_{self.index_or_path}"
        )
        self._thread.start()
        logger.info(
            f"Camera {self.index_or_path} connected ({self.width}x{self.height} @ {self.fps}fps)"
        )

    def _read_loop(self) -> None:
        """Background thread that captures frames and streams them."""
        while not self._stop_event.is_set():
            if self._capture is None:
                break
            ret, frame = self._capture.read()
            if not ret or frame is None:
                self._read_faults.fault("read failed")
                if self._output_image is not None:
                    self._output_image.source_failed()
                self._stop_event.wait(READ_RETRY_S)
                continue
            self._read_faults.clear()

            # Convert BGR -> RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # One send reaches both the mesh and the platform.
            if self._output_image is not None:
                self._output_image.send(frame)

            with self._frame_lock:
                self._latest_frame = frame
            self._new_frame_event.set()

    def async_read(self, timeout_ms: float = 200) -> np.ndarray:
        """Return the latest captured frame (non-blocking)."""
        if not self.is_connected:
            raise RuntimeError("Camera not connected")

        if not self._new_frame_event.wait(timeout=timeout_ms / 1000.0):
            raise TimeoutError(f"Timed out waiting for frame from camera {self.index_or_path}")

        with self._frame_lock:
            frame = self._latest_frame
            self._new_frame_event.clear()

        if frame is None:
            raise RuntimeError("No frame available")

        return frame

    def disconnect(self) -> None:
        """Stop capture thread and release resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        if self._capture is not None:
            self._capture.release()
            self._capture = None

        logger.info(f"Camera {self.index_or_path} disconnected")
