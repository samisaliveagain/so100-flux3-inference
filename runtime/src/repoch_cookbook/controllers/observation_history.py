"""The recent observations of a robot, resampled to a policy's control rate.

For policies that predict from a window of past ticks rather than from the newest
observation. Kept free of torch and LeRobot so it can be tested without a policy.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# How much is kept beyond the window itself, for samples that arrive late.
SLACK_S = 1.0
# Furthest a frame may be from its tick. A 24 fps camera alone is up to 21 ms off.
MAX_FRAME_OFFSET_US = 100_000


@dataclass(frozen=True)
class ObservationWindow:
    """``ticks`` consecutive control ticks, oldest first.

    ``t0_us`` is the last tick: the capture time of a joint reading. ``state`` and
    ``commands`` are ``(ticks, joints)`` in the order of the history's series: what was
    measured at each tick and the goal then in force. ``frames`` is
    ``(ticks, height, width, 3)`` per camera.
    """

    t0_us: int
    state: np.ndarray
    commands: np.ndarray
    frames: dict[str, np.ndarray]
    # Opt-in provenance only; absent in normal operation. None command times mean
    # the existing measured-position fallback was used, not an issued command.
    sample_times_us: dict | None = None


class _Samples:
    """Values with their capture times (epoch µs), the oldest dropped after ``keep_us``."""

    def __init__(self, keep_us: int):
        self._keep_us = keep_us
        self._times: deque[int] = deque()
        self._values: deque = deque()

    def push(self, t_us: int, value) -> None:
        if self._times and t_us <= self._times[-1]:
            return  # a repeat, or one overtaken on the network
        self._times.append(t_us)
        self._values.append(value)
        while self._times[0] < t_us - self._keep_us:
            self._times.popleft()
            self._values.popleft()

    @property
    def newest_us(self) -> int | None:
        return self._times[-1] if self._times else None

    def at_or_before(self, t_us: int):
        """The newest value captured by ``t_us``, or ``None``."""
        i = bisect_right(self._times, t_us)
        return self._values[i - 1] if i else None

    def time_at_or_before(self, t_us: int):
        i = bisect_right(self._times, t_us)
        return self._times[i - 1] if i else None

    def nearest(self, t_us: int, within_us: float):
        """``(capture time, value)`` nearest ``t_us``, or ``None`` if none is ``within_us``."""
        i = bisect_right(self._times, t_us)
        near = [j for j in (i - 1, i) if 0 <= j < len(self._times)]
        best = min(near, key=lambda j: abs(self._times[j] - t_us), default=None)
        if best is None or abs(self._times[best] - t_us) > within_us:
            return None
        return self._times[best], self._values[best]


class ObservationHistory:
    """Collects joint readings, issued commands and frames, and cuts windows from them.

    ``arms`` maps each arm to its series. Not thread-safe: the caller locks.
    """

    def __init__(
        self, arms: Mapping[str, Sequence[str]], cameras: Sequence[str], *, ticks: int, fps: float
    ):
        if ticks < 1 or fps <= 0:
            raise ValueError("a window needs at least one tick and a positive rate")
        self._period_us = 1e6 / fps
        self._ticks = ticks
        keep_us = round(ticks * self._period_us + SLACK_S * 1e6)
        self._series = {arm: list(series) for arm, series in arms.items()}
        self._states = {arm: _Samples(keep_us) for arm in arms}
        self._commands = {arm: _Samples(keep_us) for arm in arms}
        self._frames = {camera: _Samples(keep_us) for camera in cameras}

    def push_state(self, arm: str, t_us: int, values: Mapping[str, float]) -> None:
        self._states[arm].push(t_us, self._row(arm, values))

    def push_command(self, arm: str, t_us: int, values: Mapping[str, float]) -> None:
        self._commands[arm].push(t_us, self._row(arm, values))

    def push_frame(self, camera: str, t_us: int, frame: np.ndarray) -> None:
        self._frames[camera].push(t_us, frame)

    def _row(self, arm: str, values: Mapping[str, float]) -> np.ndarray:
        return np.array([values[name] for name in self._series[arm]], dtype=np.float32)

    def has_commands(self) -> bool:
        """Whether every arm has reported a command."""
        return all(c.newest_us is not None for c in self._commands.values())

    def window(self, *, include_timestamps: bool = False) -> ObservationWindow | None:
        """The newest complete window, or ``None`` while a tick of it lacks a reading or a
        frame.

        It ends at the last joint reading that every camera has caught up with: video
        arrives later than joints, and the newest reading would be paired with old frames.
        Where an arm has reported no command its measured position stands in.
        """
        newest = [s.newest_us for s in (*self._states.values(), *self._frames.values())]
        if not newest or None in newest:
            return None
        tolerance_us = 0.75 * self._period_us
        anchor = next(iter(self._states.values())).nearest(min(newest), tolerance_us)
        if anchor is None:
            return None
        t0_us = anchor[0]
        times = [t0_us - round(i * self._period_us) for i in reversed(range(self._ticks))]

        states, commands = [], []
        provenance = {"ticks": times, "states": {}, "commands": {}, "frames": {}} if include_timestamps else None
        for arm, samples in self._states.items():
            found = [samples.nearest(t, tolerance_us) for t in times]
            if None in found:
                return None
            measured = [value for _t, value in found]
            issued = [self._commands[arm].at_or_before(t) for t in times]
            if provenance is not None:
                provenance["states"][arm] = [t for t, _value in found]
                provenance["commands"][arm] = [self._commands[arm].time_at_or_before(t) for t in times]
            states.append(np.stack(measured))
            commands.append(
                np.stack([m if c is None else c for m, c in zip(measured, issued, strict=True)])
            )
        frames = {}
        for camera, samples in self._frames.items():
            found = [samples.nearest(t, MAX_FRAME_OFFSET_US) for t in times]
            if None in found:
                return None
            frames[camera] = np.stack([frame for _t, frame in found])
            if provenance is not None:
                provenance["frames"][camera] = [t for t, _frame in found]
        return ObservationWindow(
            t0_us, np.concatenate(states, axis=1), np.concatenate(commands, axis=1), frames,
            provenance,
        )
