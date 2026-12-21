"""Plays action chunks on a follower's own clock: the robot side of
``specs/cloud-inference.md`` §4.3.

Free of hardware and P2P code: source timestamps/freshness use epoch µs, while
playback, expiry and fades use a local monotonic clock. A wall-clock correction
must not rewind or replay a chunk already in progress.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
import time

import numpy as np
from repoch_client.lib.p2p.action_chunk import ActionChunk

MAX_ACTIVE_CHUNKS = 32
MAX_AHEAD_US = 2_000_000
CHUNK_STARTS = ("observation", "arrival")


def monotonic_time_us(clock=time) -> int:
    """Elapsed-time clock: avoid NTP frequency slewing on Linux when possible.

    WSL's adjusted monotonic clock was also measured running about 4.8% fast;
    CLOCK_MONOTONIC_RAW tracked Windows Stopwatch. Other platforms fall back to
    their monotonic clock. ``clock`` allows hardware-free follower tests.
    """
    raw = getattr(clock, "CLOCK_MONOTONIC_RAW", None)
    if raw is not None:
        return clock.clock_gettime_ns(raw) // 1000
    return round(clock.monotonic() * 1e6)


@dataclass(frozen=True)
class _Active:
    chunk: ActionChunk
    # Local monotonic microseconds, never the chunk's source epoch timestamp.
    start_us: int

    @property
    def end_us(self) -> int:
        return self.start_us + (self.chunk.n_steps - 1) * self.chunk.dt_us

    def covers(self, t_us: int) -> bool:
        return self.start_us <= t_us <= self.end_us

    def at(self, t_us: int) -> dict[str, float]:
        """Every series at ``t_us``, interpolated between the steps either side."""
        position = (t_us - self.start_us) / self.chunk.dt_us
        steps = np.arange(self.chunk.n_steps)
        return {n: float(np.interp(position, steps, v)) for n, v in self.chunk.series.items()}


class ChunkPlayer:
    """The target for each control tick, from the chunks received so far.

    ``start`` is when a chunk's first step is due. ``observation`` is the chunk's own
    ``t0_us``: time spent computing it has used up its first steps, and overlapping chunks
    line up. ``arrival`` is when it was pushed: every step is played however long the
    policy took, for policies slower than the chunks they predict. It suits a robot that
    holds still while it waits, and cannot align chunks for an ``ensemble``.

    ``max_age_s`` refuses a chunk whose observation is older than that when it arrives.
    ``arrival`` needs it, since nothing else there expires a late chunk.

    ``push`` and ``target`` may be called from different threads.
    """

    def __init__(
        self, series: Sequence[str], *, start: str = "observation", max_age_s: float | None = None,
        monotonic_us: Callable[[], int] | None = None,
    ):
        if start not in CHUNK_STARTS:
            raise ValueError(f"chunk start must be one of {CHUNK_STARTS}, not {start!r}")
        if max_age_s is not None and not (math.isfinite(max_age_s) and max_age_s > 0):
            raise ValueError(f"the maximum chunk age must be positive, not {max_age_s}")
        if start == "arrival" and max_age_s is None:
            raise ValueError("chunks that start on arrival need a maximum age")
        self._series = frozenset(series)
        self._on_arrival = start == "arrival"
        self._max_age_us = None if max_age_s is None else round(max_age_s * 1e6)
        self._monotonic_us = monotonic_us or monotonic_time_us
        self._lock = Lock()
        self._active: list[_Active] = []  # oldest observation first
        self._playing: _Active | None = None
        self._fading_from: _Active | None = None
        self._fade_start_us = 0
        self._fade_held: dict[str, float] = {}

    def push(self, chunk: ActionChunk, now_us: int) -> str | None:
        """Queue a chunk received at epoch ``now_us``; map its start once to local
        monotonic time. Returns why it was refused, else ``None``."""
        with self._lock:
            playback_us = self._monotonic_us()
            refusal = self._refusal(chunk, now_us)
            if refusal is None:
                start_us = playback_us if self._on_arrival else playback_us + chunk.t0_us - now_us
                self._active.append(_Active(chunk, start_us))
                del self._active[:-MAX_ACTIVE_CHUNKS]
            return refusal

    def _refusal(self, chunk: ActionChunk, now_us: int) -> str | None:
        if not set(chunk.series) <= self._series:
            return f"unknown series {sorted(set(chunk.series) - self._series)}"
        if not all(np.isfinite(v).all() for v in chunk.series.values()):
            return "it has a value that is not finite"
        if self._on_arrival and chunk.combine.mode == "ensemble":
            return "chunks that start on arrival cannot be ensembled"
        if self._active and chunk.t0_us <= self._active[-1].chunk.t0_us:
            return "its observation is no newer than the last chunk's"
        age_us = now_us - chunk.t0_us
        if age_us < -MAX_AHEAD_US:
            return f"its observation is {-age_us / 1e6:.1f} s in the future"
        if self._max_age_us is not None and age_us > self._max_age_us:
            return f"its observation is {age_us / 1e6:.1f} s old"
        if not self._on_arrival and chunk.t0_us + (chunk.n_steps - 1) * chunk.dt_us < now_us:
            return f"it ended before it arrived ({age_us / 1e6:.1f} s after its observation)"
        return None

    def target(
        self, now_us: int, held: Mapping[str, float] | None = None, *, diagnostic: dict | None = None
    ) -> dict[str, float] | None:
        """Target at the current monotonic time, or ``None``: hold position.

        ``now_us`` remains the caller's epoch timestamp for diagnostics; it never
        advances playback. The injected ``monotonic_us`` clock supports CPU tests.

        ``held`` is the last command the robot was given, which a chunk starting after a
        gap fades in from. A series the chunk does not carry is left out.
        """
        with self._lock:
            playback_us = self._monotonic_us()
            self._active = [a for a in self._active if a.end_us >= playback_us]
            covering = [a for a in self._active if a.covers(playback_us)]
            if diagnostic is not None:
                diagnostic.update(now_us=now_us, playback_us=playback_us,
                                  playback_clock="monotonic", contributors=[
                    dict(seq=a.chunk.seq, t0_us=a.chunk.t0_us, start_us=a.start_us,
                         position=(playback_us - a.start_us) / a.chunk.dt_us,
                         combine=a.chunk.combine.mode)
                    for a in covering
                ])
            if not covering:
                self._playing = self._fading_from = None
                return None
            if covering[-1].chunk.combine.mode == "ensemble":
                self._playing, self._fading_from = covering[-1], None
                return self._ensemble(covering, playback_us)
            target = self._latest(covering[-1], playback_us, held or {})
            if diagnostic is not None:
                previous = self._fading_from
                diagnostic.update(fade_start_us=self._fade_start_us,
                                  fading_from_seq=previous.chunk.seq if previous else None,
                                  fade_held=dict(self._fade_held))
            return target

    def _latest(self, newest: _Active, now_us: int, held: Mapping[str, float]) -> dict[str, float]:
        if newest is not self._playing:
            self._fading_from, self._playing = self._playing, newest
            self._fade_start_us, self._fade_held = now_us, dict(held)
        target = newest.at(now_us)
        blend_us = newest.chunk.combine.blend_ms * 1000
        elapsed_us = now_us - self._fade_start_us
        if elapsed_us >= blend_us:
            return target
        previous = self._fading_from
        origin = previous.at(now_us) if previous and previous.covers(now_us) else self._fade_held
        weight = elapsed_us / blend_us
        return {n: v + (1 - weight) * (origin.get(n, v) - v) for n, v in target.items()}

    @staticmethod
    def _ensemble(covering: list[_Active], now_us: int) -> dict[str, float]:
        coeff = covering[-1].chunk.combine.coeff
        values: dict[str, list[float]] = {}
        for active in covering:
            for name, value in active.at(now_us).items():
                values.setdefault(name, []).append(value)
        return {
            name: float(np.average(v, weights=np.exp(-coeff * np.arange(len(v)))))
            for name, v in values.items()
        }

    def clear(self) -> None:
        """Forget every chunk: the next ``target`` is a hold."""
        with self._lock:
            self._active.clear()
            self._playing = self._fading_from = None
