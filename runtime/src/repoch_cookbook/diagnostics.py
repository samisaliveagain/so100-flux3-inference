"""Opt-in, bounded diagnostic sidecars. No policy, transport, or hardware imports.

Tensor snapshots are copied on the caller; disk writes run on a bounded queue.
Copying GPU tensors synchronizes them and can add latency. Snapshot-call times
include GPU waits; they do not isolate incremental overhead. Diagnostics never
change targets or issue motor commands.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
import hashlib
import json
import logging
import math
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread
import time
from uuid import uuid4

import numpy as np

logger = logging.getLogger(__name__)


def json_value(value):
    if is_dataclass(value) and not isinstance(value, type):
        return json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Enum):
        return json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return {"unrecorded_type": type(value).__name__}


class Capture:
    def __init__(self, trace, number, context):
        self.trace, self.number = trace, number
        self.arrays = {}
        self.structure = {"context": json_value(context), "begin_wall_us": time.time_ns() // 1000,
                          "begin_monotonic_ns": time.monotonic_ns(), "stages": {}}
        self.copy_ns = 0
        self.overflow = False

    def take(self, stage, value):
        start = time.monotonic_ns()
        try:
            self.structure[stage] = self._freeze(value)
        except MemoryError:
            self.overflow = True
            self.structure[stage] = {"missing": "array budget exceeded"}
        finally:
            ended = time.monotonic_ns()
            self.copy_ns += ended - start
            self.structure["stages"][stage] = dict(snapshot_start_ns=start, snapshot_end_ns=ended)

    def _freeze(self, value):
        is_tensor = hasattr(value, "detach") and hasattr(value, "numel")
        if isinstance(value, np.ndarray) or is_tensor:
            # bfloat16 snapshots use float32, which preserves every bfloat16 value.
            dtype = str(value.dtype)
            nbytes = value.numel() * max(4, value.element_size()) if is_tensor else value.nbytes
            if not self.trace.reserve_arrays(nbytes):
                raise MemoryError
            if is_tensor:
                tensor = value.detach().cpu()
                if dtype == "torch.bfloat16":
                    tensor = tensor.float()
                value = tensor.numpy()
            array = np.array(value, copy=True)
            key = f"array_{len(self.arrays):04d}"
            self.arrays[key] = array
            return {"array": key, "dtype": dtype, "shape": list(array.shape)}
        if isinstance(value, Mapping):
            return {str(k): self._freeze(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._freeze(v) for v in value]
        return json_value(value)


class DiagnosticTrace:
    def __init__(self, root, role, metadata, *, max_chunks=12, max_array_mib=512,
                 max_events=50_000, max_event_bytes=64 * 1024**2, queue_size=128):
        if not 1 <= max_chunks <= 64 or not 1 <= max_array_mib <= 2048:
            raise ValueError("diagnostics require 1..64 chunks and 1..2048 MiB")
        self.path = Path(root) / f"{role}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid4().hex[:8]}"
        self.path.mkdir(parents=True, mode=0o700, exist_ok=False)
        self.max_chunks = max_chunks
        self.max_array_bytes = max_array_mib * 1024**2
        self.max_events, self.max_event_bytes = max_events, max_event_bytes
        self._lock = Lock()
        self._queue = Queue(maxsize=queue_size)
        self._closed = False
        self.stats = dict(chunks_started=0, chunks_saved=0, array_bytes_reserved=0,
                          event_bytes_reserved=0, events_queued=0, dropped=0, write_errors=0)
        self._write_json(self.path / "metadata.json", {
            "schema": 1, "role": role, "wall_us": time.time_ns() // 1000,
            "monotonic_ns": time.monotonic_ns(), "metadata": metadata,
            "limits": dict(max_chunks=max_chunks, max_array_mib=max_array_mib,
                           max_events=max_events, max_event_bytes=max_event_bytes),
            "timing_note": "GPU tensor capture synchronizes. Snapshot-call timings include device waits and do not isolate incremental overhead. Host clocks are not guaranteed synchronized.",
        })
        # Fail at startup if the event stream cannot be opened, rather than losing
        # the worker thread and blocking a later close on a full queue.
        with (self.path / "events.jsonl").open("a"):
            pass
        self._worker = Thread(target=self._write_loop, name=f"{role}-diagnostics", daemon=True)
        self._worker.start()
        logger.warning("Diagnostic trace enabled: %s (bounded; may add latency)", self.path)

    @staticmethod
    def _write_json(path, data):
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(json_value(data), indent=2, allow_nan=False) + "\n")
        tmp.replace(path)

    def reserve_arrays(self, size):
        with self._lock:
            if self.stats["array_bytes_reserved"] + size > self.max_array_bytes:
                return False
            self.stats["array_bytes_reserved"] += size
            return True

    def begin(self, context):
        with self._lock:
            if self._closed or self.stats["chunks_started"] >= self.max_chunks:
                return None
            self.stats["chunks_started"] += 1
            number = self.stats["chunks_started"]
        return Capture(self, number, context)

    def _drop(self):
        with self._lock:
            self.stats["dropped"] += 1
            first = self.stats["dropped"] == 1
        if first:
            logger.warning("Diagnostic data dropped (queue or storage limit): %s", self.path)

    def _enqueue(self, item):
        if self._closed:
            self._drop()
            return
        try:
            self._queue.put_nowait(item)
        except Full:
            self._drop()

    def event(self, event, **data):
        payload = dict(event=event, wall_us=time.time_ns() // 1000,
                       monotonic_ns=time.monotonic_ns(), **data)
        encoded = json.dumps(json_value(payload), allow_nan=False) + "\n"
        with self._lock:
            over = (self.stats["events_queued"] >= self.max_events or
                    self.stats["event_bytes_reserved"] + len(encoded.encode()) > self.max_event_bytes)
            if not over:
                self.stats["events_queued"] += 1
                self.stats["event_bytes_reserved"] += len(encoded.encode())
        if over:
            self._drop()
        else:
            self._enqueue(("event", encoded))

    def submit(self, capture):
        capture.structure["capture_wall_ms"] = capture.copy_ns / 1e6
        capture.structure["array_budget_exceeded"] = capture.overflow
        self._enqueue(("capture", capture))
        if capture.overflow:
            logger.warning("Diagnostic array budget exceeded; this snapshot is incomplete: %s", self.path)
        logger.info("Queued diagnostic prediction %s/%s; snapshot calls %.1f ms (includes GPU waits)",
                    capture.number, self.max_chunks, capture.copy_ns / 1e6)
        if capture.number == self.max_chunks:
            logger.warning("Diagnostic array capture limit reached; inference continues until stopped")

    def _write_loop(self):
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                kind, data = item
                if kind == "event":
                    # Do not keep a descriptor permanently open on a Modal volume:
                    # a volume commit can reload its mount after persisting changes.
                    with (self.path / "events.jsonl").open("a") as events:
                        events.write(data)
                else:
                    path = self.path / f"chunk-{data.number:04d}.npz"
                    temporary = path.with_suffix(".npz.tmp")
                    with temporary.open("wb") as out:
                        np.savez(out, **data.arrays)
                    temporary.replace(path)
                    data.structure["npz_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    self._write_json(path.with_suffix(".json"), data.structure)
                    with self._lock:
                        self.stats["chunks_saved"] += 1
                    logger.info("Saved diagnostic prediction %s/%s in %s",
                                data.number, self.max_chunks, self.path)
            except Exception:
                with self._lock:
                    self.stats["write_errors"] += 1
                logger.exception("Diagnostic write failed in %s", self.path)
            finally:
                self._queue.task_done()

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._worker.join()
        self._write_json(self.path / "summary.json", self.stats)


def small_file_manifest(folder, *, max_bytes=1024**2):
    """Hash small checkpoint configs/statistics, never multi-GB weights or secrets."""
    result = {}
    for path in sorted(Path(folder).glob("*")):
        if path.is_file() and path.suffix in (".json", ".safetensors"):
            size = path.stat().st_size
            result[path.name] = {"bytes": size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if size <= max_bytes else None}
    return result
