"""Starting and stopping recordings and live labels from the Repoch Leader's buttons.

Every toggle reads the server's state and acts on what the server resolves for the
leader's device, with ``active_scene`` (``specs/device-recording.md`` §12), carrying its
press's button edge as the time. A record press stops the recording ``status`` resolves,
or a start still opening its channels, else starts one: the most recently activated
scene containing the leader, or its device-only scene. A label press closes the open
draft on that recording, else opens one.

Nothing is remembered between presses, so two leaders in one scene act as one: either
handle stops the recording or label the other started. An open label is the server's
default draft, one per recording and user, so this holds for leaders run under the same
account.

The leader carries out its presses one at a time, so a second press cannot cancel its
own pending start: it runs once the start has answered, and stops the recording that
started (or, if the start failed, starts another). Only a stop from another client, such
as the web app's, cancels a start in flight.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# The handle's DRV2605L ROM effects that confirm each action, told apart by count and
# length: one click, two clicks, three clicks, a long buzz.
LABEL_STARTED = 1  # Strong Click 100%
LABEL_STOPPED = 10  # Double Click 100%
RECORDING_STARTED = 12  # Triple Click 100%
RECORDING_STOPPED = 15  # 750 ms Alert 100%


class Api(Protocol):
    """What the controls need of the server, as ``repoch.recording`` and ``repoch.labels``
    provide it. Times are microseconds since the epoch."""

    def status(self, device_id: str, active_scene: bool) -> dict: ...
    def start(self, device_id: str, active_scene: bool, timestamp_us: int) -> str: ...
    def stop(self, device_id: str, active_scene: bool, timestamp_us: int) -> dict: ...
    def draft(self, device_id: str, active_scene: bool) -> dict | None: ...
    def open_label(self, device_id: str, text: str, start_us: int, active_scene: bool) -> None: ...
    def close_label(self, device_id: str, end_us: int, active_scene: bool) -> dict: ...


class RepochApi:
    """``Api`` over a ``Repoch`` client's recording and labels APIs."""

    def __init__(self, repoch: Any):
        self._recording = repoch.recording
        self._labels = repoch.labels

    def status(self, device_id: str, active_scene: bool) -> dict:
        return self._recording.status(device_id, active_scene=active_scene)

    def start(self, device_id: str, active_scene: bool, timestamp_us: int) -> str:
        return self._recording.start(
            device_id, active_scene=active_scene, timestamp_us=timestamp_us
        )

    def stop(self, device_id: str, active_scene: bool, timestamp_us: int) -> dict:
        return self._recording.stop(device_id, active_scene=active_scene, timestamp_us=timestamp_us)

    def draft(self, device_id: str, active_scene: bool) -> dict | None:
        return self._labels.draft(device_id, active_scene=active_scene)

    def open_label(self, device_id: str, text: str, start_us: int, active_scene: bool) -> None:
        self._labels.open_draft(device_id, text, start_us=start_us, active_scene=active_scene)

    def close_label(self, device_id: str, end_us: int, active_scene: bool) -> dict:
        return self._labels.close_draft(device_id, end_us=end_us, active_scene=active_scene)


class SessionControls:
    """Recording and live-label toggles for the device ``device_id``.

    Each toggle takes its press's button edge ``at_us`` (microseconds since the epoch),
    makes blocking server calls and returns the haptic effect confirming what it did; it
    raises on failure. Not thread-safe: call it from one thread.
    """

    def __init__(self, api: Api, device_id: str, label_text: str):
        self._api = api
        self._device_id = device_id
        self._label_text = label_text

    def toggle_recording(self, at_us: int) -> int:
        """Stop the recording the leader resolves to, or the start still opening it,
        else start one. The server saves the leader's open label as the stop ends it."""
        status = self._api.status(self._device_id, active_scene=True)
        if status.get("resolved_recording") is not None or status.get("starting"):
            self._api.stop(self._device_id, active_scene=True, timestamp_us=at_us)
            logger.info("Recording stopped")
            return RECORDING_STOPPED
        self._api.start(self._device_id, active_scene=True, timestamp_us=at_us)
        logger.info("Recording started")
        return RECORDING_STARTED

    def toggle_label(self, at_us: int) -> int:
        """Close the open label on the recording the leader resolves to, else open one.

        Raises when nothing is recording (the server answers 400).
        """
        draft = self._api.draft(self._device_id, active_scene=True)
        if draft is not None:
            self._api.close_label(self._device_id, end_us=at_us, active_scene=True)
            logger.info(f"Label {draft['label']!r} stopped")
            return LABEL_STOPPED
        self._api.open_label(self._device_id, self._label_text, start_us=at_us, active_scene=True)
        logger.info(f"Label {self._label_text!r} started")
        return LABEL_STARTED
