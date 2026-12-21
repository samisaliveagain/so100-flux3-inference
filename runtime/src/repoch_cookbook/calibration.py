"""Arm calibration files, kept in the Repoch client's config directory.

A file holds a ``JointCalibration`` per servo joint (``repoch_client.lib.feetech.joints``)
and, for an arm with the Repoch Handle, the handle's ``EncoderCalibration``.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from repoch_client.config.loader import config_dir
from repoch_client.lib.feetech.joints import JointCalibration
from repoch_client.lib.repoch_handle import EncoderCalibration

FORMAT_VERSION = 1


class CalibrationError(ValueError):
    """A calibration file that cannot be read or is not in a format this code reads."""


def calibration_path(arm: str, arm_id: str, directory: Path | None = None) -> Path:
    """The calibration file of the ``arm`` (e.g. ``repoch_leader``) saved as ``arm_id``:
    ``<config dir>/calibration/<arm>/<arm_id>.json``, or ``<directory>/<arm_id>.json``
    when ``directory`` is given."""
    return (directory or config_dir() / "calibration" / arm) / f"{arm_id}.json"


@dataclass
class ArmCalibration:
    """Everything that turns an arm's raw readings into joint values."""

    joints: dict[str, JointCalibration]
    handle: EncoderCalibration | None = None

    def save(self, path: Path) -> None:
        """Write to ``path``, creating its directory.

        The file is replaced in one step once the new contents are on disk, so ``path``
        holds either the old calibration or the new one, never a partial file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict = {
            "version": FORMAT_VERSION,
            "joints": {name: asdict(joint) for name, joint in self.joints.items()},
        }
        if self.handle is not None:
            data["handle"] = asdict(self.handle)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(data, indent=2) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path: Path) -> ArmCalibration | None:
        """The calibration at ``path``, or None if there is none.

        Raises CalibrationError, naming ``path``, for a file that cannot be read or is
        not in a format this code reads.
        """
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as e:  # ValueError covers bad JSON and bad UTF-8
            raise CalibrationError(f"{path}: unreadable calibration ({e})") from e
        version = data.get("version") if isinstance(data, dict) else None
        if version != FORMAT_VERSION:
            raise CalibrationError(f"{path}: unsupported calibration version {version!r}")
        try:
            handle = data.get("handle")
            return cls(
                joints={name: JointCalibration(**joint) for name, joint in data["joints"].items()},
                handle=None if handle is None else EncoderCalibration(**handle),
            )
        except (KeyError, TypeError, AttributeError) as e:
            raise CalibrationError(f"{path}: malformed calibration ({e!r})") from e

    def missing(self, joints: list[str], *, handle: bool = False) -> list[str]:
        """Which of ``joints``, and the handle when ``handle``, this calibration lacks."""
        absent = [name for name in joints if name not in self.joints]
        if handle and self.handle is None:
            absent.append("the handle")
        return absent
