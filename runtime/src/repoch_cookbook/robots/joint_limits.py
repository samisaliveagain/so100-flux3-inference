"""What a follower may send its motors: calibrated travel and a step from where it is."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class JointLimits:
    """Limits on a position command, in the follower's own joint units.

    ``bounds`` is each joint's calibrated travel. ``max_step`` is how far past the
    measured position one command may reach, which caps both the speed of a move and
    how hard a blocked joint pushes; ``None`` leaves it uncapped.
    """

    bounds: Mapping[str, tuple[float, float]]
    max_step: float | None = None

    def __post_init__(self):
        if self.max_step is not None and not (math.isfinite(self.max_step) and self.max_step > 0):
            raise ValueError(f"the maximum step must be positive, not {self.max_step}")

    def limit(self, goal: Mapping[str, float], measured: Mapping[str, float]) -> dict[str, float]:
        """``goal`` cut to the limits. A joint outside its travel is stepped back inside.

        Raises ``ValueError`` on a joint with no bounds or measurement, or a value that is
        not finite: there is nothing safe to send.
        """
        result = {}
        for name, value in goal.items():
            if name not in self.bounds or name not in measured:
                raise ValueError(f"no limits or measurement for {name}")
            if not (math.isfinite(value) and math.isfinite(measured[name])):
                raise ValueError(f"{name} is not finite")
            low, high = self.bounds[name]
            value = min(high, max(low, value))
            if self.max_step is not None:
                here = measured[name]
                value = min(here + self.max_step, max(here - self.max_step, value))
            result[name] = float(value)
        return result
