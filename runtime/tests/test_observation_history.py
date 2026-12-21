"""Windows of past observations for history-conditioned policies (no policy or GPU).

Run from the repo root: ``uv run pytest tests``.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repoch_cookbook.controllers.observation_history import ObservationHistory  # noqa: E402

T0 = 1_000_000_000
TICK = 1e6 / 30


def history(**kwargs):
    return ObservationHistory({"": ["a"]}, ["cam"], ticks=8, fps=30, **kwargs)


def frame(value):
    return np.full((2, 2, 3), value, dtype=np.uint8)


def fill(h, *, seconds=1.0, state_hz=50, camera_hz=24, camera_lag_s=0.0):
    """Joint ``a`` reads the time in ms; each frame holds its own number."""
    for i in range(round(seconds * state_hz) + 1):
        t = T0 + round(i * 1e6 / state_hz)
        h.push_state("", t, {"a": (t - T0) / 1000})
    for i in range(round((seconds - camera_lag_s) * camera_hz) + 1):
        h.push_frame("cam", T0 + round(i * 1e6 / camera_hz), frame(i))


def test_a_window_is_one_control_tick_apart_and_ends_at_the_newest_reading():
    h = history()
    fill(h)
    window = h.window()

    assert window.t0_us == T0 + 1_000_000
    assert window.state.shape == (8, 1) and window.state.dtype == np.float32
    assert window.frames["cam"].shape == (8, 2, 2, 3)
    due = [1000 - i * TICK / 1000 for i in reversed(range(8))]
    assert window.state[:, 0] == pytest.approx(due, abs=10)  # half a 50 Hz period


def test_the_window_waits_for_cameras_that_arrive_later_than_joints():
    h = history()
    fill(h, camera_lag_s=0.25)
    window = h.window()

    assert window.t0_us == pytest.approx(T0 + 750_000, abs=25_000)
    assert window.frames["cam"][-1, 0, 0, 0] == 18  # captured at 750 ms


def test_a_frozen_camera_stops_the_window_from_advancing():
    h = history()
    fill(h)
    h.push_frame("cam", T0 + 1_000_001, frame(0))
    before = h.window().t0_us
    for i in range(1, 20):
        h.push_state("", T0 + 1_000_000 + i * 20_000, {"a": 0})
    assert h.window().t0_us == before


def test_each_tick_has_the_command_then_in_force():
    h = history()
    fill(h)
    h.push_command("", T0 + 800_000, {"a": -1})
    h.push_command("", T0 + 950_000, {"a": -2})
    window = h.window()

    # Ticks fall at 767, 800, 833, 867, 900, 933, 967 and 1000 ms.
    assert window.commands[1:, 0].tolist() == [-1] * 5 + [-2] * 2
    assert window.commands[0, 0] == window.state[0, 0]  # not commanded yet: where it was


@pytest.mark.parametrize("missing", ["state", "frames"])
def test_there_is_no_window_until_every_tick_is_covered(missing):
    h = history()
    if missing == "state":
        h.push_frame("cam", T0, frame(0))
    else:
        h.push_state("", T0, {"a": 0})
    assert h.window() is None

    fill(h, seconds=0.1)
    assert h.window() is None


def test_a_gap_in_the_readings_breaks_the_window():
    h = history()
    fill(h, seconds=0.5)
    t = T0 + 800_000
    for i in range(3):
        h.push_state("", t + i * 20_000, {"a": 0})
        h.push_frame("cam", t + i * 20_000, frame(0))
    assert h.window() is None


def test_samples_overtaken_on_the_network_are_dropped():
    h = history()
    fill(h)
    h.push_state("", T0 + 500_000, {"a": -999})
    assert h.window().state.min() >= 0


def test_arms_are_joined_in_order():
    h = ObservationHistory({"left_": ["a"], "right_": ["a", "b"]}, [], ticks=2, fps=10)
    for i in range(5):
        h.push_state("left_", T0 + i * 100_000, {"a": 1})
        h.push_state("right_", T0 + i * 100_000 + 5_000, {"b": 3, "a": 2})
    assert h.window().state.tolist() == [[1, 2, 3], [1, 2, 3]]
