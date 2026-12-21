"""Chunk playback and joint limits on a follower, on a made-up clock (no hardware).

Run from the repo root: ``uv run pytest tests``.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from repoch_client.lib.p2p.action_chunk import ActionChunk, Combine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repoch_cookbook.robots.chunk_player import ChunkPlayer, monotonic_time_us  # noqa: E402
from repoch_cookbook.robots.joint_limits import JointLimits  # noqa: E402

T0 = 1_000_000_000
DT = 100_000
S = 1_000_000


class PlayerRig:
    """Drive the real player with explicit wall and monotonic test clocks.

    Normal legacy cases advance both together. Regression cases can step wall
    time independently; no playback/interpolation logic is duplicated here.
    """

    def __init__(self, *args, **kwargs):
        self.monotonic_us = T0
        self.player = ChunkPlayer(*args, monotonic_us=lambda: self.monotonic_us, **kwargs)

    def push(self, value, now_us, *, monotonic_us=None):
        self.monotonic_us = now_us if monotonic_us is None else monotonic_us
        return self.player.push(value, now_us)

    def target(self, now_us, held=None, *, monotonic_us=None, diagnostic=None):
        self.monotonic_us = now_us if monotonic_us is None else monotonic_us
        return self.player.target(now_us, held, diagnostic=diagnostic)

    def clear(self):
        self.player.clear()


def chunk(values, t0=T0, combine=None, name="a", seq=1):
    series = {name: np.asarray(values, dtype=float)}
    return ActionChunk(seq, t0, DT, combine or Combine.latest(0), series)


def test_steps_are_due_from_the_observation_and_interpolated():
    player = PlayerRig(["a"])
    assert player.push(chunk([0, 10, 20]), T0 + DT) is None

    assert player.target(T0 + DT) == {"a": 10}
    assert player.target(T0 + DT + DT // 2) == {"a": 15}
    assert player.target(T0 + 2 * DT) == {"a": 20}
    assert player.target(T0 + 2 * DT + 1) is None


def test_a_chunk_that_ended_before_it_arrived_is_refused():
    assert "ended" in PlayerRig(["a"]).push(chunk([0, 10, 20]), T0 + 3 * DT)


def test_on_arrival_a_slow_policys_chunk_is_played_from_its_first_step():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    arrived = T0 + 3 * S

    assert player.push(chunk([0, 10, 20]), arrived) is None
    assert player.target(arrived) == {"a": 0}
    assert player.target(arrived + 2 * DT) == {"a": 20}
    assert player.target(arrived + 2 * DT + 1) is None


def test_on_arrival_a_chunk_older_than_the_maximum_is_refused():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)

    assert player.push(chunk([0, 10]), T0 + 5 * S) is None
    assert "old" in player.push(chunk([0, 10], t0=T0 + 1), T0 + 600 * S)


def test_starting_on_arrival_needs_a_maximum_age():
    with pytest.raises(ValueError, match="maximum age"):
        PlayerRig(["a"], start="arrival")


@pytest.mark.parametrize("age", [0, -1, float("nan"), float("inf")])
def test_the_maximum_age_must_mean_something(age):
    with pytest.raises(ValueError, match="positive"):
        PlayerRig(["a"], start="arrival", max_age_s=age)


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        (chunk([0, float("nan")]), "finite"),
        (chunk([0, 1], name="b"), "unknown series"),
        (chunk([0, 1], t0=T0 + 3 * S), "future"),
    ],
)
def test_malformed_chunks_are_refused(bad, why):
    player = PlayerRig(["a"])
    assert why in player.push(bad, T0)
    assert player.target(T0) is None


def test_a_chunk_from_an_older_observation_is_refused():
    player = PlayerRig(["a"])
    player.push(chunk([0, 10]), T0)
    assert "no newer" in player.push(chunk([5, 5]), T0)


def test_latest_fades_from_the_previous_chunk():
    player = PlayerRig(["a"])
    player.push(chunk([0] * 10), T0)
    player.target(T0)
    player.push(chunk([100] * 10, t0=T0 + DT, combine=Combine.latest(200)), T0 + DT)

    assert player.target(T0 + DT) == {"a": 0}
    assert player.target(T0 + 2 * DT) == {"a": pytest.approx(50)}
    assert player.target(T0 + 3 * DT) == {"a": 100}


def test_after_a_gap_a_chunk_fades_from_the_held_goal():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    player.push(chunk([100] * 10, combine=Combine.latest(200)), T0)

    assert player.target(T0, {"a": 40}) == {"a": 40}
    assert player.target(T0 + DT, {"a": 41}) == {"a": pytest.approx(70)}


def test_ensemble_weights_the_oldest_chunk_most():
    player = PlayerRig(["a"])
    for i, value in enumerate([0, 10]):
        player.push(chunk([value] * 10, t0=T0 + i, combine=Combine.ensemble(0.5)), T0 + i)

    w = np.exp(-0.5)
    assert player.target(T0 + DT) == {"a": pytest.approx(10 * w / (1 + w))}


def test_chunks_started_on_arrival_cannot_be_ensembled():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    assert "ensembled" in player.push(chunk([0], combine=Combine.ensemble(0.1)), T0)


def test_clear_stops_playback():
    player = PlayerRig(["a"])
    player.push(chunk([0] * 10), T0)
    player.clear()
    assert player.target(T0) is None


# --- clock discontinuities -------------------------------------------------------


def test_playback_clock_prefers_raw_time_over_the_ntp_adjusted_timer():
    def raw_time(clock_id):
        assert clock_id == 4
        return 1_234_567_890
    def adjusted_time():
        pytest.fail('must not use the slewed clock when raw time is available')
    clock = SimpleNamespace(CLOCK_MONOTONIC_RAW=4, clock_gettime_ns=raw_time, monotonic=adjusted_time)
    assert monotonic_time_us(clock) == 1_234_567


def test_playback_clock_has_a_monotonic_fallback_on_other_platforms():
    assert monotonic_time_us(SimpleNamespace(monotonic=lambda: 1.234567)) == 1_234_567


def test_arrival_playback_does_not_rewind_when_wall_time_steps_back():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    arrived = T0 + 3 * S
    player.push(chunk([0, 10, 20, 30]), arrived, monotonic_us=5 * S)
    assert player.target(arrived + 2 * DT, monotonic_us=5 * S + 2 * DT) == {"a": 20}
    assert player.target(arrived - S, monotonic_us=5 * S + 2 * DT + DT // 2) == {"a": 25}
    assert player.target(arrived - S, monotonic_us=5 * S + 3 * DT + 1) is None


def test_42_target_chunk_expires_once_despite_the_recorded_1_46s_backstep():
    dt = 33_333
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    value = ActionChunk(12, T0, dt, Combine.latest(0), {"a": np.arange(42, dtype=float)})
    arrived = T0 + 3 * S
    player.push(value, arrived, monotonic_us=5 * S)
    positions = []
    for i in range(90):
        wall = arrived + i * dt - (1_460_199 if i >= 40 else 0)
        target = player.target(wall, monotonic_us=5 * S + i * dt)
        if target is not None:
            positions.append(target['a'])
    assert positions == list(range(42))


def test_wall_time_jump_forward_cannot_skip_an_active_chunk():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    player.push(chunk([0, 10, 20]), T0, monotonic_us=5 * S)
    assert player.target(T0 + 60 * S, monotonic_us=5 * S + DT) == {"a": 10}


def test_observation_start_is_mapped_once_and_preserves_elapsed_steps():
    player = PlayerRig(["a"])
    player.push(chunk([0, 10, 20, 30]), T0 + DT, monotonic_us=5 * S)
    assert player.target(T0 + DT, monotonic_us=5 * S) == {"a": 10}
    assert player.target(T0 - S, monotonic_us=5 * S + DT // 2) == {"a": 15}


def test_fade_weight_uses_monotonic_time_after_a_wall_time_step():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    player.push(chunk([100] * 10, combine=Combine.latest(200)), T0, monotonic_us=5 * S)
    assert player.target(T0, {'a': 40}, monotonic_us=5 * S) == {'a': 40}
    assert player.target(T0 - S, {'a': 40}, monotonic_us=5 * S + DT) == {'a': pytest.approx(70)}


def test_source_freshness_still_uses_epoch_age_not_monotonic_origin():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    assert 'old' in player.push(chunk([0, 10]), T0 + 6 * S, monotonic_us=0)
    assert 'future' in player.push(chunk([0, 10], t0=T0 + 3 * S), T0, monotonic_us=0)


def test_diagnostics_name_the_two_time_domains():
    player = PlayerRig(["a"], start="arrival", max_age_s=5)
    player.push(chunk([0, 10, 20]), T0, monotonic_us=5 * S)
    detail = {}
    player.target(T0 - S, monotonic_us=5 * S + DT, diagnostic=detail)
    assert detail['now_us'] == T0 - S
    assert detail['playback_us'] == 5 * S + DT
    assert detail['playback_clock'] == 'monotonic'
    assert detail['contributors'][0]['t0_us'] == T0
    assert detail['contributors'][0]['position'] == 1


# --- limits ----------------------------------------------------------------------


def test_a_goal_is_kept_to_the_travel_and_to_one_step():
    limits = JointLimits({"a": (-10, 10)}, max_step=2)
    assert limits.limit({"a": 90}, {"a": 0}) == {"a": 2}
    assert limits.limit({"a": -90}, {"a": 0}) == {"a": -2}
    assert limits.limit({"a": 90}, {"a": 9}) == {"a": 10}


def test_a_joint_outside_its_travel_is_stepped_back_inside():
    assert JointLimits({"a": (-10, 10)}, max_step=2).limit({"a": 50}, {"a": 15}) == {"a": 13}


def test_there_is_nothing_safe_to_send_without_a_measurement_or_a_number():
    limits = JointLimits({"a": (-10, 10)}, max_step=2)
    for goal, measured in [({"a": 1}, {}), ({"b": 1}, {"b": 1}), ({"a": float("nan")}, {"a": 0})]:
        with pytest.raises(ValueError):
            limits.limit(goal, measured)
