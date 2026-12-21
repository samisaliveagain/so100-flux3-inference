"""The SO101 follower's chunk playback, limits and issued-command channel (no hardware).

Run from the repo root: ``uv run pytest tests``.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from repoch_client.lib.p2p.action_chunk import ActionChunk, Combine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from repoch_cookbook.robots.so101 import follower as module  # noqa: E402

NAMES = module.SERIES_NAMES
TRAVEL = dict.fromkeys(NAMES, (-100.0, 100.0))


class _Channel:
    def __init__(self):
        self.sent = []
        self.source_live = True

    def log_ts(self, values, timestamp_us=None):
        self.sent.append((timestamp_us, dict(values)))

    def source_failed(self, gone=False):
        pass


class _Device:
    """Stands in for both ``device.input`` and ``device.output``."""

    def __init__(self):
        self.channels = {}
        self.input = self.output = self

    def time_series(self, stream_name, **_):
        return self.channels.setdefault(stream_name, _Channel())

    def action_chunk(self, stream_name, **_):
        return self.channels.setdefault(stream_name, _Channel())


class _Motor:
    """An arm that reaches its goal at once, unless it is stuck."""

    def __init__(self, *_):
        self.position = dict.fromkeys(NAMES, 0.0)
        self.goals = []
        self.stuck = False
        self.read_error = None

    def get_observation(self):
        if self.read_error:
            raise self.read_error
        return dict(self.position)

    def send_action(self, goal):
        self.goals.append(dict(goal))
        if not self.stuck:
            self.position.update(goal)
        return dict(goal)


@pytest.fixture
def clock(monkeypatch):
    """A clock the test moves by hand, for the module's wall and monotonic time alike."""
    state = SimpleNamespace(us=1_000_000_000)
    fake = SimpleNamespace(
        time_ns=lambda: state.us * 1000,
        monotonic=lambda: state.us / 1e6,
        perf_counter=lambda: state.us / 1e6,
        sleep=lambda s: None,
    )
    monkeypatch.setattr(module, "time", fake)
    return state


@pytest.fixture
def make(monkeypatch, clock):
    def build(**config):
        device = _Device()
        monkeypatch.setattr(module, "SOFollower", _Motor)
        monkeypatch.setattr(module, "Repoch", lambda: SimpleNamespace(device=lambda _: device))
        arm = module.SO101Follower(module.SO101FollowerConfig(port="x", **config))
        arm._limits = module.JointLimits(TRAVEL, arm.config.max_step)
        arm.channels = device.channels
        return arm

    return build


def tick(arm, clock, dt_us=20_000):
    """One pass of the observation loop, then ``dt_us`` of time."""
    passes = iter([False, True])
    arm._stop_event = SimpleNamespace(is_set=lambda: next(passes))
    arm._observations_loop()
    clock.us += dt_us


def send_chunk(arm, clock, value, *, observed_s_ago=0.0, steps=10, name=NAMES[0]):
    t0 = clock.us - round(observed_s_ago * 1e6)
    chunk = ActionChunk(1, t0, 33_333, Combine.latest(0), {name: np.full(steps, float(value))})
    arm._on_chunk(SimpleNamespace(data=chunk))


def test_a_far_target_is_approached_one_limited_step_at_a_time(make, clock):
    arm = make()
    send_chunk(arm, clock, 90)
    for _ in range(3):
        tick(arm, clock)
    assert [g[NAMES[0]] for g in arm.motor.goals] == [2, 4, 6]


def test_wall_clock_correction_does_not_pause_or_restart_arrival_playback(make, clock, monkeypatch):
    monotonic = SimpleNamespace(us=clock.us)
    monkeypatch.setattr(module.time, 'monotonic', lambda: monotonic.us / 1e6)
    arm = make(chunk_start='arrival')
    send_chunk(arm, clock, 90, steps=10)
    tick(arm, clock)
    monotonic.us += 20_000
    clock.us -= 1_450_000
    tick(arm, clock)
    assert [g[NAMES[0]] for g in arm.motor.goals] == [2, 4]
    monotonic.us += 400_000
    tick(arm, clock)
    assert len(arm.motor.goals) == 2  # expired by elapsed time, despite old epoch time


def test_a_blocked_joint_is_never_pushed_further_than_one_step(make, clock):
    arm = make()
    arm.motor.stuck = True
    send_chunk(arm, clock, 90)
    for _ in range(5):
        tick(arm, clock)
    assert {g[NAMES[0]] for g in arm.motor.goals} == {2}


def test_a_reply_that_is_minutes_late_moves_nothing(make, clock):
    arm = make(chunk_start="arrival")
    send_chunk(arm, clock, 90, observed_s_ago=600)
    tick(arm, clock)
    assert arm.motor.goals == []


def test_a_reply_slower_than_the_chunk_plays_when_it_starts_on_arrival(make, clock):
    for start, plays in [("observation", False), ("arrival", True)]:
        arm = make(chunk_start=start)
        send_chunk(arm, clock, 90, observed_s_ago=3)
        tick(arm, clock)
        assert bool(arm.motor.goals) is plays


def test_the_arm_holds_once_the_chunk_ends(make, clock):
    arm = make()
    send_chunk(arm, clock, 1, steps=2)
    for _ in range(10):
        tick(arm, clock)
    assert len(arm.motor.goals) == 2


@pytest.mark.parametrize("comes_back", [False, True])
def test_losing_the_policy_drops_its_plan(make, clock, comes_back):
    arm = make()
    send_chunk(arm, clock, 90)
    tick(arm, clock)
    arm.channels["action_chunk"].source_live = False
    tick(arm, clock)
    arm.channels["action_chunk"].source_live = comes_back
    tick(arm, clock)
    assert len(arm.motor.goals) == 1


def test_nothing_is_sent_on_a_tick_whose_reading_failed(make, clock):
    arm = make()
    send_chunk(arm, clock, 90)
    arm.motor.read_error = ConnectionError("no status packet")
    tick(arm, clock)
    assert arm.motor.goals == []


class _FailingSerialPort:
    """Exercise the installed packet handler's exception path without hardware."""

    def __init__(self):
        self.is_using = False
        self.cleared = 0

    def clearPort(self):
        self.cleared += 1

    def writePort(self, packet):
        raise OSError("USB write failed")


def test_serial_exception_does_not_leave_future_joint_reads_busy(make, clock):
    from scservo_sdk.protocol_packet_handler import protocol_packet_handler
    from scservo_sdk.scservo_def import COMM_PORT_BUSY

    arm = make()
    port = _FailingSerialPort()
    arm.motor.bus = SimpleNamespace(port_handler=port)
    handler = protocol_packet_handler()
    packet = [255, 255, 1, 4, 2, 56, 2, 0]
    # Show that the installed SDK itself latches busy after the serial exception.
    with pytest.raises(OSError, match="USB write failed"):
        handler.txPacket(port, packet.copy())
    assert port.is_using
    assert handler.txPacket(port, packet.copy()) == COMM_PORT_BUSY

    reads = arm.motor.get_observation

    def failed_read():
        assert port.is_using
        raise ConnectionError(handler.getTxRxResult(COMM_PORT_BUSY))

    arm.motor.get_observation = failed_read
    send_chunk(arm, clock, 90)
    tick(arm, clock)
    assert not port.is_using
    assert arm.motor.goals == []
    assert not arm.channels["joint_positions"].sent
    arm.motor.get_observation = reads
    tick(arm, clock)
    assert arm.channels["joint_positions"].sent
    assert arm.motor.goals == [{NAMES[0]: 2.0}]


@pytest.mark.parametrize("chunk", [False, True])
def test_failed_goal_releases_sdk_busy_without_acknowledging_command(make, clock, chunk):
    arm = make()
    port = _FailingSerialPort()
    arm.motor.bus = SimpleNamespace(port_handler=port)

    def failed_goal(goal):
        port.is_using = True
        raise OSError("USB write failed")

    arm.motor.send_action = failed_goal
    if chunk:
        send_chunk(arm, clock, 90)
        tick(arm, clock)
    else:
        arm._on_action(SimpleNamespace(data={NAMES[0]: 1.0}))
    assert not port.is_using
    assert arm._issued == {}
    assert arm.motor.goals == []


def test_per_step_actions_wait_for_the_chunk_to_finish(make, clock):
    arm = make()
    action = SimpleNamespace(data={NAMES[0]: 50.0})
    send_chunk(arm, clock, 1, steps=2)
    tick(arm, clock)
    arm._on_action(action)
    assert arm.motor.goals[-1] == {NAMES[0]: 1}

    clock.us += 1_000_000
    arm._on_action(action)
    assert arm.motor.goals[-1] == {NAMES[0]: 50}  # as sent: teleop is not limited by default


def test_per_step_actions_can_be_limited(make, clock):
    arm = make(limit_actions=True)
    arm._on_action(SimpleNamespace(data={NAMES[0]: 50.0}))
    assert arm.motor.goals == []  # nothing measured yet, so nothing to limit against

    tick(arm, clock)
    arm._on_action(SimpleNamespace(data={NAMES[0]: 50.0}))
    assert arm.motor.goals == [{NAMES[0]: 2}]


def test_issued_actions_pairs_each_reading_with_the_goal_then_in_force(make, clock):
    arm = make()
    tick(arm, clock)
    assert arm.channels["issued_actions"].sent == []

    send_chunk(arm, clock, 90)
    for _ in range(3):
        tick(arm, clock)
    issued = arm.channels["issued_actions"].sent
    readings = dict(arm.channels["joint_positions"].sent)
    assert [v[NAMES[0]] for _, v in issued] == [2, 4]  # limited, not the 90 asked for
    assert all(t in readings for t, _ in issued)


def test_travel_comes_from_the_calibration():
    motors = {"gripper": SimpleNamespace(id=6)}
    calibration = {"gripper": SimpleNamespace(range_min=1000, range_max=3000)}
    bus = SimpleNamespace(
        motors=motors, calibration=calibration, _normalize=lambda v: {6: (3000 - v[6]) / 20}
    )
    assert module.calibrated_travel(bus) == {"gripper.pos": (0, 100)}
