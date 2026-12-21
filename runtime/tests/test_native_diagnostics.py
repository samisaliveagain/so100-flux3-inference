"""Trace the native inference/follower path with fake policy and motor only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from repoch_cookbook.controllers.inference import InferenceController
from repoch_cookbook.controllers.observation_history import ObservationHistory
from repoch_cookbook.diagnostics import DiagnosticTrace
from repoch_cookbook.robots.so101 import follower
from test_so101_follower import clock, make, send_chunk, tick, NAMES


def test_provenance_preserves_exact_source_times_and_fallbacks():
    history = ObservationHistory({'': ['a']}, ['scene'], ticks=3, fps=10)
    for i in range(3):
        history.push_state('', 1_000_000 + i * 100_000, {'a': i})
        history.push_frame('scene', 1_000_000 + i * 100_000 + 5_000, np.zeros((2, 2, 3), dtype=np.uint8))
    history.push_command('', 1_050_000, {'a': 99})
    ordinary = history.window()
    traced = history.window(include_timestamps=True)
    np.testing.assert_array_equal(ordinary.state, traced.state)
    np.testing.assert_array_equal(ordinary.commands, traced.commands)
    assert ordinary.sample_times_us is None
    assert traced.sample_times_us['states'][''] == [1_000_000, 1_100_000, 1_200_000]
    assert traced.sample_times_us['commands'][''] == [None, 1_050_000, 1_050_000]
    assert traced.sample_times_us['frames']['scene'] == [1_005_000, 1_105_000, 1_205_000]


def test_inference_trace_matches_untraced_output_and_preserves_intermediates(tmp_path):
    class Pre:
        steps = [SimpleNamespace(output_anchor=torch.full((1, 6), 7.))]
        def __call__(self, batch):
            batch['observation.state'].add_(3)
            return batch
    class Policy:
        def predict_action_chunk(self, batch):
            return torch.arange(252, dtype=torch.float32).reshape(1, 42, 6)
    def post(raw):
        return raw.add_(7)  # Deliberately mutate the output, to test the snapshot.
    control = InferenceController.__new__(InferenceController)
    control.device = torch.device('cpu')
    control.policy_cfg = SimpleNamespace(use_amp=False)
    control.preprocessor, control.policy, control.postprocessor = Pre(), Policy(), post
    control._diagnostics = None
    baseline = control._predict({'observation.state': torch.ones(1, 8, 6)})
    trace = DiagnosticTrace(tmp_path, 'inference', {})
    control._diagnostics = trace
    actual = control._predict({'observation.state': torch.ones(1, 8, 6)}, diagnostic_context={'seq': 2, 't0_us': 123})
    trace.close()
    np.testing.assert_array_equal(actual, baseline)
    meta = json.loads((trace.path / 'chunk-0001.json').read_text())
    with np.load(trace.path / 'chunk-0001.npz', allow_pickle=False) as arrays:
        assert np.all(arrays[meta['input']['observation.state']['array']] == 1)
        assert np.all(arrays[meta['preprocessed']['observation.state']['array']] == 4)
        normalized = arrays[meta['normalized_prediction']['array']]
        decoded = arrays[meta['decoded_targets']['array']]
        np.testing.assert_array_equal(decoded, normalized + 7)


def test_follower_trace_reports_raw_range_step_and_ack_without_changing_send(make, clock, monkeypatch, tmp_path):
    monkeypatch.setattr(follower.time, 'monotonic_ns', lambda: clock.us * 1000, raising=False)
    arm = make(diagnostic_dir=str(tmp_path), max_step=2)
    send_chunk(arm, clock, 120)
    tick(arm, clock)
    trace = arm._diagnostics
    trace.close()
    assert arm.motor.goals == [{NAMES[0]: 2}]
    rows = [json.loads(line) for line in (trace.path / 'events.jsonl').read_text().splitlines()]
    received = next(row for row in rows if row['event'] == 'chunk_received')
    sent = next(row for row in rows if row['event'] == 'command_sent')
    assert received['chunk']['seq'] == 1 and received['refusal'] is None
    assert sent['incoming_target'][NAMES[0]] == 120
    assert sent['range_limited'][NAMES[0]] == 100
    assert sent['step_limited'][NAMES[0]] == sent['acknowledged'][NAMES[0]] == 2
    assert sent['selection']['contributors'][0]['seq'] == 1
    assert sent['selection']['contributors'][0]['position'] == 0


def test_follower_send_error_has_no_success_record(make, clock, monkeypatch, tmp_path):
    monkeypatch.setattr(follower.time, 'monotonic_ns', lambda: clock.us * 1000, raising=False)
    arm = make(diagnostic_dir=str(tmp_path))
    def fail(goal):
        raise OSError('simulated motor failure')
    arm.motor.send_action = fail
    send_chunk(arm, clock, 20)
    tick(arm, clock)
    trace = arm._diagnostics
    trace.close()
    rows = [json.loads(line) for line in (trace.path / 'events.jsonl').read_text().splitlines()]
    assert any(row['event'] == 'command_error' for row in rows)
    assert not any(row['event'] == 'command_sent' for row in rows)
