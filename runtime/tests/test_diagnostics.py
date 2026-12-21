"""Bounded sidecars, mutation isolation, and diagnostic-only failure handling."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from repoch_cookbook.diagnostics import DiagnosticTrace, small_file_manifest


def load_capture(trace):
    meta = json.loads((trace.path / 'chunk-0001.json').read_text())
    blob = trace.path / 'chunk-0001.npz'
    assert hashlib.sha256(blob.read_bytes()).hexdigest() == meta['npz_sha256']
    with np.load(blob, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    return meta, arrays


def test_snapshots_survive_in_place_pre_and_postprocessing(tmp_path):
    trace = DiagnosticTrace(tmp_path, 'test', {})
    capture = trace.begin({'seq': 3, 't0_us': 123})
    state = torch.ones(1, 8, 6)
    frame = np.ones((8, 2, 2, 3), dtype=np.uint8)
    capture.take('input', {'state': state, 'frame': frame})
    state.add_(9)
    frame[:] = 99
    raw = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
    capture.take('normalized_prediction', raw)
    raw.mul_(2)
    capture.take('decoded_targets', raw)
    trace.submit(capture)
    trace.close()
    meta, arrays = load_capture(trace)
    assert np.all(arrays[meta['input']['state']['array']] == 1)
    assert np.all(arrays[meta['input']['frame']['array']] == 1)
    original = arrays[meta['normalized_prediction']['array']]
    decoded = arrays[meta['decoded_targets']['array']]
    np.testing.assert_array_equal(decoded, original * 2)
    assert meta['context']['seq'] == 3
    assert meta['capture_wall_ms'] >= 0


def test_bfloat_snapshot_preserves_values_without_pickle(tmp_path):
    trace = DiagnosticTrace(tmp_path, 'test', {})
    capture = trace.begin({})
    tensor = torch.tensor([1.25, -2.5], dtype=torch.bfloat16)
    capture.take('raw', tensor)
    trace.submit(capture)
    trace.close()
    meta, arrays = load_capture(trace)
    assert meta['raw']['dtype'] == 'torch.bfloat16'
    np.testing.assert_array_equal(arrays[meta['raw']['array']], tensor.float().numpy())


def test_chunk_and_array_budgets_leave_explicit_incomplete_marker(tmp_path):
    trace = DiagnosticTrace(tmp_path, 'test', {}, max_chunks=1, max_array_mib=1)
    capture = trace.begin({})
    capture.take('too_large', np.zeros(2 * 1024**2, dtype=np.uint8))
    trace.submit(capture)
    assert trace.begin({}) is None
    trace.close()
    meta, arrays = load_capture(trace)
    assert meta['array_budget_exceeded'] is True
    assert meta['too_large']['missing'] == 'array budget exceeded'
    assert not arrays
    assert trace.stats['array_bytes_reserved'] <= 1024**2


def test_event_budget_and_nonfinite_refusals_are_recorded(tmp_path):
    trace = DiagnosticTrace(tmp_path, 'test', {}, max_events=1)
    trace.event('refused', target={'joint': float('nan')})
    trace.event('over_budget')
    trace.close()
    rows = [json.loads(line) for line in (trace.path / 'events.jsonl').read_text().splitlines()]
    assert len(rows) == 1 and rows[0]['target']['joint'] == 'nan'
    assert json.loads((trace.path / 'summary.json').read_text())['dropped'] == 1


def test_disk_failure_is_visible_and_close_still_finishes(tmp_path, monkeypatch):
    trace = DiagnosticTrace(tmp_path, 'test', {})
    capture = trace.begin({})
    capture.take('raw', np.ones(3))
    def fail(*args, **kwargs):
        raise OSError('simulated full disk')
    monkeypatch.setattr(np, 'savez', fail)
    trace.submit(capture)
    trace.close()
    assert trace.stats['write_errors'] == 1
    assert trace.stats['chunks_saved'] == 0
    assert (trace.path / 'summary.json').exists()


def test_large_weight_files_are_not_hashed(tmp_path):
    (tmp_path / 'config.json').write_text('{}')
    (tmp_path / 'weights.safetensors').write_bytes(b'x' * 100)
    result = small_file_manifest(tmp_path, max_bytes=10)
    assert result['config.json']['sha256'] is not None
    assert result['weights.safetensors']['sha256'] is None


@pytest.mark.parametrize('chunks,mib', [(0, 1), (65, 1), (1, 0), (1, 2049)])
def test_invalid_budgets_fail_before_writing(tmp_path, chunks, mib):
    with pytest.raises(ValueError):
        DiagnosticTrace(tmp_path, 'test', {}, max_chunks=chunks, max_array_mib=mib)
    assert not list(tmp_path.iterdir())
