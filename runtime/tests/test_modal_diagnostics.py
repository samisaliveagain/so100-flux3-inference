"""Exercise wrapper argument flow/downloads without importing/building a Modal app."""
import ast
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
from modal.volume import FileEntryType

SOURCE = Path(__file__).resolve().parents[1] / 'scripts/modal/inference_cloud.py'


def functions(**namespace):
    tree = ast.parse(SOURCE.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ('main', 'run_inference', 'download_diagnostics')]
    for node in nodes:
        node.decorator_list = []
    env = dict(Path=Path, os=os, **namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), env)
    return env


def test_modal_flags_are_forwarded_and_run_gets_unique_local_folder(tmp_path):
    calls = []
    downloads = []
    env = functions(HERE=tmp_path / 'scripts/modal')
    env['run_inference'] = SimpleNamespace(remote=lambda argv: calls.append(argv))
    env['download_diagnostics'] = lambda remote, local: downloads.append((remote, local)) or 0
    env['main'](repoch_model_id='model', repoch_model_version='step-010000',
                diagnostic_run='run-1', diagnostic_chunks=12, diagnostic_mib=512,
                policy_set='num_inference_steps=8 guidance_scale=4 guidance_scale_action=1 inference_seed=42')
    argv = calls[0]
    assert argv[argv.index('--diagnostic-chunks') + 1] == '12'
    assert argv[argv.index('--diagnostic-mib') + 1] == '512'
    assert argv[argv.index('--diagnostic-dir') + 1].startswith('/root/.cache/repoch/diagnostics/run-1-')
    assert argv.count('--policy-set') == 4
    assert downloads[0][0].startswith('diagnostics/run-1-')
    assert downloads[0][1].is_relative_to(tmp_path / 'training/inference-diagnostics')


def test_disabled_mode_has_no_diagnostic_flags_or_download(tmp_path):
    calls = []
    env = functions(HERE=tmp_path / 'scripts/modal')
    env['run_inference'] = SimpleNamespace(remote=lambda argv: calls.append(argv))
    env['download_diagnostics'] = lambda *args: pytest.fail('unexpected download')
    env['main'](repoch_model_id='model')
    assert not any('diagnostic' in arg for arg in calls[0])


def test_invalid_label_fails_before_remote_call(tmp_path):
    env = functions(HERE=tmp_path / 'scripts/modal')
    env['run_inference'] = SimpleNamespace(remote=lambda argv: pytest.fail('remote called'))
    with pytest.raises(ValueError):
        env['main'](repoch_model_id='model', diagnostic_run='../outside')


def test_volume_is_committed_on_subprocess_failure(monkeypatch):
    commits = []
    env = functions(model_cache=SimpleNamespace(commit=lambda: commits.append(True)))
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(2, 'fake-controller')
    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        env['run_inference'](['--diagnostic-dir', '/root/.cache/repoch/diagnostics/run'])
    assert commits


def test_download_is_scoped_and_skips_partial_files(tmp_path):
    files = {'diagnostics/run/inference/metadata.json': b'{}',
             'diagnostics/run/inference/chunk-0001.npz.tmp': b'incomplete'}
    volume = SimpleNamespace(
        iterdir=lambda path, recursive=True: [SimpleNamespace(path=name, size=len(data), type=FileEntryType.FILE)
                                             for name, data in files.items()],
        read_file=lambda name: iter([files[name]]))
    env = functions(model_cache=volume)
    assert env['download_diagnostics']('diagnostics/run', tmp_path) == 1
    assert (tmp_path / 'inference/metadata.json').read_bytes() == b'{}'
    assert not list(tmp_path.rglob('*.tmp'))


def test_download_rejects_path_escape(tmp_path):
    volume = SimpleNamespace(iterdir=lambda *args, **kwargs: [
        SimpleNamespace(path='diagnostics/run/../../outside', size=1, type=FileEntryType.FILE)],
        read_file=lambda name: iter([b'x']))
    env = functions(model_cache=volume)
    with pytest.raises(ValueError):
        env['download_diagnostics']('diagnostics/run', tmp_path)
    assert not (tmp_path.parent / 'outside').exists()


def test_download_rejects_corrupted_snapshot(tmp_path):
    files = {'diagnostics/run/inference/chunk-0001.npz': b'corrupted',
             'diagnostics/run/inference/chunk-0001.json': b'{"npz_sha256":"incorrect"}'}
    volume = SimpleNamespace(
        iterdir=lambda path, recursive=True: [SimpleNamespace(path=name, size=len(data), type=FileEntryType.FILE)
                                             for name, data in files.items()],
        read_file=lambda name: iter([files[name]]))
    env = functions(model_cache=volume)
    with pytest.raises(ValueError, match='hash mismatch'):
        env['download_diagnostics']('diagnostics/run', tmp_path)
