"""CPU-only AOT lifecycle with the real reservation store in a temp directory."""
import importlib.util
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster import node, tensorfold_assets as assets  # noqa: E402


GIB = 1024**3


@pytest.mark.parametrize('failure', ['transfer', 'checksum', 'disk-shrank', 'payload-grew', 'compiler',
                                     'interrupt', 'busy', 'adopt', 'foreign', 'success', 'low'])
def test_aot_handback(tmp_path, monkeypatch, failure):
    root = tmp_path / 'mia-1214'
    release = root / 'releases' / 'rev'
    release.mkdir(parents=True)
    (release / 'image.id').write_text('image')
    host = dict(hostname=socket.gethostname(), architecture=platform.machine(), cache=str(tmp_path / 'cache'))
    lease = dict(node=host, owner='mia-1214-aot-' + 'a' * 12, digest='a' * 64)
    plan = dict(digest='b' * 64,
                nodes={'e8f1': host, '66f1': dict(ssh='peer', hostname='peer')},
                recipe=dict(revision='model', image='image',
                            tensorfold=dict(source_revision='rev', overlay_sha256='overlay')))
    target = root / 'assets' / plan['digest']
    target.mkdir(parents=True)
    with (target / 'data').open('wb') as out:
        out.truncate(527 * 1024**2)
    monkeypatch.setattr(node, 'STATE', tmp_path / 'state')
    report = dict(gpu_containers=[], gpu_processes=[], memory_mib={'MemAvailable': 65536})
    monkeypatch.setattr(node, 'doctor', lambda _: report)
    if failure == 'adopt':
        node.main(dict(lease, action='reserve-workload'))
    before = node.reservation()
    free = [10 * GIB if failure == 'low' else 102 * GIB]
    compiled = []
    copied = []

    def output(*args):
        if args[0] == 'ssh':
            if args[-1] == 'hostname':
                return 'peer'
            assert str(root) in args[-1]
            return str(free[0])
        if args[0] == 'git':
            return 'rev' if args[-1] == 'HEAD' else ''
        assert args[0] == 'docker'
        return 'overlay' if 'Labels' in args[-2] else 'image'

    def generate(root, request, image):
        assert node.reservation()['digest'] == lease['digest']
        compiled.append(target)
        if failure == 'compiler':
            raise RuntimeError('compiler failed')
        if failure == 'interrupt':
            raise KeyboardInterrupt
        if failure == 'busy':
            report['gpu_containers'].append('live')
        if failure == 'foreign':
            node.atomic(node.STATE / 'gpu.json', dict(node.reservation(), digest='f' * 64))
        if failure == 'disk-shrank':
            free[0] = 10 * GIB
        if failure == 'payload-grew':
            with (target / 'kernels').open('wb') as out:
                out.truncate(93 * GIB)
        return target

    def run(*args, **kwargs):
        assert args[0] in ('ssh', 'rsync')
        if failure == 'checksum' and args[0] == 'ssh' and 'sha256sum' in args[-1]:
            raise RuntimeError('checksum failed')
        if args[0] == 'rsync':
            if failure == 'transfer':
                raise RuntimeError('transfer failed')
            copied.append(args[-2])

    monkeypatch.setattr(assets, 'run', run)
    monkeypatch.setattr(assets, 'output', output)
    monkeypatch.setattr(assets, 'rank_secret', lambda *args: None)
    monkeypatch.setattr(assets, 'verified', lambda *args: None)
    monkeypatch.setattr(assets, 'generate', generate)
    request = dict(plan=plan, phase='aot', lease=lease)
    mask = os.umask(0o077)
    try:
        if failure == 'success':
            assets.main(request, node)
            assert copied[-1].endswith('/ready.json')
        elif failure == 'interrupt':
            with pytest.raises(KeyboardInterrupt):
                assets.main(request, node)
        else:
            errors = {'low': 'storage headroom', 'disk-shrank': 'storage headroom',
                      'payload-grew': 'storage headroom', 'busy': 'active or pending',
                      'adopt': 'already exists', 'foreign': 'ownership mismatch'}
            with pytest.raises(RuntimeError, match=errors.get(failure, failure + ' failed')):
                assets.main(request, node)
    finally:
        os.umask(mask)
    if failure in ('low', 'adopt'):
        assert not compiled
    if failure not in ('success', 'busy', 'foreign'):
        assert not any(path.endswith('/ready.json') for path in copied)
    if failure == 'busy':
        assert node.reservation()['digest'] == lease['digest']
    elif failure == 'foreign':
        assert node.reservation()['digest'] == 'f' * 64
    else:
        assert node.reservation() == before


def test_full_rank_pack_retains_rebuild_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, 'output', lambda *args: '' if 'packed.json' in args[-1] else str(102 * GIB))
    with pytest.raises(RuntimeError, match='storage headroom'):
        assets.distribute(tmp_path, 'packed.json', ['ssh', 'peer'])


@pytest.mark.parametrize('status', [0, 17])
def test_launcher_reports_status_without_echoing_helper(tmp_path, monkeypatch, status):
    spec = importlib.util.spec_from_file_location('prepare_assets', ROOT / 'scripts/prepare-mia-1214-assets.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    host = dict(hostname=socket.gethostname(), cache=str(tmp_path / 'cache'))
    plan = dict(digest='b' * 64, recipe={'kind': 'tensorfold'}, nodes={'e8f1': host, '66f1': host})
    monkeypatch.setattr(launcher, 'load', lambda *args: ())
    monkeypatch.setattr(launcher, 'plan', lambda *args: plan)
    monkeypatch.setattr(launcher, 'settings', lambda *args: {})
    monkeypatch.setattr(launcher, 'remote', lambda *args: pytest.fail('controller must not own the AOT lease'))
    monkeypatch.setattr(sys, 'argv', ['prepare-assets', '--deployment', 'deployment.json', '--phase', 'aot'])
    requests = []

    def run(command, *, input, text):
        requests.append(json.loads(input))
        return subprocess.CompletedProcess(command, status)

    monkeypatch.setattr(launcher.subprocess, 'run', run)
    if status:
        with pytest.raises(SystemExit) as caught:
            launcher.main()
        assert str(caught.value) == 'asset helper exited with status 17'
    else:
        launcher.main()
    assert requests[0]['controller'] == launcher.NODE_SOURCE.read_text()
    assert requests[0]['lease']['owner'].startswith('mia-1214-aot-')
