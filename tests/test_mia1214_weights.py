import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mia1214_weights', ROOT / 'scripts/stage-mia-1214-weights.py')
weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(weights)
BODY = b'pinned checkpoint bytes'
PIN = {'size': len(BODY), 'sha256': hashlib.sha256(BODY).hexdigest()}


@pytest.fixture
def server():
    requests = []
    barrier = threading.Barrier(8, timeout=5)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested = self.headers.get('Range')
            requests.append(requested)
            if self.path == '/parallel':
                barrier.wait()
            if self.path == '/busy' and len(requests) == 1:
                self.send_error(503)
                return
            if self.path == '/ignore':
                requested = None
            first, last = requested.removeprefix('bytes=').split('-') if requested else ('0', '')
            offset = int(first)
            end = int(last) + 1 if last else len(BODY)
            self.send_response(206 if requested else 200)
            if requested:
                total = len(BODY) + int(self.path == '/wrong-total')
                self.send_header('Content-Range', f'bytes {offset}-{end-1}/{total}')
            self.send_header('Content-Length', str(end - offset))
            self.end_headers()
            if self.path == '/disconnect' and offset == 0:
                end = 7
            self.wfile.write(BODY[offset:end])

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 16

    httpd = Server(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': .01})
    thread.start()
    try:
        yield f'http://127.0.0.1:{httpd.server_port}', requests
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()


def budget(root):
    return weights.Budget(root, 10, 1, 1024**3, 1024**3)


@pytest.mark.parametrize('rate', [0, 1024**3])
def test_resumed_download_verifies_full_file(tmp_path, server, rate):
    url, requests = server
    partial = tmp_path / 'model.partial'
    partial.write_bytes(BODY[:7])
    files = [(url + '/range', tmp_path / 'model', PIN)]
    assert list(weights.fetch_files(files, weights.Budget(tmp_path, 10, 1, rate, 1024**3), 8)) == [tmp_path / 'model']
    assert (tmp_path / 'model').read_bytes() == BODY
    assert requests == ['bytes=7-']
    assert not partial.exists()


def test_uncapped_download_keeps_disk_and_time_guards(tmp_path):
    limit = weights.Budget(tmp_path, 10, 2**63, 0, 1024**3)
    with pytest.raises(OSError, match='disk headroom'):
        limit.throttle(0, 1024, limit.rate)
    expired = weights.Budget(tmp_path, -1, 1, 0, 1024**3)
    with pytest.raises(TimeoutError, match='time budget'):
        expired.throttle(0, 1024, expired.rate)


@pytest.mark.parametrize('shards', [2, 8])
def test_eight_connections_keep_shards_and_ranges_in_order(tmp_path, server, monkeypatch, shards):
    url, requests = server
    monkeypatch.setattr(weights, 'RANGE_BYTES', 6 if shards == 2 else len(BODY))
    files = [(url + '/parallel', tmp_path / str(n), PIN) for n in range(shards)]
    finished = list(weights.fetch_files(files, budget(tmp_path), 8))
    assert set(finished) == {path for _, path, _ in files}
    assert all(path.read_bytes() == BODY for path in finished)
    assert len(requests) == 8
    if shards == 2:
        assert sorted(requests) == sorted(['bytes=0-5', 'bytes=6-11', 'bytes=12-17', 'bytes=18-'] * 2)


@pytest.mark.parametrize(('path', 'expected'), [
    ('disconnect', [None, 'bytes=7-']),
    ('busy', [None, None]),
])
def test_transient_failure_does_not_duplicate_bytes(tmp_path, server, monkeypatch, path, expected):
    url, requests = server
    delays = []
    monkeypatch.setattr(weights.time, 'sleep', delays.append)
    target = tmp_path / 'model'
    assert list(weights.fetch_files([(url + '/' + path, target, PIN)], budget(tmp_path), 1)) == [target]
    assert requests == expected and delays == [1]
    assert target.read_bytes() == BODY


def test_slow_link_rotates_from_exact_offset_and_bounds_reconnects(tmp_path, server, monkeypatch):
    url, requests = server
    monkeypatch.setattr(weights, 'MIB', 4)
    monkeypatch.setattr(weights, 'SLOW_WINDOW', 0)
    monkeypatch.setattr(weights, 'MIN_RATE', 2**60)
    target = tmp_path / 'model'
    limit = weights.Budget(tmp_path, 10, 1, 0, 1024**3)
    assert list(weights.fetch_files([(url + '/range', target, PIN)], limit, 1)) == [target]
    assert target.read_bytes() == BODY
    assert requests == [None, 'bytes=4-', 'bytes=8-', 'bytes=12-']


@pytest.mark.parametrize('endpoint', ['ignore', 'wrong-total'])
def test_ignored_range_does_not_append_or_publish(tmp_path, server, endpoint):
    url, _ = server
    partial = tmp_path / 'model.partial'
    partial.write_bytes(BODY[:7])
    with pytest.raises(ValueError, match='resume range'):
        list(weights.fetch_files([(url + '/' + endpoint, tmp_path / 'model', PIN)], budget(tmp_path), 8))
    assert partial.read_bytes() == BODY[:7]
    assert not (tmp_path / 'model').exists()


def test_corrupt_partial_cannot_become_verified_file(tmp_path, server):
    url, _ = server
    (tmp_path / 'model.partial').write_bytes(b'INVALID')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        list(weights.fetch_files([(url + '/range', tmp_path / 'model', PIN)], budget(tmp_path), 8))
    assert not (tmp_path / 'model').exists()


def staged_fixture(tmp_path):
    root = tmp_path / 'stage'
    (root / 'model').mkdir(parents=True)
    (root / 'model' / 'weights.bin').write_bytes(BODY)
    manifest = {'version': 1, 'repo': 'test/model', 'revision': 'a' * 40,
                'files': {'weights.bin': PIN}}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    args = argparse.Namespace(root=root, manifest=path, kind='model', verify=True, capacity_only=False,
                              max_seconds=10, reserve_gib=1 / 1024**3,
                              rate_mib=1024, verify_mib=1024, workers=8)
    return root, args, manifest


def test_offline_receipt_requires_valid_bytes_and_removes_stale_claim(tmp_path):
    root, args, manifest = staged_fixture(tmp_path)
    weights.stage(args)
    receipt = root / 'model.verified.json'
    assert json.loads(receipt.read_text())['files'] == manifest['files']
    (root / 'model' / 'weights.bin').write_bytes(b'x' * len(BODY))
    with pytest.raises(ValueError, match='wrong SHA256'):
        weights.stage(args)
    assert not receipt.exists()


def test_external_symlink_is_rejected_without_modifying_target(tmp_path):
    root, args, _ = staged_fixture(tmp_path)
    target = tmp_path / 'external'
    target.write_bytes(BODY)
    staged = root / 'model' / 'weights.bin'
    staged.unlink()
    staged.symlink_to(target)
    with pytest.raises(ValueError, match='symlink'):
        weights.stage(args)
    assert target.read_bytes() == BODY
    assert not (root / 'model.verified.json').exists()
