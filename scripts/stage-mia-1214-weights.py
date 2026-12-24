#!/usr/bin/env python3
"""Stage pinned regular files without HF caches, GPU access, or runtime changes.

Run with nice/ionice on a Spark. Workers share a bounded range queue. Rerun
the same command to resume .partial files. Receipts appear only after every file is
SHA256 verified. --verify performs an offline full verification (e.g. after
rsync); normal staging reuses unchanged per-file verification fingerprints.
"""
import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MIB = 1024 * 1024
RANGE_BYTES = 64 * MIB
SLOW_WINDOW = 5
MIN_RATE = 4 * MIB


def regular_path(path, directory=False):
    """Reject symlinks, including ancestors, before touching staging data."""
    for parent in reversed(path.parents):
        if parent.is_symlink():
            raise ValueError(f'symlink ancestor: {parent}')
    if path.is_symlink():
        raise ValueError(f'symlink: {path}')
    if path.exists():
        mode = path.stat().st_mode
        if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
            raise ValueError(f'not a regular {"directory" if directory else "file"}: {path}')


def load_manifest(path):
    manifest = json.loads(path.read_text())
    if manifest.get('version') != 1 or not re.fullmatch(r'[0-9a-f]{40}', manifest['revision']):
        raise ValueError('expected version 1 and an immutable revision')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', manifest['repo']) or not manifest['files']:
        raise ValueError('invalid repository or empty manifest')
    for name, entry in manifest['files'].items():
        p = PurePosixPath(name)
        if not p.parts or p.is_absolute() or '..' in p.parts or str(p) != name:
            raise ValueError(f'unsafe manifest path: {name}')
        if type(entry['size']) is not int or entry['size'] < 0 or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
            raise ValueError(f'invalid file pin: {name}')
    return manifest


def atomic_json(path, value):
    regular_path(path)
    temporary = path.with_name(path.name + '.tmp')
    regular_path(temporary)
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def fingerprint(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


class Budget:
    def __init__(self, root, seconds, reserve, rate, io_rate):
        self.root = root
        self.deadline = time.monotonic() + seconds
        self.reserve = reserve
        self.rate = rate
        self.io_rate = io_rate
        self.lock = threading.Lock()
        self.started = None
        self.received = 0

    def check(self):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('staging time budget exhausted; rerun to resume')
        if shutil.disk_usage(self.root).free < self.reserve:
            raise OSError('disk headroom exhausted; partial files retained')

    def throttle(self, started, count, rate):
        if rate:
            remaining = count / rate - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
        self.check()

    def account(self, count, started):
        # One aggregate cap and progress counter, independent of worker count.
        with self.lock:
            if self.started is None:
                self.started = self.reported = started
                self.last_bytes = 0
            self.received += count
            now = time.monotonic()
            if now - self.reported >= 15:
                print(json.dumps({'phase': 'transfer', 'bytes': self.received,
                                  'bytes_per_second': int((self.received - self.last_bytes) / (now - self.reported))}),
                      flush=True)
                self.reported, self.last_bytes = now, self.received
            total = self.received
        self.throttle(self.started, total, self.rate)


def digest_file(path, budget):
    digest = hashlib.sha256()
    started = time.monotonic()
    count = 0
    with path.open('rb') as stream:
        while chunk := stream.read(MIB):
            digest.update(chunk)
            count += len(chunk)
            budget.throttle(started, count, budget.io_rate)
    return digest


def _read_range(url, start, end, size, budget):
    """Fetch [start,end), retaining bytes across transient failures and slow links."""
    data = bytearray(end - start)
    view = memoryview(data)
    offset = start
    rotations = failures = 0
    while offset < end:
        budget.check()
        request = urllib.request.Request(url, headers={'Accept-Encoding': 'identity'})
        ranged = offset > 0 or end < size
        if ranged:
            request.add_header('Range', f'bytes={offset}-' + (str(end - 1) if end < size else ''))
        before = offset
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=12) as response:
                if ranged:
                    expected = f'bytes {offset}-{end - 1}/{size}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected:
                        raise ValueError('server did not honor resume range: ' + expected)
                elif response.status != 200:
                    raise ValueError(f'unexpected HTTP status {response.status}')
                length = response.headers.get('Content-Length')
                if length is not None and int(length) != end - offset:
                    raise ValueError('incorrect response length')
                window_at, window_start = time.monotonic(), offset
                while offset < end:
                    pos = offset - start
                    n = response.readinto(view[pos:pos + MIB])
                    if not n:
                        raise ConnectionError('short response')
                    offset += n
                    budget.account(n, started)
                    elapsed = time.monotonic() - window_at
                    if not budget.rate and elapsed >= SLOW_WINDOW and offset < end:
                        if rotations < 3 and offset - window_start < MIN_RATE * elapsed:
                            rotations += 1
                            print(json.dumps({'phase': 'slow-reconnect', 'offset': offset,
                                              'file': url.rsplit('/', 1)[-1]}), flush=True)
                            break
                        window_at, window_start = time.monotonic(), offset
                if offset == end and response.read(1):
                    raise ValueError('oversized response')
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead) as exc:
            budget.check()
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
            elif isinstance(exc, urllib.error.URLError) and not isinstance(exc.reason, (ConnectionError, TimeoutError)):
                raise
            failures += 1
            if failures > 5:
                raise
            delay = 2 ** (failures - 1)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                retry_after = exc.headers.get('Retry-After', '')
                delay = max(delay, int(retry_after) if retry_after.isdigit() else 30)
            print(json.dumps({'phase': 'retry', 'offset': offset, 'reason': type(exc).__name__,
                              'bytes_kept': offset - before, 'delay': delay}), flush=True)
            time.sleep(min(delay, max(0, budget.deadline - time.monotonic())))
    return data


class _Transfer:
    def __init__(self, url, path, pin, budget):
        self.url, self.path, self.pin = url, path, pin
        self.partial = path.with_name(path.name + '.partial')
        regular_path(self.partial)
        self.submitted = self.partial.stat().st_size if self.partial.exists() else 0
        if self.submitted > pin['size']:
            raise ValueError(f'oversized partial file: {self.partial}')
        self.digest = digest_file(self.partial, budget) if self.submitted else hashlib.sha256()
        self.queue = deque()
        print(json.dumps({'phase': 'fetch', 'file': path.name, 'size': pin['size'],
                          'resumed_bytes': self.submitted}), flush=True)

    def finish(self):
        if not self.partial.exists() and not self.pin['size']:
            self.partial.touch()
        if self.partial.stat().st_size != self.pin['size'] or self.digest.hexdigest() != self.pin['sha256']:
            raise ValueError(f'size/SHA256 mismatch: {self.partial}; retained for inspection')
        self.partial.replace(self.path)


def fetch_files(files, budget, workers):
    """Prefer separate shards, then divide the tail (notably the two Engram tables).

    Only the next contiguous range is appended, so interruption always leaves a
    resumable prefix. At most `workers` ranges are in flight or waiting in RAM.
    """
    todo = iter(files)
    active = []
    exhausted = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(active) < workers and not exhausted:
                item = next(todo, None)
                if item is None:
                    exhausted = True
                    break
                transfer = _Transfer(*item, budget)
                if transfer.submitted == transfer.pin['size']:
                    transfer.finish()
                    yield transfer.path
                else:
                    active.append(transfer)
            if not active:
                return
            for _ in range(workers - sum(len(t.queue) for t in active)):
                t = min((t for t in active if t.submitted < t.pin['size']),
                        key=lambda t: len(t.queue), default=None)
                if t is None:
                    break
                end = min(t.submitted + RANGE_BYTES, t.pin['size'])
                t.queue.append(pool.submit(_read_range, t.url, t.submitted, end, t.pin['size'], budget))
                t.submitted = end
            wait([t.queue[0] for t in active], return_when=FIRST_COMPLETED)
            for t in active.copy():
                if not t.queue[0].done():
                    continue
                data = t.queue.popleft().result()
                budget.check()
                with t.partial.open('ab') as stream:
                    stream.write(data)
                    if not t.queue and t.submitted == t.pin['size']:
                        stream.flush()
                        os.fsync(stream.fileno())
                t.digest.update(data)
                del data
                if not t.queue and t.submitted == t.pin['size']:
                    t.finish()
                    active.remove(t)
                    yield t.path


def stage(args):
    root = args.root.absolute()
    regular_path(root, directory=True)
    root.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.manifest)
    destination = root / args.kind
    regular_path(destination, directory=True)
    destination.mkdir(exist_ok=True)
    lock_path = root / 'weights.lock'
    regular_path(lock_path)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = root / f'{args.kind}.verified.json'
        state_path = root / f'{args.kind}.verification-state.json'
        regular_path(receipt_path)
        regular_path(state_path)
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        identity = {'repo': manifest['repo'], 'revision': manifest['revision']}
        if any(state.get(k) != v for k, v in identity.items()):
            state = {**identity, 'files': {}}
        remaining = 0
        for name, pin in manifest['files'].items():
            path = destination / name
            regular_path(path)
            partial = path.with_name(path.name + '.partial')
            regular_path(partial)
            if not path.exists():
                remaining += max(0, pin['size'] - (partial.stat().st_size if partial.exists() else 0))
        budget = Budget(root, args.max_seconds, int(args.reserve_gib * 1024**3),
                        int(args.rate_mib * MIB), int(args.verify_mib * MIB))
        free = shutil.disk_usage(root).free
        if free < remaining + budget.reserve:
            raise OSError(f'insufficient headroom: free={free}, remaining={remaining}, reserve={budget.reserve}')
        print(json.dumps({'phase': 'capacity-approved', 'kind': args.kind, 'free_bytes': free,
                          'remaining_bytes': remaining, 'reserve_bytes': budget.reserve,
                          'rate_bytes_per_second': budget.rate, 'verify': args.verify,
                          'workers': args.workers if not args.verify else 0}), flush=True)
        if args.capacity_only:
            return
        # Never leave an earlier completion claim while rechecking/replacing it.
        receipt_path.unlink(missing_ok=True)
        downloads = []

        def record(path):
            name = path.relative_to(destination).as_posix()
            pin = manifest['files'][name]
            state['files'][name] = {'pin': pin, 'stat': fingerprint(path)}
            atomic_json(state_path, state)
            print(json.dumps({'phase': 'verified-file', 'file': name, **pin}), flush=True)

        for name, pin in sorted(manifest['files'].items(), key=lambda item: (item[1]['size'], item[0])):
            budget.check()
            path = destination / name
            regular_path(path.parent, directory=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            cached = state['files'].get(name)
            if path.exists():
                if path.stat().st_size != pin['size']:
                    raise ValueError(f'existing file has wrong size: {path}; not overwritten')
                if not args.verify and cached == {'pin': pin, 'stat': fingerprint(path)}:
                    continue
                if digest_file(path, budget).hexdigest() != pin['sha256']:
                    raise ValueError(f'existing file has wrong SHA256: {path}; not overwritten')
            elif args.verify:
                raise FileNotFoundError(path)
            else:
                url = f'https://huggingface.co/{manifest["repo"]}/resolve/{manifest["revision"]}/{urllib.parse.quote(name)}'
                downloads.append((url, path, pin))
                continue
            record(path)
        for path in fetch_files(downloads, budget, args.workers):
            record(path)
        atomic_json(receipt_path, {'version': 1, **identity, 'complete': True, 'files': manifest['files']})
        print(json.dumps({'phase': 'complete', 'receipt': str(receipt_path)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--kind', choices=('model', 'engram-source'), required=True)
    parser.add_argument('--verify', action='store_true', help='offline full verification, never download')
    parser.add_argument('--capacity-only', action='store_true', help='check remaining bytes and reserve without transferring')
    parser.add_argument('--rate-mib', type=float, default=0, help='download MiB/s; zero means uncapped')
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=8)
    parser.add_argument('--verify-mib', type=float, default=64)
    parser.add_argument('--reserve-gib', type=float, default=384)
    parser.add_argument('--max-seconds', type=float, default=43200)
    args = parser.parse_args()
    if args.rate_mib < 0 or 0 < args.rate_mib < 1 / MIB:
        parser.error('download rate must be zero or at least one byte per second')
    if args.verify_mib < 1 / MIB or args.reserve_gib <= 0 or args.max_seconds <= 0:
        parser.error('verification rate, reserve, and time budget must be positive')
    os.nice(19)
    try:
        stage(args)
    except TimeoutError as error:
        print(str(error), file=sys.stderr)
        return 75
    return 0


if __name__ == '__main__':
    sys.exit(main())
