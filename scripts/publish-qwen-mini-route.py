#!/usr/bin/env python3
"""Publish only the ready mini alias on the existing legacy 4010 registry."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster.gateway import validate_registry

ALIAS = 'local-qwen3-4b-mini'
BASE_URL = 'http://127.0.0.1:18765/v1'
KEY_NAME = 'QWEN_MINI_TRANSPORT_KEY'
ROUTE = {
    'base_url': BASE_URL,
    'tokenizer_base_url': BASE_URL.removesuffix('/v1'),
    'health_url': BASE_URL.removesuffix('/v1') + '/health',
    'upstream_model': ALIAS,
    'upstream_key_env': KEY_NAME,
    'context_tokens': 32768,
    'max_output_tokens': 2048,
    'request_timeout_s': 3600,
    'tokenizer_timeout_s': 180,
    'capabilities': {'text': True, 'vision': False, 'tools': True, 'streaming': True},
}


def atomic(path, data, mode):
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def encode(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--backend-ready', action='store_true',
                        help='Explicit operator authorization after backend acceptance')
    args = parser.parse_args()
    if not args.backend_ready:
        parser.error('publication requires explicit --backend-ready authorization')
    directory = args.root / 'data/context-guard-routes'
    registry_path = directory / 'registry.json'
    credentials_path = directory / 'credentials.json'
    key = (directory / 'qwen-mini/key').read_text().strip()
    # The transport is loopback inside the guard namespace, not on the host.
    # Ask the already-running proxy container; never restart the guard.
    import subprocess
    probe = """import json, pathlib, urllib.request
base = 'http://127.0.0.1:18765'
key = pathlib.Path('/run/qwen-mini/key').read_text().strip()
with urllib.request.urlopen(base + '/health', timeout=5) as r:
    assert r.status == 200
request = urllib.request.Request(base + '/v1/models', headers={'Authorization': 'Bearer ' + key})
with urllib.request.urlopen(request, timeout=5) as r:
    models = json.load(r)['data']
assert any(m.get('id') == 'local-qwen3-4b-mini' and m.get('max_model_len') == 32768 for m in models)
print('backend model and health ready')
"""
    subprocess.run(['docker', 'exec', 'local-qwen-mini-transport', 'python', '-B', '-c', probe],
                   check=True, timeout=15)
    args.receipt.mkdir(parents=True, mode=0o700, exist_ok=False)
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = registry_path.read_bytes()
        previous = json.loads(prior)
        validate_registry(previous)
        if ALIAS in previous['routes']:
            raise RuntimeError('mini alias already exists; refusing replacement')
        credentials_prior = credentials_path.read_bytes() if credentials_path.exists() else None
        credentials = json.loads(credentials_prior) if credentials_prior is not None else {}
        if not isinstance(credentials, dict) or KEY_NAME in credentials:
            raise RuntimeError('transport credential already exists or store is invalid')
        updated = {**previous, 'routes': {**previous['routes'], ALIAS: ROUTE}}
        validate_registry(updated)
        if {k: v for k, v in updated['routes'].items() if k != ALIAS} != previous['routes']:
            raise RuntimeError('unrelated route changed')
        credentials[KEY_NAME] = {'base_url': BASE_URL, 'key': key}
        atomic(args.receipt / 'registry.before.json', prior, 0o600)
        if credentials_prior is not None:
            atomic(args.receipt / 'credentials.before.json', credentials_prior, 0o600)
        publication = {
            'registry': str(registry_path),
            'credentials_existed': credentials_prior is not None,
            'registry_before_sha256': hashlib.sha256(prior).hexdigest(),
            'semantic_diff': {'added': {ALIAS: ROUTE}, 'removed': {}, 'changed': {}},
        }
        atomic(args.receipt / 'publication.json', encode(publication), 0o600)
        # Credentials first: an unpublished route cannot be selected. Registry is
        # the final atomic commit, with all unrelated entries byte-semantically retained.
        atomic(credentials_path, encode(credentials), 0o600)
        atomic(registry_path, encode(updated), registry_path.stat().st_mode & 0o777)
    print(json.dumps({'published': ALIAS, 'base_url': BASE_URL, 'receipt': str(args.receipt)}))


if __name__ == '__main__':
    main()
