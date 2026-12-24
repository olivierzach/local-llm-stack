#!/usr/bin/env python3
"""Stage Mia 1214 packs and kernel assets. Only --phase aot may use a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster.cli import remote  # noqa: E402
from spark_cluster.config import load, plan, require  # noqa: E402
from spark_cluster.tensorfold import settings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deployment', type=Path, required=True)
    parser.add_argument('--recipe-file', type=Path)
    parser.add_argument('--phase', choices=('identity', 'cpu', 'aot', 'release-aot'), required=True)
    parser.add_argument('--after-staging', action='store_true',
                        help='CPU only: wait for running weight and engine jobs to release their locks')
    args = parser.parse_args()
    if args.after_staging and args.phase != 'cpu':
        parser.error('--after-staging cannot queue GPU operations')
    p = plan(*load(ROOT, ROOT / 'cluster/inventory.json', args.deployment, args.recipe_file))
    require(p['recipe']['kind'] == 'tensorfold', 'expected Mia 1214 deployment')
    # The original two external tables live only on the larger staging host.
    source, peer = p['nodes']['e8f1'], p['nodes']['66f1']
    require(Path(source['cache']).parent == Path(peer['cache']).parent, 'staging roots differ')
    digest = hashlib.sha256(('mia-1214-aot:' + p['digest']).encode()).hexdigest()
    lease = dict(node=source, owner='mia-1214-aot-' + digest[:12], digest=digest, min_available_mib=16384)
    if args.phase == 'release-aot':
        print(remote(source, dict(lease, action='release-workload')))
        return
    helper = (ROOT / 'tools/spark_cluster/tensorfold_assets.py').read_text()
    command = ['nice', '-n', '15', 'ionice', '-c', '3', 'python3', '-c', helper]
    if args.after_staging:
        root = Path(source['cache']).parent / 'mia-1214'
        for name in (f"releases/{p['recipe']['tensorfold']['source_revision']}/engine.lock", 'weights-pipeline.lock'):
            command = ['flock', '-w', '66000', str(root / name), *command]
    if socket.gethostname() != source['hostname']:
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ServerAliveInterval=30',
                   source['ssh'], shlex.join(command)]
    request = dict(phase=args.phase, plan=p, settings=settings(p['recipe']), lease=lease)
    if args.phase == 'aot':
        result = remote(source, dict(lease, action='reserve-workload'))
        require(not result['existing'], 'AOT lease already exists; inspect the previous attempt first')
    # A lost SSH reply does not prove compilation stopped. Leave the lease for
    # explicit recovery on failure rather than admitting a competing project.
    subprocess.run(command, input=json.dumps(request), text=True, check=True)
    if args.phase == 'aot':
        print(remote(source, dict(lease, action='release-workload')))


if __name__ == '__main__':
    main()
