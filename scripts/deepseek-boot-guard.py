#!/usr/bin/env python3
"""One coordinated TensorFold recovery after either Spark reboots; never a keepalive."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shlex
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'data/cluster/image152-ahQNbTlW/start-e8f1/plan.json'
STATE = Path.home() / '.local/state/deepseek-boot-guard'
LABEL = 'local.llm-stack.deepseek-boot-guard'
OWNER = 'deepseek-tp2-mia-1214-e8f1-7104a17fbb8e'
DIGEST = '7104a17fbb8e24cd4fd848ce4e8694c28989c4c4c772ea7a7774b30bb83c1882'
IMAGE = 'sha256:6cb828a966a0305d3d31ad678bd456bb7213fc1a59cdf7a9a5fbd4192553bc8c'
RUNTIME = 'c714bfafceb82ffa6ec041ccb014b069ef8457b91aa62be91477fdb50acd46ae'
PLAN_SHA = '3da53c7d2a850f1853496ac13fbc35047e407d9afb03442b0de526dbb9c02db7'
NODE_SHA = '3506ea3245356cf07b6615b562ec29ac222fe8c09e876f5d134343f3f663d651'
PROBE_SHA = 'fac4c7d92210cdcf7d406fa1a9f1aae010e5c49645cb59788b65a22a519fd9d2'
HELPER_SHA = '0ca5e0db502d2e28a59b18e63c6dbe21aa8eddd49de3bf5208506fa6ae4f57a8'
KEY = Path.home() / '.openclaw/secrets/spark-litellm.key'
ROLES = {'66f1': {'worker'}, 'e8f1': {'vision', 'worker'}}
STABLE_SECONDS = 45
COOLDOWN_SECONDS = 3600

REMOTE = '''
import json, sys, types
payload = json.load(sys.stdin)
node = types.ModuleType('spark_node')
exec(compile(payload.pop('source'), 'node.py', 'exec'), node.__dict__)
ns = {}
exec(compile(payload.pop('helper'), 'deepseek_recovery_node.py', 'exec'), ns)
print(json.dumps(ns['run'](node, payload)))
'''


class GateError(RuntimeError):
    pass


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextlib.contextmanager
def locked():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / 'mutex').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GateError('coordinator-busy') from None
        yield


def verified(path, digest):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise GateError('archived-input-sha-mismatch')
    return content


class Cluster:
    def __init__(self):
        # Pin the entire accepted plan, including rendered commands, sidecar,
        # mounts and host mapping. Never select the latest recipe by name.
        self.plan = json.loads(verified(PLAN, PLAN_SHA))
        self.source = verified(ROOT / 'tools/spark_cluster/node.py', NODE_SHA).decode()
        self.probe = verified(ROOT / 'scripts/probe-spark-gateway.py', PROBE_SHA).decode()
        self.helper = verified(Path(__file__).with_name('deepseek_recovery_node.py'), HELPER_SHA).decode()
        if self.plan['owner'] != OWNER or self.plan['digest'] != DIGEST:
            raise GateError('wrong-deployment')

    def call(self, host, operation, **extra):
        p = self.plan
        peer = next(k for k in p['nodes'] if k != host)
        request = {key: p[key] for key in ('owner', 'digest', 'recipe', 'deployment', 'endpoint')}
        request.update(node=p['nodes'][host], compose=p['compose'][host], image_id=IMAGE,
                       peer=[rail['ip'] for rail in p['nodes'][peer]['fabric']])
        command = ['/usr/bin/ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'ConnectTimeout=6', '-o', 'ServerAliveInterval=5',
                   '-o', 'ServerAliveCountMax=2', request['node']['ssh'], shlex.join(['python3', '-c', REMOTE])]
        payload = dict(source=self.source, helper=self.helper, request=request, operation=operation, **extra)
        try:
            result = subprocess.run(command, input=json.dumps(payload), text=True, capture_output=True,
                                    check=True, timeout=480 if operation == 'start' else 40)
            return json.loads(result.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            raise GateError(host + '-' + operation + '-failed') from None

    def observe(self):
        return {node: self.call(node, 'observe') for node in ROLES}

    def accept(self, receipt):
        # Same authenticated Context Guard and strict deployment as OMP and Fam-Chat.
        output = receipt / 'acceptance.json'
        command = [sys.executable, '-c', self.probe, '--base-url', 'http://10.10.10.2:4010/v1',
                   '--key-file', str(KEY), '--model', self.plan['endpoint']['alias'],
                   '--expected-deployment', DIGEST, '--output', str(output)]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=180)
            result = json.loads(output.read_text())
            passed = {c['check'] for c in result['checks'] if c['passed']}
            if result['deployment_digests'] != [DIGEST] or passed != {
                    'text', 'stream-text', 'automatic-tool-call', 'stream-tool-call', 'tool-result-continuation'}:
                raise ValueError
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            raise GateError('context-guard-acceptance-failed') from None


def epochs(observation):
    return {node: report['boot_id'] for node, report in observation.items()}


def leases(observation):
    return {node: report['reservation'] for node, report in observation.items()}


def exact(reports):
    if reports.keys() != ROLES.keys():
        return False
    for host, report in reports.items():
        lease, ranks = report['reservation'], report['ranks']
        if (not lease or lease.get('owner') != OWNER or lease.get('digest') != DIGEST
                or lease.get('runtime_identity') != RUNTIME or lease.get('phase') != 'started'
                or ranks.keys() != ROLES[host] or len(lease['container_ids']) != len(ranks)
                or set(lease['container_ids']) != {c['id'] for c in ranks.values()}):
            return False
    return True


def healthy(reports):
    return exact(reports) and all(c['state'] == 'running' and c['health'] == 'healthy'
                                  for r in reports.values() for c in r['ranks'].values())


def publish(state, status, reason):
    report = dict(checked_at=time.time(), status=status, reason=reason, armed=state.get('armed', False))
    path = STATE / 'status.json'
    try:
        previous = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        previous = {}
    atomic(path, report)
    if status in ('blocked', 'recovered') and (previous.get('status'), previous.get('reason')) != (status, reason):
        message = 'DeepSeek 1214 ' + status + ': ' + reason
        subprocess.run(['/usr/bin/logger', '-t', LABEL, message], check=False)
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(['/usr/bin/osascript', '-e', 'on run argv', '-e',
                            'display notification (item 1 of argv) with title "Spark recovery"',
                            '-e', 'end run', message], capture_output=True, timeout=5)
    print(json.dumps(report, sort_keys=True))


def save(state):
    atomic(STATE / 'state.json', state)


def qualify(cluster, observation, receipt):
    cluster.accept(receipt)
    final = cluster.observe()
    if final != observation or not healthy(final):
        raise GateError('identity-changed-during-acceptance')


def recover(cluster, state, observation, gids):
    # No second start after lost SSH replies, controller death or another reboot.
    attempt = dict(epochs=epochs(observation), phase='fenced', started_at=time.time())
    state['attempt'] = attempt
    state.pop('pending', None)
    save(state)
    receipt = STATE / 'attempts' / str(time.time_ns())
    atomic(receipt / 'plan.json', cluster.plan)
    atomic(receipt / 'before.json', observation)
    atomic(receipt / 'gids.json', gids)
    publish(state, 'attempting', 'one-fenced-attempt')
    if cluster.observe() != observation:
        raise GateError('peer-changed-before-start')
    expected = {}
    for host in cluster.plan['deployment']['nodes']:
        expected[host] = cluster.call(host, 'start', expected=observation[host], gid=gids[host])
        atomic(receipt / 'reservations.json', expected)
    deadline = time.monotonic() + 3600
    while True:
        current = cluster.observe()
        if epochs(current) != attempt['epochs'] or leases(current) != expected or not exact(current):
            raise GateError('identity-changed-during-attempt')
        if healthy(current):
            qualify(cluster, current, receipt)
            attempt.update(phase='accepted', finished_at=time.time())
            state.update(baseline=epochs(current), leases=expected, last_attempt=attempt, attempt=None)
            save(state)
            publish(state, 'recovered', 'context-guard-text-stream-and-tools-accepted')
            return
        if time.monotonic() >= deadline or any(c['state'] != 'running' for r in current.values() for c in r['ranks'].values()):
            raise GateError('startup-failed-no-retry')
        time.sleep(10)


def check(state, cluster, arm=False):
    if not arm and not state['armed']:
        return publish(state, 'paused', 'operator-pause-persists-across-reboots')
    if not arm and state.get('attempt') is not None:
        return publish(state, 'blocked', 'attempt-fenced-manual-review-required')
    reports = cluster.observe()
    if arm:
        if not healthy(reports):
            raise GateError('arm-requires-exact-healthy-model')
        for host in ROLES:
            cluster.call(host, 'audit', expected=reports[host])
        qualify(cluster, reports, STATE / 'armed')
        state.clear()
        state.update(version=2, armed=True, baseline=epochs(reports), leases=leases(reports), attempt=None)
        save(state)
        return publish(state, 'healthy', 'armed-after-context-guard-acceptance')
    if not exact(reports) or leases(reports) != state.get('leases'):
        raise GateError('reservation-or-worker-changed-rearm-required')
    if epochs(reports) == state['baseline']:
        if healthy(reports):
            return publish(state, 'healthy', 'healthy-model-untouched')
        if any(r['ranks']['worker']['state'] != 'running' for r in reports.values()):
            # A manual stop or a same-boot crash cannot become a restart ticket
            # just because a Spark is subsequently power-cycled.
            state['armed'] = False
            save(state)
        return publish(state, 'blocked', 'same-boot-no-restart')
    if time.time() - state.get('last_attempt', {}).get('finished_at', 0) < COOLDOWN_SECONDS:
        state['armed'] = False
        save(state)
        return publish(state, 'blocked', 'repeated-reboot-rearm-required')
    for report in reports.values():
        worker = report['ranks']['worker']
        if worker['state'] != 'exited' or not worker['exit_code'] or worker['oom']:
            raise GateError('workers-not-both-failed-no-takeover')
    gids = {host: cluster.call(host, 'admit', expected=r) for host, r in reports.items()}
    pending = state.get('pending', {})
    now = time.time()
    if (pending.get('reports') != reports or pending.get('gids') != gids or
            not 0 <= now - pending['since'] <= 180):
        state['pending'] = dict(reports=reports, gids=gids, since=now)
        save(state)
    if now - state['pending']['since'] < STABLE_SECONDS:
        return publish(state, 'attempting', 'waiting-for-stable-epochs-and-fabric')
    recover(cluster, state, reports, gids)


def install():
    Cluster()
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = Path.home() / 'Library/LaunchAgents' / (LABEL + '.plist')
    definition = dict(Label=LABEL, ProgramArguments=[sys.executable, str(Path(__file__).resolve()), 'check'],
                      RunAtLoad=True, StartInterval=60, KeepAlive=False, ProcessType='Background',
                      WorkingDirectory=str(ROOT), StandardOutPath=str(STATE / 'launchd.stdout.log'),
                      StandardErrorPath=str(STATE / 'launchd.stderr.log'), Umask=0o077)
    if path.exists():
        if plistlib.loads(path.read_bytes()) != definition:
            raise GateError('existing-launchagent-differs-no-overwrite')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            plistlib.dump(definition, stream)
    domain = 'gui/' + str(os.getuid())
    present = subprocess.run(['/bin/launchctl', 'print', domain + '/' + LABEL], capture_output=True)
    if present.returncode:
        subprocess.run(['/bin/launchctl', 'bootstrap', domain, str(path)], check=True, capture_output=True)
    print(json.dumps({'installed': True, 'label': LABEL, 'requires_mini_gui_login': True}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('install', 'status', 'arm', 'pause', 'check'))
    action = parser.parse_args(argv).action
    os.umask(0o077)
    if action == 'install':
        install()
        return 0
    with locked():
        path = STATE / 'state.json'
        state = json.loads(path.read_text()) if path.exists() else {'version': 2, 'armed': False}
        if (state.get('version') not in (1, 2) or type(state.get('armed')) is not bool
                or (state.get('attempt') is not None and not isinstance(state['attempt'], dict))):
            raise GateError('invalid-state-preserve-for-review')
        if action == 'status':
            print(json.dumps(state, sort_keys=True))
            return 0
        if action == 'pause':
            state['armed'] = False
            state.pop('pending', None)
            save(state)
            publish(state, 'paused', 'operator-pause-persists-across-reboots')
            return 0
        try:
            if action == 'check' and state['armed'] and (state['version'] != 2 or state['baseline'].keys() != ROLES.keys()):
                raise GateError('new-1214-baseline-required')
            check(state, Cluster() if state['armed'] or action == 'arm' else None, arm=action == 'arm')
        except Exception as exc:
            if state.pop('pending', None) is not None:
                save(state)
            reason = str(exc) if isinstance(exc, GateError) else 'inspection-or-state-error'
            publish(state, 'blocked', reason)
            return 1
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        reason = str(exc) if isinstance(exc, GateError) else 'configuration-or-state-error'
        if reason != 'coordinator-busy':
            publish({}, 'blocked', reason)
        print(json.dumps({'status': 'blocked', 'reason': reason}), file=sys.stderr)
        raise SystemExit(1)
