"""Transported with the pinned spark_cluster.node; never run as a service."""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import uuid


def epoch():
    return str(uuid.UUID(Path('/proc/sys/kernel/random/boot_id').read_text().strip()))


def speech_idle(node, host):
    unit = node.run(['systemctl', '--user', 'show', 'fam-chat-tts.service',
                     '-p', 'ActiveState', '-p', 'SubState'])
    state = dict(line.split('=', 1) for line in unit.splitlines())
    if state == {'ActiveState': 'inactive', 'SubState': 'dead'}:
        return True
    # 66f1 also runs a cold gateway. Do not start or unload speech, or trust
    # systemd alone to tell us whether a model is loading or speaking.
    if host != 'spark-66f1' or state != {'ActiveState': 'active', 'SubState': 'running'}:
        return False
    token = (Path.home() / 'tts-service/token').read_text().strip()
    request = urllib.request.Request('http://10.10.10.2:8880/health',
                                      headers={'Authorization': 'Bearer ' + token})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=4) as response:
        report = json.load(response)
    return report['busy'] is False and report['loaded_tier'] is None


def inspect(node, request):
    services = request['compose']['services']
    saved = node.owned(request)
    if saved['phase'] != 'started' or len(saved['container_ids']) != len(services):
        raise RuntimeError('unexpected reservation')
    items = [c for c in node.containers() if c['Id'] in saved['container_ids'] or
             (c['Config'].get('Labels') or {}).get('io.spark.owner') == request['owner']]
    if len(items) != len(services) or {c['Id'] for c in items} != set(saved['container_ids']):
        raise RuntimeError('ownership changed')
    ranks = {}
    for c in items:
        labels = c['Config']['Labels']
        role = labels['com.docker.compose.service']
        spec = services[role]
        if (role in ranks or any(labels.get(k) != v for k, v in spec['labels'].items())
                or c['Name'] != '/' + spec['container_name'] or c['Config']['Image'] != spec['image']
                or c['Image'] != request['image_id'] or c['HostConfig']['RestartPolicy']['Name'] != 'no'):
            raise RuntimeError('container identity mismatch')
        if role == 'worker' and 'NCCL_IB_GID_INDEX=' + str(saved['gid_index']) not in c['Config']['Env']:
            raise RuntimeError('worker binding mismatch')
        s = c['State']
        ranks[role] = dict(id=c['Id'], state=s['Status'], health=s.get('Health', {}).get('Status'),
                           exit_code=s['ExitCode'], oom=s['OOMKilled'], started=s['StartedAt'])
    return dict(boot_id=epoch(), reservation=saved, ranks=ranks)


def runtime(node, request, record):
    folder = node.STATE / request['owner']
    if json.loads((folder / 'compose.json').read_text()) != request['compose']:
        raise RuntimeError('compose drift')
    if node.verify_tensorfold(request) != record['reservation']['runtime_identity']:
        raise RuntimeError('runtime drift')
    node.verify_rdma_devices(request)
    for rail, peer in zip(request['node']['fabric'], request['peer'], strict=True):
        node.run(['ping', '-I', rail['interface'], '-c', '1', '-W', '2', peer], timeout=5)
    return node._tensorfold_gid(request['node']['fabric'])


def admission(node, request, record):
    worker = record['ranks']['worker']
    vision = record['ranks'].get('vision')
    if worker['state'] != 'exited' or worker['oom'] or not worker['exit_code']:
        raise RuntimeError('not a failed worker')
    if vision and (vision['oom'] or not (vision['state'] == 'exited' or
                                        (vision['state'] == 'running' and vision['health'] == 'healthy'))):
        raise RuntimeError('ambiguous sidecar')
    if not speech_idle(node, request['node']['hostname']):
        raise RuntimeError('speech not idle')
    gid = runtime(node, request, record)
    report = node.preflight(request)
    checks = {item['check']: item for item in report['checks']}
    # Normal new-deployment admission requires an empty slot. Here we keep
    # the exact reservation and may have a surviving idle vision listener.
    allowed = {'reservation'}
    if vision and vision['state'] == 'running':
        allowed.update(('vision-port', 'gpu-idle'))
        gpu = checks['gpu-idle']['details']
        if gpu['processes'] or [c['id'] for c in gpu['containers']] != [vision['id']]:
            raise RuntimeError('GPU in use')
    if (checks['reservation']['details'] != record['reservation'] or
            any(not v['passed'] for k, v in checks.items() if k not in allowed) or
            checks['tensorfold-gid']['details'] != gid):
        raise RuntimeError('admission failed')
    return gid


def rebind(node, request, record, gid):
    """Docker cannot change an exited container's env. Replace only that ID."""
    saved = record['reservation'].copy()
    old = record['ranks']['worker']['id']
    folder = node.STATE / request['owner']
    logs = folder / 'logs'
    logs.mkdir(mode=0o700, exist_ok=True)
    with (logs / (old + '.log')).open('xb') as stream:
        subprocess.run(['docker', 'logs', '--tail', '500', old], stdout=stream,
                       stderr=subprocess.STDOUT, timeout=30, check=True)
        os.fsync(stream.fileno())
    binding = folder / 'roce.json'
    node.atomic(binding, {'services': {'worker': {'environment': {'NCCL_IB_GID_INDEX': str(gid)}}}})
    base = ['docker', 'compose', '-f', str(folder / 'compose.json'), '-f', str(binding)]
    node.run(base + ['config', '--quiet'])
    if inspect(node, request) != record:
        raise RuntimeError('stale worker changed')
    # No force, no volumes: Docker refuses a concurrent start. Never release
    # gpu.json, replace a sibling, pull an image, or stop a running container.
    node.run(['docker', 'rm', old])
    node.run(base + ['create', '--pull', 'never', '--no-recreate', 'worker'], timeout=120)
    spec = request['compose']['services']['worker']
    new = json.loads(node.run(['docker', 'inspect', spec['container_name']]))[0]
    if (new['State']['Status'] != 'created' or new['Image'] != request['image_id'] or
            any(new['Config']['Labels'].get(k) != v for k, v in spec['labels'].items())):
        raise RuntimeError('replacement mismatch')
    saved['container_ids'] = [new['Id'] if c == old else c for c in saved['container_ids']]
    saved['gid_index'] = gid
    node.atomic(node.STATE / 'gpu.json', saved)
    return inspect(node, request)


def run(node, payload):
    os.umask(0o077)
    request = payload['request']
    action = payload['operation']
    node.verify_host(request['node'])
    with node.locked():
        current = inspect(node, request)
        if action == 'observe':
            return current
        if current != payload['expected']:
            raise RuntimeError('observed peer changed')
        if action == 'audit':
            if runtime(node, request, current) != current['reservation']['gid_index']:
                raise RuntimeError('unqualified current GID')
            return {'speech_idle': speech_idle(node, request['node']['hostname'])}
        gid = admission(node, request, current)
        if action == 'admit':
            return gid
        if action != 'start' or gid != payload['gid']:
            raise RuntimeError('binding changed')
        if current['reservation']['gid_index'] != gid:
            current = rebind(node, request, current, gid)
        ranks = current['ranks']
        if 'vision' in ranks and ranks['vision']['state'] == 'exited':
            vision = ranks['vision']['id']
            node.run(['docker', 'start', vision], timeout=60)
            deadline = time.monotonic() + 60
            while node.run(['docker', 'inspect', '--format', '{{.State.Health.Status}}', vision]) != 'healthy':
                if time.monotonic() >= deadline:
                    raise RuntimeError('sidecar not ready')
                time.sleep(1)
        node._check_tensorfold_reservation(request, current['reservation'])
        if (node.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']) or
                not speech_idle(node, request['node']['hostname'])):
            raise RuntimeError('GPU no longer idle')
        node.run(['docker', 'start', ranks['worker']['id']], timeout=120)
        return current['reservation']
