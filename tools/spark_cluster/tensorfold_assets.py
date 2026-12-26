"""One-shot stdin helper run on the staging Spark, never a resident controller."""
import base64
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import types


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, sort_keys=True) + '\n')
    temp.replace(path)


def verified(root, name, revision):
    record = json.loads((root / (name + '.verified.json')).read_text())
    if not record['complete'] or record['revision'] != revision or not record['files']:
        raise RuntimeError('unverified ' + name)
    state = json.loads((root / (name + '.verification-state.json')).read_text())
    for filename, metadata in record['files'].items():
        source = root / name / filename
        stat = source.stat()
        fingerprint = [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        if (source.is_symlink() or stat.st_size != metadata['size']
                or state['files'][filename] != {'pin': metadata, 'stat': fingerprint}):
            raise RuntimeError('staged file changed: ' + filename)


def rank_secret(root, ssh):
    key = root / 'rank-secret'
    if not key.exists():
        with key.open('xb') as f:
            f.write(base64.b64encode(os.urandom(32)) + b'\n')
    if key.is_symlink() or key.stat().st_mode & 0o077 or key.stat().st_size != 45:
        raise RuntimeError('refusing insecure rank secret')
    # Never include the secret in argv, a plan or a receipt. Do not rotate an
    # existing credential or overwrite a mismatched worker key.
    script = '''set -euC; umask 077; mkdir -p "$1"; cd "$1"; test ! -L rank-secret
if test -e rank-secret; then test "$(stat -c %a rank-secret)" = 600; cmp -s - rank-secret
else cat > rank-secret; fi'''
    run(*ssh, shlex.join(['bash', '-c', script, 'rank-secret', str(root)]), input=key.read_bytes())


def pack(root, rank, recipe, image):
    packed = root / f'engram-r{rank}'
    packed.mkdir(exist_ok=True)
    record = packed / 'packed.json'
    revision = recipe['tensorfold']['engram_revision']
    if record.exists():
        previous = json.loads(record.read_text())
        if previous['revision'] != revision or previous['image'] != image:
            raise RuntimeError('Engram pack identity changed; preserve existing packs for inspection')
        run('sha256sum', '--check', 'SHA256SUMS', cwd=packed)
        return packed
    if shutil.disk_usage(root).free < 150 * 1024**3:
        raise RuntimeError('insufficient headroom for a new Engram rank pack')
    run('docker', 'run', '--rm', '--runtime=runc', '--network=none', '--cpus=2', '--memory=8g',
        '--user', f'{os.getuid()}:{os.getgid()}', '-v', f'{root}/engram-source:/base:ro',
        '-v', f'{packed}:/out', image, 'tf-dsv41-engram-pack', 'pack', '/base', '/out',
        '--rank', str(rank), '--world', '2')
    files = [f'engram-l{layer}-r{rank}of2.bin' for layer in (1, 14)]
    sizes = {name: (packed / name).stat().st_size for name in files}
    if min(sizes.values()) <= 0:
        raise RuntimeError('empty Engram table')
    with (packed / 'SHA256SUMS').open('w') as f:
        run('sha256sum', *files, stdout=f, cwd=packed)
    write_json(record, dict(revision=revision, image=image, sizes=sizes))
    return packed


def _check_space(free, needed, marker):
    # Full rank packs need rebuild space. Compiled assets are a small, separate
    # transfer; use the same disk reserve as pinned model downloads.
    reserve = (10 if marker == 'ready.json' else 150) * 1024**3
    if free < needed + reserve:
        raise RuntimeError(f'insufficient peer storage headroom: free={free}, payload={needed}, reserve={reserve} bytes')


def _peer_free(ssh, root):
    return int(output(*ssh, 'df --output=avail -B1 ' + shlex.quote(str(root)) + ' | tail -1'))


def _payload_bytes(directory):
    return sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())


def distribute(directory, marker, ssh):
    # Copy data first; a partial transfer must never advertise readiness.
    path = str(directory)
    if marker == 'packed.json' and output(*ssh, f'if test -f {shlex.quote(path)}/packed.json; then echo present; fi'):
        # The rollback engine shares these tables. Validate the peer against
        # the local packer's receipt and checksums instead of overwriting it.
        run(*ssh, f'cd {shlex.quote(path)} && cmp -s packed.json -', input=(directory / marker).read_bytes())
        run(*ssh, f'cd {shlex.quote(path)} && nice -n 15 ionice -c 3 sha256sum --quiet -c -',
            input=(directory / 'SHA256SUMS').read_bytes())
        return
    root = directory.parent.parent if marker == 'ready.json' else directory.parent
    _check_space(_peer_free(ssh, root), _payload_bytes(directory), marker)
    run(*ssh, shlex.join(['mkdir', '-p', path]))
    dest = ssh[-1] + ':' + shlex.quote(path + '/')
    rsync = ['rsync', '-a', '--partial-dir=.rsync-partial', '--bwlimit=500M',
             '--rsync-path=ionice -c 3 nice -n 15 rsync', '-e', shlex.join(ssh[:-1])]
    run(*rsync, '--exclude=/' + marker, path + '/', dest)
    run(*ssh, 'cd ' + shlex.quote(path) + ' && nice -n 15 ionice -c 3 sha256sum -c SHA256SUMS --quiet')
    run(*rsync, str(directory / marker), dest)


def generate(root, request, image):
    digest = request['plan']['digest']
    assets = root / 'assets' / digest
    assets.mkdir(parents=True, exist_ok=True)
    source = root / 'releases' / request['plan']['recipe']['tensorfold']['source_revision'] / 'source/scripts'
    script = (source / 'generate_assets.sh').read_bytes()
    if hashlib.sha256(script).hexdigest() != '68ee2e3bd36295de6228493a8804de69582b590687974f2c39874397b927552d':
        raise RuntimeError('upstream asset script changed; review GPU boundary')
    cpu = request['phase'] == 'cpu'
    if cpu:
        # Keep the pinned CPU token map, reference tools, RoPE and signatures.
        # The full AOT phase unconditionally enumerates both ranks before
        # compilation. Do it once there, under the exact serving environment.
        prefix, boundary, _ = script.partition(b'dsv41_engine_env AOT_ENV')
        if not boundary or b'--gpus' in prefix:
            raise RuntimeError('unrecognized CPU/GPU asset boundary')
        script = prefix.replace(b'docker run --rm', b'docker run --rm --runtime=runc --cpus=2 --memory=8g')
    else:
        lease = json.loads((Path.home() / '.local/state/local-llm-cluster/gpu.json').read_text())
        if lease['phase'] != 'workload' or lease['digest'] != request['lease']['digest']:
            raise RuntimeError('AOT requires its own active workload reservation')
        if not all((assets / name).stat().st_size for name in ('engram-token-map.bin', 'rope.bin', 'sigs.json')):
            raise RuntimeError('finish CPU preparation before GPU compilation')
    env = dict(request['settings'], HOME=str(Path.home()), PATH=os.environ['PATH'], IMAGE=image,
               CACHE_ROOT=str(root / 'build-cache'), ASSETS_DIR=str(assets),
               MODEL_DIR=str(root / 'model'), STATE_DIR=str(root / 'build-state'))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        scripts = Path(tmp) / 'scripts'
        scripts.mkdir()
        shutil.copyfile(source / 'config.sh', scripts / 'config.sh')
        program = scripts / 'generate_assets.sh'
        program.write_bytes(script)
        run('bash', program, env=env)
    if not cpu:
        files = sorted(str(p.relative_to(assets)) for p in assets.rglob('*')
                       if p.is_file() and p.name not in ('ready.json', 'SHA256SUMS'))
        with (assets / 'SHA256SUMS').open('w') as f:
            run('sha256sum', *files, stdout=f, cwd=assets)
        write_json(assets / 'ready.json', dict(digest=digest, image=image,
                   checksum=hashlib.sha256((assets / 'SHA256SUMS').read_bytes()).hexdigest(),
                   sizes={name: (assets / name).stat().st_size for name in files}))
    return assets


def _reserve(controller, lease, cleanup):
    result = controller.main(dict(lease, action='reserve-workload'))
    if result['existing']:
        raise RuntimeError('AOT lease already exists; inspect the previous attempt first')
    # Run only for our fresh claim, after the assets lock closes. The node
    # checks the full identity, lock, live GPU clients and pending containers.
    cleanup.callback(controller.main, dict(lease, action='release-workload'))


def main(request, controller):
    os.umask(0o077)
    plan = request['plan']
    source, peer = plan['nodes']['e8f1'], plan['nodes']['66f1']
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', peer['ssh']]
    if socket.gethostname() != source['hostname'] or output(*ssh, 'hostname') != peer['hostname']:
        raise RuntimeError('wrong staging or peer host')
    root = Path(source['cache']).parent / 'mia-1214'
    root.mkdir(mode=0o700, exist_ok=True)
    with ExitStack() as cleanup, (root / 'assets.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rank_secret(root, ssh)
        if request['phase'] == 'identity':
            print('Private rank bootstrap credential staged on both Sparks')
            return
        recipe = plan['recipe']
        tf = recipe['tensorfold']
        release = root / 'releases' / tf['source_revision']
        if output('git', '-C', release / 'source', 'rev-parse', 'HEAD') != tf['source_revision'] or output(
                'git', '-C', release / 'source', 'status', '--porcelain'):
            raise RuntimeError('unrecognized or modified upstream source')
        image = (release / 'image.id').read_text().strip()
        if image != output('docker', 'image', 'inspect', '--format', '{{.Id}}', recipe['image']):
            raise RuntimeError('wrong TensorFold build')
        if output('docker', 'image', 'inspect', '--format', '{{index .Config.Labels "local.mia.overlay"}}',
                  image) != recipe['tensorfold']['overlay_sha256']:
            raise RuntimeError('wrong TensorFold tokenizer overlay')
        verified(root, 'model', recipe['revision'])
        if request['phase'] == 'cpu':
            verified(root, 'engram-source', recipe['tensorfold']['engram_revision'])
            for rank in (0, 1):
                packed = pack(root, rank, recipe, tf['engram_packer'])
                if rank == int(plan['deployment']['coordinator'] != '66f1'):
                    distribute(packed, 'packed.json', ssh)
        if request['phase'] == 'aot':
            # Check the existing CPU assets before starting the costly compiler.
            # Recheck actual bytes, including generated kernels, at transfer.
            assets = root / 'assets' / plan['digest']
            _check_space(_peer_free(ssh, root), _payload_bytes(assets), 'ready.json')
            _reserve(controller, request['lease'], cleanup)
        assets = generate(root, request, image)
        if request['phase'] == 'aot':
            distribute(assets, 'ready.json', ssh)
        print(json.dumps(dict(phase=request['phase'], digest=plan['digest'], assets=str(assets))))


if __name__ == '__main__':
    request = json.load(sys.stdin)
    controller = types.ModuleType('spark_node')
    if request['phase'] == 'aot':
        exec(compile(request.pop('controller'), 'node.py', 'exec'), controller.__dict__)
    main(request, controller)
