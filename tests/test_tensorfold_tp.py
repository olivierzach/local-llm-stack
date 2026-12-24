"""CPU-only deployment safety checks for the two-role Mia 1214 recipe."""

import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster import cli, config, node, tensorfold, tensorfold_assets  # noqa: E402


def inputs(head='e8f1'):
    return config.load(
        ROOT, ROOT / 'cluster/inventory.json', ROOT / f'cluster/deployments/deepseek-tp2-mia-1214-{head}.json'
    )


@pytest.mark.parametrize('head', ['66f1', 'e8f1'])
def test_roles_share_model_contract_not_rank_cache_or_bootstrap_data(head):
    p = config.plan(*inputs(head))
    config.validate_saved_plan(json.loads(json.dumps(p)))
    follower, coordinator = p['deployment']['nodes']
    assert coordinator == head
    address = p['nodes'][head]['fabric'][0]['ip']
    assert p['endpoint']['base_url'] == f'http://{address}:8126/v1' and not p['endpoint']['ready']
    for rank, host in enumerate((head, follower)):
        services = p['compose'][host]['services']
        worker = services['worker']
        env = worker['environment']
        assert env['TF_TP_RANK'] == str(rank) and env['TF_TP_MASTER'] == address
        assert env['TF_TP_ROCE_HCA'].split(',') == [rail['rdma'] for rail in p['nodes'][host]['fabric']]
        assert env['TF_RANK_SECRET_FILE'] == '/run/secrets/rank-secret'
        mounts = {item['target']: item for item in worker['volumes']}
        assert mounts['/engram']['source'].endswith(f'/engram-r{rank}')
        for target in ('/model', '/engram', '/assets', env['TF_RANK_SECRET_FILE']):
            assert mounts[target]['read_only'] and not mounts[target]['bind']['create_host_path']
        if rank:
            assert 'vision' not in services and worker['command'] == [
                'tf-dsv41',
                'follow',
                '/model',
                '/assets',
            ]
        else:
            args = worker['command']
            assert args[args.index('--host') + 1] == address
            assert args[args.index('--name') + 1] == p['endpoint']['alias']
            assert int(args[args.index('--parallel') + 1]) == p['recipe']['max_num_seqs']
            assert '127.0.0.1' in services['vision']['command']
            assert services['vision']['labels'] == worker['labels']
    del p['compose'][head]['services']['vision']
    with pytest.raises(config.ConfigError, match='sidecar'):
        config.validate_saved_plan(p)


@pytest.mark.parametrize(
    'case', ['image', 'model', 'engine', 'overlay', 'memory', 'pool', 'vllm', 'order', 'port', 'rail']
)
def test_bad_pins_or_unsafe_placement_fail_before_ssh(case):
    inv, recipe, d = inputs()
    if case == 'image':
        recipe['image'] = 'local/mia-1214:latest'
    if case == 'model':
        recipe['revision'] = 'a' * 40
    if case == 'engine':
        recipe['tensorfold']['engine_revision'] = '0' * 40
    if case == 'overlay':
        recipe['tensorfold']['overlay_sha256'] = '0' * 64
    if case == 'memory':
        recipe['min_available_mib'] = 102400
    if case == 'pool':
        recipe['tensorfold']['pool_tokens'] = recipe['context_tokens'] - 1
    if case == 'vllm':
        recipe['extra_args'] = ['--enforce-eager']
    if case == 'order':
        d['nodes'].reverse()
    if case == 'port':
        d['port'] = d['master_port'] + 7
    if case == 'rail':
        inv['nodes']['66f1']['fabric'].pop()
    with pytest.raises(config.ConfigError):
        config.validate_recipe(recipe)
        config.plan(inv, recipe, d)


def test_release_does_not_accept_a_different_packer_or_an_unpatched_rank():
    inv, recipe, deployment = inputs()
    p = config.plan(inv, recipe, deployment)
    del p['compose'][deployment['coordinator']]['services']['worker']['environment']['PREFILL_PIECES']
    with pytest.raises(config.ConfigError, match='sidecar'):
        config.validate_saved_plan(p)
    recipe['tensorfold']['engram_packer'] = 'sha256:' + 'f' * 64
    with pytest.raises(config.ConfigError):
        config.validate_recipe(recipe)


def test_lower_memory_trial_does_not_reuse_aot_or_advertise_vision():
    inv, recipe, d = inputs()
    original = config.plan(inv, copy.deepcopy(recipe), d)
    recipe.update(max_num_seqs=2, context_tokens=524288)
    recipe['tensorfold']['pool_tokens'] = 1048576
    recipe['capabilities']['vision'] = False
    trial = config.plan(inv, recipe, d)
    config.validate_saved_plan(trial)
    assert trial['digest'] != original['digest'] and not trial['endpoint']['capabilities']['vision']
    assert 'vision' not in trial['compose']['e8f1']['services']
    for compose in trial['compose'].values():
        worker = compose['services']['worker']
        assert worker['environment'].items() >= tensorfold.settings(recipe).items()
        assert worker['environment']['VISION'] == '0'
        assert all(
            trial['digest'] in v['source'] for v in worker['volumes'] if v['target'] in ('/assets', '/cache')
        )


def test_mismatched_rank_identities_never_start_workers(tmp_path, monkeypatch):
    p = config.plan(*inputs())
    released = []

    def call(plan, host, action):
        if action == 'status':
            return {'reservation': None}
        if action == 'reserve':
            return {'runtime_identity': host}
        if action == 'stop':
            released.append(host)
            return {'released': True}
        pytest.fail(f'unexpected {action} on mismatched ranks')

    monkeypatch.setattr(cli, 'call', call)
    with pytest.raises(RuntimeError, match='disagree'):
        cli.up(p, 60, tmp_path)
    assert set(released) == set(p['nodes']) and not (tmp_path / 'endpoint.json').exists()


def test_busy_project_is_not_released_on_partial_admission(tmp_path, monkeypatch):
    p = config.plan(*inputs())
    released = []

    def call(plan, host, action):
        if action == 'status':
            return {'reservation': None if host == '66f1' else {'owner': 'research'}}
        if action == 'reserve' and host == '66f1':
            return {'runtime_identity': 'a'}
        if action == 'reserve':
            raise RuntimeError('reservation ownership mismatch')
        if action == 'stop':
            released.append(host)
            return {'released': True}
        pytest.fail('a rank started before both reservations were secured')

    monkeypatch.setattr(cli, 'call', call)
    with pytest.raises(RuntimeError, match='ownership'):
        cli.up(p, 60, tmp_path)
    assert released == ['66f1']


def test_missing_sidecar_cannot_pass_health(monkeypatch):
    p = config.plan(*inputs())
    monkeypatch.setattr(
        cli,
        'call',
        lambda plan, host, action: {
            'reservation': {'digest': plan['digest'], 'container_ids': ['worker']},
            'containers': [{'id': 'worker', 'state': 'running', 'health': 'healthy'}],
        },
    )
    assert not cli.inspect(p)['healthy']


def test_unbuilt_runtime_fails_closed_before_reservation(tmp_path, monkeypatch):
    p = config.plan(*inputs())
    req = cli.request(p, 'e8f1', 'reserve')
    req['node']['cache'] = str(tmp_path / 'huggingface')
    monkeypatch.setattr(node, 'STATE', tmp_path / 'state')
    checks = dict(node.launch_resource_checks(req))
    with pytest.raises(FileNotFoundError, match='image.id'):
        checks['tensorfold-runtime']()
    assert node.reservation() is None and not node.model_snapshot(req).exists()


def test_unpatched_engine_cannot_admit_native_requests(tmp_path, monkeypatch):
    p = config.plan(*inputs())
    req = cli.request(p, 'e8f1', 'reserve')
    req['node']['cache'] = str(tmp_path / 'cache')
    root = node._tensorfold_release(req)
    root.mkdir(parents=True)
    image_id = 'sha256:' + '1' * 64
    (root / 'image.id').write_text(image_id)
    tf = p['recipe']['tensorfold']
    labels = {'org.opencontainers.image.revision': tf['source_revision'], 'tf.ref': tf['engine_revision']}
    monkeypatch.setattr(node, 'run', lambda argv: json.dumps(labels) if argv[-1] == image_id else image_id)
    with pytest.raises(RuntimeError, match='tokenizer provenance'):
        node.verify_tensorfold(req)


@pytest.mark.parametrize('index', [3, 4])
def test_roce_after_peer_reboot_requires_matching_addresses_and_interfaces(tmp_path, index):
    rails = inputs()[0]['nodes']['e8f1']['fabric']

    def put(rail, idx, kind, interface):
        port = tmp_path / rail['rdma'] / 'ports/1'
        for group, value in [('gids', '::ffff:' + rail['ip']), ('gid_attrs/types', kind),
                             ('gid_attrs/ndevs', interface)]:
            (port / group).mkdir(parents=True, exist_ok=True)
            (port / group / str(idx)).write_text(value + '\n')

    for rail in rails:
        put(rail, 2, 'IB/RoCE v1', rail['interface'])
        put(rail, index, 'RoCE v2', rail['interface'])
        if index == 4:
            (tmp_path / rail['rdma'] / 'ports/1/gids/3').write_text('::\n')
    assert node._tensorfold_gid(rails, tmp_path) == index
    put(rails[0], 5, 'RoCE v2', rails[0]['interface'])
    with pytest.raises(RuntimeError, match='one matching'):
        node._tensorfold_gid(rails, tmp_path)
    put(rails[0], index, 'RoCE v2', rails[1]['interface'])
    with pytest.raises(RuntimeError, match='common'):
        node._tensorfold_gid(rails, tmp_path)
    put(rails[0], 5, 'RoCE v2', rails[1]['interface'])
    with pytest.raises(RuntimeError, match='one matching'):
        node._tensorfold_gid(rails, tmp_path)


def test_same_size_replacement_invalidates_checkpoint(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    shard = model / 'shard'
    shard.write_bytes(b'abcd')
    pin = {'size': 4, 'sha256': hashlib.sha256(shard.read_bytes()).hexdigest()}
    st = shard.stat()
    stat = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    receipt = {'complete': True, 'revision': 'pinned', 'files': {'shard': pin}}
    state = {'files': {'shard': {'pin': pin, 'stat': stat}}}
    (tmp_path / 'model.verified.json').write_text(json.dumps(receipt))
    (tmp_path / 'model.verification-state.json').write_text(json.dumps(state))
    tensorfold_assets.verified(tmp_path, 'model', 'pinned')
    replacement = tmp_path / 'replacement'
    replacement.write_bytes(b'efgh')
    replacement.replace(shard)
    with pytest.raises(RuntimeError, match='shard'):
        tensorfold_assets.verified(tmp_path, 'model', 'pinned')


def test_aot_lease_cannot_be_released_between_ranks(tmp_path, monkeypatch):
    monkeypatch.setattr(node, 'STATE', tmp_path / 'state')
    monkeypatch.setattr(node, 'doctor', lambda host: {'gpu_containers': [], 'gpu_processes': []})
    req = dict(node={'cache': str(tmp_path / 'cache')}, owner='mia-1214-aot-abc', digest='a' * 64)
    node.atomic(node.STATE / 'gpu.json', dict(req, phase='workload'))
    root = tmp_path / 'mia-1214'
    root.mkdir()
    with (root / 'assets.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            node.workload_reservation(req, release=True)
        assert node.reservation()['owner'] == req['owner']
    assert node.workload_reservation(req, release=True)['released'] and node.reservation() is None
