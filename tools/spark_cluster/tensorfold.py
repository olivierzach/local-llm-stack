"""Mia's two-Spark TensorFold recipe. Never execute upstream start/stop scripts."""
from pathlib import Path

from .config import fields, integer, require


PIECES_REVISION = 'f8a363081c04248f061b7432c17afa0036156c00'


def validate(recipe):
    fields(recipe, ('version', 'kind', 'alias', 'model', 'revision', 'image', 'parallelism',
                    'min_available_mib', 'context_tokens', 'max_output_tokens', 'max_num_seqs',
                    'capabilities', 'default_chat_template_kwargs', 'tensorfold', 'validation'))
    tf = recipe['tensorfold']
    fields(tf, ('source_revision', 'engine_revision', 'engram_revision', 'overlay_sha256', 'pool_tokens', 'vision_port'),
           ('engram_packer',))
    # Preserve the exact previous plan for shutdown and rollback. Never mix its
    # tokenizer patch or Engram packer with an unqualified source revision.
    pins = (tf['source_revision'], tf['overlay_sha256'], tf.get('engram_packer'))
    if tf['source_revision'] == PIECES_REVISION:
        expected = (PIECES_REVISION,
                    '897e43e074e25e56679a6554729275aee814a758b208dffce7586179f9ce7936',
                    'sha256:d55fca806152d4a3f33058bbfdb65e149c30b0673ddf434a87ff777e566c4836')
    else:
        require('engram_packer' not in tf, 'legacy plans must use their original packer')
        expected = ('f740dc9de257266fe952ec2173fe01d8b4baa88d',
                    '2428668359a9e660109c9f4b852cca2b8973525c0822f75cc762db557fd05c1e', None)
    require(recipe['version'] == 1 and recipe['parallelism'] == ['tensor'] and
            recipe['alias'] == 'local-deepseek-v4-1-flash-1214-mia' and
            recipe['model'] == 'Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw' and
            recipe['revision'] == 'd6b31baf100cc5952ca854a1111f7bbf0bf7545f' and
            pins == expected and
            tf['engine_revision'] == '83b5b7f186570f74066f31454b43f499d54a8628' and
            tf['engram_revision'] == '1589ebaad349c28fa53ee02584ff0b48c1728522' and
            recipe['image'] == 'local/mia-1214:' + tf['source_revision'][:12] + '-' + tf['overlay_sha256'][:12],
            'TensorFold requires the matching pinned Mia 1214 runtime and EXL3 checkpoint')
    require(recipe['default_chat_template_kwargs'] == {'thinking': False, 'reasoning_effort': 'high'},
            'TensorFold must default to non-thinking chat')
    caps = recipe['capabilities']
    fields(caps, ('text', 'tools', 'streaming', 'vision'))
    require(all(caps[k] is True for k in ('text', 'tools', 'streaming')) and type(caps['vision']) is bool,
            'invalid TensorFold capabilities')
    integer(tf['vision_port'], 1024, 65535)
    integer(recipe['min_available_mib'], 110 * 1024, 128 * 1024)
    integer(recipe['context_tokens'], 524288, 1048576)
    integer(recipe['max_num_seqs'], 1, 4)
    integer(recipe['max_output_tokens'], 1, 32768)
    integer(tf['pool_tokens'], recipe['context_tokens'], 2097152)


def settings(recipe):
    # Source the pinned dsv41_engine_env for both AOT and serving, not a fork
    # of its 150+ interdependent flags. No user local.sh or .env is mounted.
    env = {'IMAGE': recipe['image'], 'CONTEXT': str(recipe['context_tokens']),
            'POOL_TOKENS': str(recipe['tensorfold']['pool_tokens']),
            'PARALLEL': str(recipe['max_num_seqs']), 'MAX_TOKENS': str(recipe['max_output_tokens']),
            'VISION': '1' if recipe['capabilities']['vision'] else '0',
            'VISION_PORT': str(recipe['tensorfold']['vision_port']), 'THINKING': '0',
            'COMM_BACKEND': 'roce', 'DRAFTS': '1', 'DSPARK_WIDTH': '5', 'KV_SPLIT': '0',
            # TensorFold otherwise disables prompt reuse whenever several slots are live.
            'TF_DSV41_SESSION_SLOTS': '1',
            'GRAPHS': '1', 'PF_DENSE_FP8': '1', 'COPY_DRAFTER': '1', 'COPY_FIRST': '1',
            'PREDICTION': '1', 'EXPERT_TOPP': '0.85', 'FLOOR_GIB': '5', 'FLOOR_HARD_GIB': '4'}
    if recipe['tensorfold']['source_revision'] == PIECES_REVISION:
        env.update(OWN_PREFILL='1', PREFILL_PIECES='1', PREFILL_ROWS='2048',
                   PREFILL_DECODE_ROWS='512', PF_TBO='0', TF_TP_ROCE_FALLBACK='error')
    return env


def compose(plan, node_id):
    d, r, nodes = plan['deployment'], plan['recipe'], plan['nodes']
    head = d['coordinator']
    require(d['mode'] == 'tensor' and d['tensor_parallel'] == 2 and d['pipeline_parallel'] == 1
            and len(nodes) == 2 and d['nodes'][-1] == head,
            'Mia 1214 needs two Sparks, follower first and coordinator last')
    node = nodes[node_id]
    require(node['architecture'] == 'aarch64' and node['gpus'] == 1 and len(node['fabric']) == 2,
            'Mia 1214 requires one GB10 and dual-rail RoCE per Spark')
    rank = int(node_id != head)
    ip = nodes[head]['fabric'][0]['ip']
    port, vision_port = d['port'], r['tensorfold']['vision_port']
    integer(d['master_port'], 1024, 65535 - 8)
    require(len({port, vision_port, d['master_port'], d['master_port'] + 7}) == 4,
            'TensorFold ports must be distinct')
    rails = ','.join(rail['rdma'] for rail in node['fabric'])
    root = Path(node['cache']).parent / 'mia-1214'
    release = Path('releases') / PIECES_REVISION if r['tensorfold']['source_revision'] == PIECES_REVISION else Path()
    source = release / 'source'
    name = 'spark-' + plan['owner']
    common = {'image': r['image'], 'pull_policy': 'never', 'init': True, 'restart': 'no',
              'labels': {'io.spark.owner': plan['owner'], 'io.spark.digest': plan['digest']},
              'network_mode': 'host', 'gpus': 'all',
              'logging': {'driver': 'json-file', 'options': {'max-size': '20m', 'max-file': '3'}}}

    def mount(source, target, writable=False):
        return {'type': 'bind', 'source': str(root / source), 'target': target,
                'read_only': not writable, 'bind': {'create_host_path': False}}

    def health(code):
        return {'test': ['CMD', 'python3', '-c', code], 'interval': '10s', 'timeout': '4s',
                'retries': 6, 'start_period': '180s'}

    command = (['tf-dsv41', 'follow', '/model', '/assets'] if rank else
               ['tensorfold-dsv41', 'serve', '/model', '--host', ip, '--port', str(port),
                '--name', r['alias'], '--context', str(r['context_tokens']),
                '--parallel', str(r['max_num_seqs']), '--max-tokens', str(r['max_output_tokens']),
                '--no-thinking', '--reasoning-effort', 'high'])
    volumes = [mount('model', '/model'), mount(f'engram-r{rank}', '/engram'),
               mount('assets/' + plan['digest'], '/assets'),
               mount(source / 'scripts/config.sh', '/mia/scripts/config.sh'),
               mount('rank-secret', '/run/secrets/rank-secret')]
    volumes.extend(mount(f"runtime/{plan['digest']}/{key}", '/' + key, True)
                   for key in ('prepared', 'sessions', 'cache'))
    worker = {**common, 'container_name': name, 'ipc': 'host', 'volumes': volumes,
              'cap_add': ['IPC_LOCK'], 'devices': ['/dev/infiniband:/dev/infiniband'],
              'ulimits': {'memlock': {'soft': -1, 'hard': -1}, 'stack': 67108864},
              'security_opt': ['seccomp=' + str(root / source / 'scripts/seccomp-io-uring.json')],
              'environment': {**settings(r), 'TF_TP_MASTER': ip, 'TF_TP_PORT': str(d['master_port']),
                              'TF_TP_PLAN_PORT': str(d['master_port'] + 7),
                              'TF_TP_RANK': str(rank), 'TF_TP_DEVICE': '0', 'TF_TP_ROCE_HCA': rails,
                              'TF_RANK_SECRET_FILE': '/run/secrets/rank-secret',
                              'NCCL_SOCKET_IFNAME': node['fabric'][0]['interface'],
                              'NCCL_IB_HCA': rails, 'NCCL_IB_GID_INDEX': '3'},
              'entrypoint': ['bash', '-ec', 'source /mia/scripts/config.sh; dsv41_engine_env engine; '
                             'exec env "$${engine[@]}" "$$@"', 'mia-1214'],
              'command': command,
              'healthcheck': health(f"import urllib.request; urllib.request.urlopen('http://{ip}:{port}/v1/models', timeout=2)")}
    services = {'worker': worker}
    if not rank and r['capabilities']['vision']:
        services['vision'] = {**common, 'container_name': name + '-vision', 'mem_limit': '6g',
                              'entrypoint': ['python3'], 'environment': {'VISION_PRELOAD': '0'},
                              'volumes': [mount('model', '/model'), mount(source / 'tools/vision', '/vision')],
                              'command': ['/vision/vision_encoder.py', '--model', '/model', '--host',
                                          '127.0.0.1', '--port', str(vision_port), '--max-images', '50',
                                          '--max-rows', '40000', '--idle-unload-s', '60'],
                              'healthcheck': health(f"import socket; socket.create_connection(('127.0.0.1', {vision_port}), 2).close()")}
    return {'name': name, 'services': services}
