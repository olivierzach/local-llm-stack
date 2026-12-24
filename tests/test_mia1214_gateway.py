"""Mia's native wire contract at both existing guard entry points; no GPU work."""
import importlib.util
import json
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster import clients, gateway, legacy_gateway

ALIAS = 'local-deepseek-v4-1-flash-1214-mia'
KEY = 'test-only-native-guard-key-00000000'
LIMIT = 1048576


class NativeBackend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/v1/models':
            # TensorFold deliberately has no vLLM `root` field.
            self.reply(200, {'data': [{'id': ALIAS, 'owned_by': self.server.owner,
                'max_model_len': LIMIT, 'context_length': LIMIT,
                'input_types': ['text', 'image', 'video']}]})
        elif self.path == '/legacy/v1/models':
            self.reply(200, {'data': [{'id': 'old-alias', 'object': 'model'}]})
        else:
            self.reply(200, {'status': 'ok'})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path in ('/tokenize', '/v1/tokenize'):
            self.server.tokenized.append(body)
            count = self.server.count
            if type(count) is int and body.get('add_generation_prompt') is False:
                count -= 1
            self.reply(self.server.token_status, {'count': count,
                'max_model_len': self.server.token_limit, 'prompt_contract': self.server.prompt_contract})
            return
        self.server.generated.append(body)
        if body.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.flush()
            if self.server.prefill_mode:
                self.server.prefill_started.set()
                if self.server.prefill_mode == 'silent':
                    # No token or heartbeat from the upstream: only an actual
                    # gateway-side socket close can unblock this read.
                    self.connection.settimeout(3)
                    try:
                        if self.connection.recv(1) == b'':
                            self.server.peer_closed.set()
                    except (ConnectionResetError, ConnectionAbortedError):
                        self.server.peer_closed.set()
                    except TimeoutError:
                        pass
                    return
                self.server.prefill_unblock.wait(3)
            self.wfile.write(self.server.events)
        else:
            self.reply(self.server.chat_status, self.server.completion)


@pytest.fixture(params=['4110', '4010'])
def native(request, tmp_path):
    backend = ThreadingHTTPServer(('127.0.0.1', 0), NativeBackend)
    backend.owner = 'tensorfold'
    backend.token_status = backend.chat_status = 200
    backend.count = 73
    backend.token_limit = LIMIT
    backend.prompt_contract = 'tensorfold-native-chat-v1'
    backend.tokenized, backend.generated = [], []
    backend.prefill_mode = None
    backend.prefill_started = threading.Event()
    backend.prefill_unblock = threading.Event()
    backend.peer_closed = threading.Event()
    backend.completion = {'model': ALIAS, 'choices': [{'message': {'role': 'assistant',
        'content': 'done', 'reasoning_content': 'plan'}, 'finish_reason': 'stop'}],
        'usage': {'prompt_tokens': 73, 'completion_tokens': 4, 'total_tokens': 77}}
    backend.events = (b'data: {"choices":[{"delta":{"reasoning_content":"plan"}}]}\n\n'
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},{"index":1,"id":"b","type":"function","function":{"name":"read","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":73,"completion_tokens":4,"total_tokens":77}}\n\n'
        b'data: [DONE]\n\n')
    base = f'http://127.0.0.1:{backend.server_port}'
    route = {'base_url': base + '/v1', 'tokenizer_base_url': base, 'health_url': base + '/health',
        'upstream_model': ALIAS, 'backend': 'tensorfold', 'model_root': '/model',
        'context_tokens': LIMIT, 'max_output_tokens': 32768,
        'capabilities': dict(text=True, vision=True, tools=True, streaming=True),
        'default_chat_template_kwargs': dict(thinking=False, reasoning_effort='high'),
        'request_timeout_s': 3600, 'tokenizer_timeout_s': 180}
    registry = {'version': 1, 'routes': {ALIAS: route}}
    path = tmp_path / 'registry.json'
    path.write_text(json.dumps(registry))
    if request.param == '4110':
        server = gateway.serve(path, '127.0.0.1', 0, KEY)
    else:
        cfg = gateway.guard.build_config(gateway.guard.parser().parse_args([]))
        cfg.upstream_base_url = base + '/legacy/v1'
        server = legacy_gateway.serve(path, '127.0.0.1', 0, KEY, cfg)
    threads = [threading.Thread(target=s.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
               for s in (backend, server)]
    for thread in threads:
        thread.start()
    yield f'http://127.0.0.1:{server.server_port}', backend, registry, path, server
    backend.prefill_unblock.set()
    for service in (server, backend):
        service.shutdown()
        service.server_close()
    for thread in threads:
        thread.join()


def chat(native, **extra):
    return requests.post(native[0] + '/v1/chat/completions',
        headers={'Authorization': 'Bearer ' + KEY}, json={'model': ALIAS,
            'messages': [{'role': 'user', 'content': 'hello'}], **extra}, timeout=5)


def test_native_catalog_and_exact_usage(native):
    url, backend, _, _, server = native
    models = requests.get(url + '/v1/models', headers={'Authorization': 'Bearer ' + KEY}, timeout=5).json()['data']
    found = next(m for m in models if m['id'] == ALIAS)
    assert found['context_length'] == LIMIT and found['capabilities']['vision']
    response = chat(native, max_tokens=99999)
    assert response.status_code == 200
    assert response.json() == backend.completion
    assert response.headers['X-Context-Input-Tokens'] == '73'
    assert backend.generated[0]['max_tokens'] == 32768
    assert backend.tokenized[0]['chat_template_kwargs'] == {'thinking': False, 'reasoning_effort': 'high'}
    assert len(backend.tokenized) == 1
    assert backend.tokenized[0]['return_tokens'] is False
    assert server.replica_pool.active == {}


@pytest.mark.parametrize('extra', [
    {'thinking': {'type': 'enabled'}},
    {'reasoning_effort': 'none'},
    {'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'high'}},
    {'chat_template_kwargs': {'enable_thinking': False}},
])
def test_explicit_thinking_controls_match_tokenization_and_generation(native, extra):
    response = chat(native, **extra)
    assert response.status_code == 200
    tokenized, generated = native[1].tokenized[0], native[1].generated[0]
    for key in ('thinking', 'reasoning_effort', 'chat_template_kwargs'):
        assert tokenized.get(key) == generated.get(key)
    for key, value in extra.items():
        if key == 'chat_template_kwargs':
            assert value.items() <= generated[key].items()
        else:
            assert generated[key] == value
            assert 'thinking' not in generated['chat_template_kwargs']


def test_parallel_tool_history_and_media_remain_native(native):
    messages = [
        {'role': 'user', 'content': [{'type': 'text', 'text': 'inspect'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}},
            {'type': 'video_url', 'video_url': {'url': 'https://example.invalid/test.mp4'}}]},
        {'role': 'assistant', 'content': None, 'reasoning_content': 'look at both',
            'tool_calls': [{'id': name, 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}
                           for name in ('a', 'b')]},
        {'role': 'tool', 'tool_call_id': 'b', 'content': 'second'},
        {'role': 'tool', 'tool_call_id': 'a', 'content': 'first'},
    ]
    tools = [{'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}]
    response = chat(native, messages=messages, tools=tools, parallel_tool_calls=True,
                    chat_template_kwargs={'thinking': True})
    assert response.status_code == 200
    for payload in (native[1].tokenized[0], native[1].generated[0]):
        assert payload['messages'] == messages
        assert payload['tools'] == tools
        assert payload['parallel_tool_calls'] is True


@pytest.mark.parametrize('reset', [False, True])
@pytest.mark.parametrize('before_headers', [False, True])
def test_native_disconnect_cancels_stalled_prefill_without_waiting_for_keepalive(native, monkeypatch, reset, before_headers):
    _, backend, _, _, server = native
    backend.prefill_mode = 'silent'
    entered_headers, release_headers = threading.Event(), threading.Event()
    if before_headers:
        send_response = gateway.GatewayHandler.send_response
        def gated_headers(handler, *args, **kwargs):
            entered_headers.set()
            release_headers.wait(3)
            return send_response(handler, *args, **kwargs)
        monkeypatch.setattr(gateway.GatewayHandler, 'send_response', gated_headers)
    client = socket.create_connection(('127.0.0.1', server.server_port), timeout=3)
    payload = json.dumps({'model': ALIAS, 'messages': [{'role': 'user', 'content': 'hello'}],
                          'stream': True}).encode()
    try:
        client.sendall((f'POST /v1/chat/completions HTTP/1.0\r\nHost: localhost\r\n'
                       f'Authorization: Bearer {KEY}\r\nContent-Type: application/json\r\n'
                       f'Content-Length: {len(payload)}\r\n\r\n').encode() + payload)
        assert backend.prefill_started.wait(1)
        if before_headers:
            assert entered_headers.wait(1)
        else:
            received = b''
            while b'\r\n\r\n' not in received:
                chunk = client.recv(4096)
                assert chunk
                received += chunk
            assert received.startswith(b'HTTP/1.0 200')
            assert received.split(b'\r\n\r\n', 1)[1] == b''
        assert sum(server.replica_pool.active.values()) == 1
        if reset:
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
        client.close()
        # Keep the production 15-second heartbeat and 3600-second request
        # timeout. Neither is a viable cancellation mechanism during prefill.
        assert backend.peer_closed.wait(1)
    finally:
        client.close()
        release_headers.set()
    deadline = time.monotonic() + 1
    while server.replica_pool.active and time.monotonic() < deadline:
        threading.Event().wait(.01)
    assert server.replica_pool.active == {}
    assert len(backend.generated) == 1


def test_native_buffered_client_survives_silent_prefill_and_completes(native, monkeypatch):
    _, backend, _, _, server = native
    backend.prefill_mode = 'gated'
    monkeypatch.setattr(gateway.GatewayHandler, 'heartbeat_interval_s', .02)
    with ThreadPoolExecutor(max_workers=1) as executor:
        # requests' default buffering waits for the whole response. HTTP/1.0
        # close_connection and the lack of application reads are not EOF.
        result = executor.submit(chat, native, stream=True)
        assert backend.prefill_started.wait(1)
        assert not backend.peer_closed.wait(.1)
        assert sum(server.replica_pool.active.values()) == 1
        backend.prefill_unblock.set()
        response = result.result(timeout=2)
    assert response.status_code == 200
    assert b': context-guard keepalive\n\n' in response.content
    assert response.content.endswith(backend.events)
    assert response.content.count(b'data: [DONE]') == 1
    # A later request must not be affected by a late monitor shutdown.
    backend.prefill_mode = None
    assert chat(native, stream=True).content == backend.events


def test_native_sse_preserves_reasoning_parallel_tools_usage_and_done(native):
    response = chat(native, stream=True, stream_options={'include_usage': True})
    assert response.status_code == 200
    assert response.content == native[1].events
    assert native[1].generated[0]['stream_options'] == {'include_usage': True}


@pytest.mark.parametrize('events', [b'data: {"error":{"message":"busy"}}\n\n',
                                    b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'])
def test_native_sse_errors_never_become_success(native, events):
    native[1].events = events
    response = chat(native, stream=True)
    assert b'[DONE]' not in response.content
    assert b'"error"' in response.content
    assert native[4].replica_pool.active == {}


@pytest.mark.parametrize('status,count,limit,expected', [
    (503, 73, LIMIT, 503), (404, 73, LIMIT, 503), (200, True, LIMIT, 503),
    (200, -1, LIMIT, 503), (200, 73, 8192, 503), (400, 73, LIMIT, 400),
])
def test_native_tokenizer_failure_never_uses_a_heuristic(native, status, count, limit, expected):
    native[1].token_status, native[1].count, native[1].token_limit = status, count, limit
    response = chat(native)
    assert response.status_code == expected
    assert response.json()['error']['type'] == 'native_tokenization_error'
    assert not native[1].generated
    assert native[4].replica_pool.active == {}


def test_unpatched_native_tokenizer_is_not_mistaken_for_exact_video_counting(native):
    native[1].prompt_contract = None
    response = chat(native)
    assert response.status_code == 503
    assert not native[1].generated


@pytest.mark.parametrize('continuation', [False, True])
def test_native_tokenizer_generation_suffix_matches_chat_not_unrelated_flags(native, continuation):
    response = chat(native, add_generation_prompt=False, continue_final_message=continuation)
    assert response.status_code == 200
    assert response.headers['X-Context-Input-Tokens'] == ('72' if continuation else '73')


def test_oversized_native_media_is_rejected_not_replaced_with_text(native):
    native[1].count = LIMIT
    response = chat(native, messages=[{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}]}])
    assert response.status_code == 422
    assert not native[1].generated
    assert all(p['messages'][0]['content'][0]['type'] == 'image_url' for p in native[1].tokenized)


def test_native_identity_mismatch_is_unavailable(native):
    native[1].owner = 'vllm'
    assert chat(native).status_code == 503
    assert not native[1].tokenized and not native[1].generated


def test_video_capability_is_enforced(native):
    native[2]['routes'][ALIAS]['capabilities']['vision'] = False
    native[3].write_text(json.dumps(native[2]))
    response = chat(native, messages=[{'role': 'user', 'content': [
        {'type': 'video_url', 'video_url': {'url': 'https://example.invalid/v.mp4'}}]}])
    assert response.status_code == 400
    assert not native[1].generated


def test_native_profiles_keep_other_aliases_and_both_guard_addresses(native):
    registry = native[2]
    old = dict(registry['routes'][ALIAS], upstream_model='local-deepseek-v4-flash-mia')
    old.pop('backend')
    old.pop('default_chat_template_kwargs')
    old['capabilities'] = dict(old['capabilities'], vision=False)
    registry['routes']['local-deepseek-v4-flash-mia'] = old
    for port in (4010, 4110):
        profiles = clients.profiles(registry, 'context-guard', port)
        provider = profiles['omp/models.yml']['providers']['spark-context-guard']
        assert provider['baseUrl'] == f'http://127.0.0.1:{port}/v1'
        models = {m['id']: m for m in provider['models']}
        assert models[ALIAS]['input'] == ['text', 'image']
        assert models[ALIAS]['compat']['reasoningContentField'] == 'reasoning_content'
        assert models[ALIAS]['compat']['whenThinking']['extraBody']['chat_template_kwargs']['thinking'] is True
        assert models['local-deepseek-v4-flash-mia']['compat']['reasoningContentField'] == 'reasoning'
        assert models['local-deepseek-v4-flash-mia']['input'] == ['text']
        assert next(m for m in profiles['llm/extra-openai-models.yaml'] if m['model_name'] == ALIAS)['vision']
        assert next(m for m in profiles['aichat/config.yaml']['clients'][0]['models'] if m['name'] == ALIAS)['supports_vision']


@pytest.mark.parametrize('coordinator', ['e8f1', '66f1'])
def test_render_native_and_legacy_previews_preserve_other_routes(tmp_path, coordinator):
    spec = importlib.util.spec_from_file_location('mia_route_preview', ROOT / 'scripts/render-deepseek-mia-route.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old = module.render(coordinator, version='512k')['route']
    source = tmp_path / 'registry.json'
    before = json.dumps(old).encode()
    source.write_bytes(before)
    result = module.render(coordinator, source, version='1214')
    route = result['route']['routes'][ALIAS]
    assert route['backend'] == 'tensorfold'
    assert route['model_root'] == '/model'
    assert route['base_url'].endswith(':8126/v1')
    assert route['context_tokens'] == LIMIT
    assert route['default_chat_template_kwargs'] == {'thinking': False, 'reasoning_effort': 'high'}
    assert result['merged']['routes']['local-deepseek-v4-flash-mia'] == old['routes']['local-deepseek-v4-flash-mia']
    assert source.read_bytes() == before
    assert result['report']['published'] is False
    assert result['legacy_profiles']['omp/models.yml']['providers']['spark-context-guard']['baseUrl'].endswith(':4010/v1')
    assert result['profiles']['omp/models.yml']['providers']['spark-' + coordinator]['baseUrl'].endswith(':4110/v1')


def test_omp_native_preview_can_add_alias_without_changing_existing_provider():
    spec = importlib.util.spec_from_file_location('mia_omp_update', ROOT / 'scripts/update-omp-deepseek-thinking.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = {'providers': {'spark-context-guard': {'baseUrl': 'http://localhost:4010/v1',
        'modelOverrides': {'local-deepseek-v4-flash-mia': {'contextWindow': 524288}}}}}
    contract = {'kind': 'tensorfold', 'context_tokens': LIMIT, 'max_output_tokens': 32768,
                'capabilities': {'vision': True}, 'request_timeout_s': 3600}
    changed = yaml.safe_load(module.update(yaml.safe_dump(original), 'spark-context-guard', ALIAS, contract))
    inserted = changed['providers']['spark-context-guard']['modelOverrides'].pop(ALIAS)
    assert inserted['contextWindow'] == LIMIT
    assert inserted['compat']['reasoningContentField'] == 'reasoning_content'
    assert changed == original
