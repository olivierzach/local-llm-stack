"""Exercise the real CLI and HTTP streaming on loopback only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/benchmark-spark-inference.py'


def cli(*args, status=0):
    proc = subprocess.run([sys.executable, SCRIPT, 'experiment', *args], capture_output=True,
                          text=True, timeout=15)
    assert proc.returncode == status, proc.stderr + proc.stdout
    return proc.stdout


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.metrics_auth.append(self.headers.get('Authorization'))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'vllm:num_requests_running{engine="0"} 2\n')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            messages = body['messages']
            tokens = len(messages[0]['content'].split()) + 10
            if self.path == '/tokenize':
                self.server.tokenizer_auth.append(self.headers.get('Authorization'))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({'count': tokens}).encode())
                return
            assert self.path == '/v1/chat/completions'
            assert self.headers['Authorization'] == 'Bearer private-test-key'
            assert body['stream'] and body['stream_options']['include_usage']
            with self.server.lock:
                self.server.calls.append(messages)
                n = len(self.server.calls)
            text = self.server.answer(n, messages)
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('X-Spark-Deployment', 'test-deployment')
            self.end_headers()
            chunks = [{'choices': [{'delta': {'content': text[:1]}}]},
                      {'choices': [{'delta': {'content': text[1:]}, 'finish_reason': 'stop'}]},
                      {'choices': [], 'usage': {'prompt_tokens': tokens + self.server.token_offset,
                                                'completion_tokens': 5}}]
            for chunk in chunks:
                self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode())
            if n != self.server.truncate:
                self.wfile.write(b'data: [DONE]\n\n')

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
        http.url = f'http://127.0.0.1:{http.server_port}'
        http.lock = threading.Lock()
        http.calls, http.tokenizer_auth, http.metrics_auth = [], [], []
        http.truncate = None
        http.token_offset = 0
        http.answer = lambda n, messages: 'answer'
        thread = threading.Thread(target=http.serve_forever, args=(.01,))
        thread.start()
        try:
            yield http
        finally:
            http.shutdown()
            thread.join()


def execute(server, tmp_path, *args, status=0):
    out = tmp_path / 'run'
    key = tmp_path / 'key'
    key.write_text('private-test-key\n')
    cli('--execute', '--base-url', server.url + '/v1', '--model', 'test', '--key-file', key,
        '--output', out, *args, status=status)
    assert all('private-test-key' not in f.read_text() for f in out.iterdir())
    return json.loads((out / 'summary.json').read_text()), [
        json.loads(line) for line in (out / 'turns.jsonl').read_text().splitlines()]


def test_preview_never_reads_credentials_or_contacts_endpoints(server, tmp_path):
    out = tmp_path / 'absent'
    plan = json.loads(cli('--workload', 'chat', '--base-url', server.url + '/v1', '--model', 'test',
                          '--metrics-url', server.url, '--key-file', tmp_path / 'missing', '--output', out,
                          '--rounds', '3'))
    assert not server.calls and not server.metrics_auth and not out.exists()
    assert [r['concurrency'] for r in plan['schedule']] == [1, 2, 4, 2, 4, 1, 4, 1, 2]
    assert all(r['measured_turns'] == 48 and r['warmup_turns'] == 4 * r['concurrency']
               for r in plan['schedule'])
    cli('--workload', 'chat', '--jobs', '2', '--concurrency', '4', status=2)


def test_independent_refills_free_worker_before_slowest_finishes(server, tmp_path):
    third_started = threading.Event()

    def answer(n, messages):
        if n == 3:  # Two warmups precede the measured requests.
            assert third_started.wait(3)
        if n == 5:
            third_started.set()
        return 'visible text'

    server.answer = answer
    result, rows = execute(server, tmp_path, '--workload', 'independent', '--concurrency', '2', '--jobs', '3')
    stats = result['levels'][-1]
    assert result['complete'] and stats['attempts'] == 3 and stats['output_tokens'] == 15
    assert stats['aggregate_output_tokens_per_second'] == pytest.approx(15 / stats['wall_s'])
    assert stats['max_chunk_gap_s'] is not None
    assert len({m[0]['content'].splitlines()[0] for m in server.calls}) == 5
    assert sum(r['warmup'] for r in rows) == 2


def test_chat_preserves_isolated_histories_and_scores_recall(server, tmp_path):
    def answer(n, messages):
        tag = re.search(r'rack-\w+', messages[0]['content'])[0]
        if len(messages) == 7:
            return 'incorrect' if n == 16 else tag
        return f'reply to {tag} at {len(messages)}'

    server.answer = answer
    result, rows = execute(server, tmp_path, '--workload', 'chat', '--jobs', '2', '--concurrency', '2')
    for messages in server.calls:
        tag = re.search(r'rack-\w+', messages[0]['content'])[0]
        for i in range(1, len(messages), 2):
            assert messages[i] == {'role': 'assistant', 'content': f'reply to {tag} at {i}'}
    stats = result['levels'][-1]['by_kind']['chat']
    assert stats['scored'] == 2 and stats['correct'] == 1
    assert stats['correct_per_minute'] == pytest.approx(60 / result['levels'][-1]['wall_s'])
    assert 'rack-' not in json.dumps(rows)
    for job in (0, 1):
        assert [r['turn'] for r in rows if not r['warmup'] and r['job'] == job] == [1, 2, 3, 4]


def test_partial_chat_stops_sweep_and_preserves_failed_turn(server, tmp_path):
    server.truncate = 6
    result, rows = execute(server, tmp_path, '--workload', 'chat', '--concurrency', '1', '2', status=1)
    assert not result['complete'] and len(server.calls) == 6
    assert rows[-2]['ok'] and not rows[-1]['ok'] and rows[-1]['turn'] == 2
    assert 'aggregate_output_tokens_per_second' not in result['levels'][-1]


def test_mismatch_stops_at_warmup(server, tmp_path):
    result, rows = execute(server, tmp_path, '--workload', 'independent', '--expected-deployment', 'other', status=1)
    assert not result['complete'] and len(server.calls) == 1
    assert rows[0]['warmup'] and rows[0]['error'] == 'deployment_mismatch'


@pytest.mark.parametrize('offset', [0, 1])
def test_context_sizes_before_generation_and_checks_actual_usage(server, tmp_path, offset):
    server.token_offset = offset
    result, rows = execute(server, tmp_path, '--workload', 'context', '--prompt-tokens', '4096',
                           '--jobs', '1', '--concurrency', '1', '--tokenizer-url', server.url + '/tokenize',
                           '--metrics-url', server.url + '/metrics', status=offset)
    assert server.tokenizer_auth and not any(server.tokenizer_auth)
    assert server.metrics_auth and not any(server.metrics_auth)
    assert 'num_requests_running' in (tmp_path / 'run/metrics-0.jsonl').read_text()
    if offset:
        assert not result['complete'] and rows[-1]['error'] == 'token_count_mismatch'
    else:
        assert result['complete'] and 4064 <= rows[-1]['prompt_tokens'] <= 4096


def test_mixed_reports_per_role_instead_of_pooling_interference(server, tmp_path):
    result, _ = execute(server, tmp_path, '--workload', 'mixed', '--concurrency', '1', '4', '--jobs', '4')
    for level in result['levels']:
        if not level['warmup']:
            assert {k: v['requests'] for k, v in level['by_kind'].items()} == {
                'analysis': 1, 'interactive': 1, 'code': 1, 'chat': 4}


@pytest.mark.parametrize('workload', ['tasks', 'synthesis'])
def test_parent_uses_actual_children_in_job_order_and_scores_separately(server, tmp_path, workload):
    def answer(n, messages):
        prompt = messages[0]['content']
        if 'Combine' in prompt:
            assert prompt.endswith('[4, 8]\n[99]')
            return '[[4, 8], [99]]'
        return '[4, 8]' if 'in [2, 1, 7, 4]' in prompt else '[99]'

    server.answer = answer
    result, _ = execute(server, tmp_path, '--workload', workload, '--concurrency', '2', '--jobs', '2')
    by_kind = result['levels'][-1]['by_kind']
    assert by_kind[workload]['correct'] == 1 and by_kind[workload]['scored'] == 2
    if workload == 'synthesis':
        assert by_kind['parent']['correct'] == 0 and len(server.calls) == 5
    else:
        assert 'parent' not in by_kind and len(server.calls) == 4
