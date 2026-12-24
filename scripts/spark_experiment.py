"""Client-only experiments for benchmark-spark-inference.py. Preview unless explicitly executed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import runpy
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

import requests

ROOT = Path(__file__).resolve().parents[1]


JOBS = {'independent': 48, 'chat': 12, 'context': 4, 'mixed': 12, 'tasks': 8, 'synthesis': 4}
MIX = ('analysis', 'interactive', 'code', 'chat')
TOPICS = ('caching', 'routing', 'batching', 'monitoring', 'rollbacks', 'failover')


def options(argv):
    p = argparse.ArgumentParser(prog='benchmark-spark-inference.py experiment', description=__doc__,
                                allow_abbrev=False)
    p.add_argument('--workload', choices=JOBS, required=True)
    p.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4])
    p.add_argument('--jobs', type=int, help='Whole jobs per level, not requests per worker')
    p.add_argument('--rounds', type=int, default=1, help='Rotate level order each round')
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--request-timeout', type=int, default=180)
    p.add_argument('--prompt-tokens', type=int, help='Context workload: target templated input length')
    p.add_argument('--execute', action='store_true', help='Send traffic instead of printing the offline plan')
    p.add_argument('--model')
    p.add_argument('--base-url', help='OpenAI-compatible API root ending in /v1')
    p.add_argument('--key-file', type=Path)
    p.add_argument('--expected-deployment', help='Require this X-Spark-Deployment on every stream')
    p.add_argument('--tokenizer-url', help='Context only: matching backend /tokenize endpoint, no key sent')
    p.add_argument('--metrics-url', action='append', default=[], help='Optional Prometheus exporter, no key sent')
    p.add_argument('--output', type=Path, help='New evidence directory')
    a = p.parse_args(argv)
    if a.jobs is None:
        a.jobs = JOBS[a.workload]
    if not (1 <= a.jobs <= 256 and 1 <= a.rounds <= 10 and 2 <= a.max_tokens <= 4096
            and 1 <= a.request_timeout <= 1800 and len(set(a.concurrency)) == len(a.concurrency)
            and all(1 <= c <= min(32, a.jobs) for c in a.concurrency)):
        p.error('invalid bounds: jobs 1..256, distinct concurrency 1..min(jobs,32), rounds 1..10, '
                'max tokens 2..4096, timeout 1..1800')
    if a.workload == 'mixed' and a.jobs % len(MIX):
        p.error('mixed requires complete groups of four jobs')
    if a.workload == 'context':
        if not 256 <= (a.prompt_tokens or 0) <= 131072 or a.jobs > 64:
            p.error('context requires --prompt-tokens 256..131072 and at most 64 jobs')
        if a.execute and not a.tokenizer_url:
            p.error('context execution requires --tokenizer-url')
    elif a.prompt_tokens is not None or a.tokenizer_url:
        p.error('only context uses --prompt-tokens and --tokenizer-url')
    if a.execute and not (a.model and a.base_url and a.output):
        p.error('--execute requires --model, --base-url and --output')
    for url in [a.base_url, a.tokenizer_url, *a.metrics_url]:
        if url is not None:
            parts = urlsplit(url)
            if (parts.scheme not in ('http', 'https') or not parts.hostname or parts.username is not None
                    or parts.query or parts.fragment):
                p.error('use HTTP(S) endpoints without credentials, queries or fragments')
    if a.base_url and not a.base_url.rstrip('/').endswith('/v1'):
        p.error('--base-url must end in /v1')
    return a


def kind(workload, i):
    return MIX[i % len(MIX)] if workload == 'mixed' else workload


def schedule(a):
    def turns(n):
        return sum(4 if kind(a.workload, i) == 'chat' else 1 for i in range(n))

    for r in range(a.rounds):
        offset = r % len(a.concurrency)
        for c in a.concurrency[offset:] + a.concurrency[:offset]:
            yield {'round': r + 1, 'concurrency': c, 'warmup_turns': turns(c),
                   'measured_turns': turns(a.jobs) + int(a.workload == 'synthesis')}


def fixture(workload, i):
    """One isolated job: user turns, optional expected final answer, optional input count."""
    nonce = uuid.uuid4().hex
    prefix = nonce + '\n'
    topic = TOPICS[i % len(TOPICS)]
    if workload == 'chat':
        tag = 'rack-' + nonce[:10]
        return [prefix + f'Remember my asset tag {tag}. Propose two improvements to {topic}.',
                'Which of those two would you try first and why?',
                'Give one concrete test for your recommendation.',
                'What was my original asset tag? Reply with only the exact tag.'], tag, None
    if workload in ('tasks', 'synthesis'):
        values = [i + 2, i * 3 + 1, i + 7, i * 2 + 4]
        target = [v * 2 for v in values if v % 2 == 0]
        return [prefix + f'What does Python print? Return only the JSON array.\n'
                f'print([v * 2 for v in {values} if v % 2 == 0])'], target, None
    if workload == 'interactive':
        return [prefix + f'In one sentence, what is the purpose of {topic}?'], None, None
    if workload == 'code':
        return [prefix + 'Implement a thread-safe LRU cache with TTL and comprehensive Python tests.'], None, None
    if workload == 'analysis':
        trace = ''.join(f'worker={j % 8} request={j} latency_ms={j % 11 + 90 * (j % 8 == 3)}\n'
                        for j in range(1024))
        return [prefix + trace + 'Which worker has unusually high latency? Explain with examples.'], None, None
    return [prefix + 'A compute node can run its own workload or join a distributed deployment.\n' * 32
            + f'Explain the tradeoffs for {topic} in detail with concrete examples.'], None, None


def prepare(a, n):
    if a.workload != 'context':
        return [fixture(kind(a.workload, i), i) for i in range(n)]
    # Use the same templated-input sizing as the raw-backend serving profiler.
    size = runpy.run_path(str(ROOT / 'scripts/profile-spark-serving.py'))['sized_prompt']
    with requests.Session() as session:
        session.trust_env = False

        def count(text):
            response = session.post(a.tokenizer_url, json={'model': a.model, 'add_generation_prompt': True,
                                    'messages': [{'role': 'user', 'content': text}]},
                                    timeout=60, allow_redirects=False)
            response.raise_for_status()
            tokens = response.json()['count']
            if type(tokens) is not int or tokens <= 0:
                raise ValueError('invalid tokenizer count')
            return tokens

        jobs = []
        for _ in range(n):
            prompt, actual = size(count, a.prompt_tokens, uuid.uuid4().hex)
            jobs.append(([prompt], None, actual))
        return jobs


def matches(text, target):
    if isinstance(target, str):
        return text.strip() == target
    try:
        return json.loads(text) == target
    except json.JSONDecodeError:
        return False


def sample_metrics(url, index, directory, stop):
    """Retain labelled samples; don't sum unrelated replicas or infer missing metrics."""
    with requests.Session() as session, (directory / f'metrics-{index}.jsonl').open('x') as log:
        session.trust_env = False
        while not stop.is_set():
            row = {'time': time.time()}
            try:
                response = session.get(url, timeout=3, allow_redirects=False)
                response.raise_for_status()
                row['samples'] = [line for line in response.text.splitlines()
                                  if line.startswith(('vllm:', 'tensorfold:', 'DCGM_FI_DEV_'))]
            except requests.RequestException as exc:
                row['error'] = type(exc).__name__
            print(json.dumps(row), file=log, flush=True)
            stop.wait(1)


def phase(a, level, warmup, key, measure, log):
    c = level['concurrency']
    jobs = prepare(a, c if warmup else a.jobs)
    lock = threading.Lock()
    failed = threading.Event()
    records = []

    def worker(i, role, job):
        prompts, target, expected_tokens = job
        history = []
        for turn, prompt in enumerate(prompts, 1):
            if failed.is_set():
                return
            history.append({'role': 'user', 'content': prompt})
            row = {'round': level['round'], 'concurrency': c, 'warmup': warmup, 'job': i,
                   'kind': role, 'turn': turn, 'started_at': time.time(), 'ok': False}
            started = time.monotonic()
            try:
                result = measure(a.base_url.rstrip('/'), key, a.model, prompt, a.max_tokens,
                                 a.request_timeout, capture_text=target is not None, messages=history,
                                 deadline_s=a.request_timeout)
                text = result.pop('text', '')
                result.pop('context_headers', None)
                row.update(result)
                if a.expected_deployment and result['deployment_digest'] != a.expected_deployment:
                    row['error'] = 'deployment_mismatch'
                elif expected_tokens is not None and result['prompt_tokens'] != expected_tokens:
                    row['error'] = 'token_count_mismatch'
                elif result['finish_reason'] not in ('stop', 'length'):
                    row['error'] = 'unexpected_finish'
                else:
                    row['ok'] = True
                    if turn == len(prompts) and target is not None:
                        row['correct'] = matches(text, target)
            except (requests.RequestException, RuntimeError, ValueError, KeyError) as exc:
                row['elapsed_s'] = time.monotonic() - started
                row['error'] = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                if isinstance(exc, requests.HTTPError):
                    row['http_status'] = exc.response.status_code
            if not row['ok']:
                failed.set()
            with lock:
                records.append(row)
                print(json.dumps(row), file=log, flush=True)
            if not row['ok']:
                return
            if turn < len(prompts):
                history.append({'role': 'assistant', 'content': text})
        if role == 'synthesis':
            return text

    began_at = time.time()
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=c) as pool:
        children = list(pool.map(lambda i: worker(i, kind(a.workload, i), jobs[i]), range(len(jobs))))
    if a.workload == 'synthesis' and not warmup and not failed.is_set():
        prompt = (uuid.uuid4().hex + '\nCombine the following worker replies in order into one JSON '
                  'array of arrays. Return only JSON.\n' + '\n'.join(children))
        worker(len(jobs), 'parent', ([prompt], [job[1] for job in jobs], None))
    return records, began_at, time.monotonic() - start


def report(rows, elapsed, summarize):
    good = [r for r in rows if r['ok']]
    result = {'attempts': len(rows), 'failed': len(rows) - len(good), 'wall_s': elapsed}
    if not good or result['failed']:
        return result  # Never credit a partially completed level with a speedup.
    result.update(summarize(good, elapsed))
    result['input_tokens'] = sum(r['prompt_tokens'] for r in good)
    if all(r['cached_prompt_tokens'] is not None for r in good):
        result['cached_input_tokens'] = sum(r['cached_prompt_tokens'] for r in good)
    result['latency_p95_s'] = sorted(r['elapsed_s'] for r in good)[math.ceil(.95 * len(good)) - 1]
    result['max_chunk_gap_s'] = max((r['max_chunk_gap_s'] for r in good if r['max_chunk_gap_s'] is not None),
                                    default=None)
    for role in sorted({r['kind'] for r in good}):
        group = [r for r in good if r['kind'] == role]
        stats = {'requests': len(group), 'median_latency_s': statistics.median(r['elapsed_s'] for r in group)}
        if role == 'chat':
            for turn in (1, 4):
                stats[f'turn_{turn}_median_ttft_s'] = statistics.median(r['ttft_s'] for r in group if r['turn'] == turn)
        scored = [r['correct'] for r in group if 'correct' in r]
        if scored:
            stats.update(scored=len(scored), correct=sum(scored), correct_per_minute=60 * sum(scored) / elapsed)
        result.setdefault('by_kind', {})[role] = stats
    return result


def run(argv, measure, summarize):
    a = options(argv)
    plan = {'workload': a.workload, 'jobs': a.jobs, 'max_tokens': a.max_tokens,
            'prompt_tokens': a.prompt_tokens, 'request_timeout': a.request_timeout,
            'model': a.model, 'expected_deployment': a.expected_deployment, 'schedule': list(schedule(a))}
    if not a.execute:
        print(json.dumps({'preview': True, **plan}, indent=2))
        return 0

    sys.path.insert(0, str(ROOT / 'tools'))
    from spark_cluster.cli import save_json

    key = a.key_file.read_text().strip() if a.key_file else None
    a.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    summary = a.output / 'summary.json'
    result = {**plan, 'complete': False, 'levels': [], 'base_url': a.base_url,
              'metrics_urls': a.metrics_url, 'tokenizer_url': a.tokenizer_url}
    save_json(summary, result)
    stop = threading.Event()
    with (a.output / 'turns.jsonl').open('x') as log, ThreadPoolExecutor(max_workers=len(a.metrics_url) or 1) as pool:
        samplers = [pool.submit(sample_metrics, url, i, a.output, stop) for i, url in enumerate(a.metrics_url)]
        try:
            for level in plan['schedule']:
                for warmup in (True, False):
                    rows, started, elapsed = phase(a, level, warmup, key, measure, log)
                    stats = {**level, 'started_at': started, 'warmup': warmup, **report(rows, elapsed, summarize)}
                    result['levels'].append(stats)
                    save_json(summary, result)
                    print(json.dumps(stats), flush=True)
                    if stats['failed']:
                        return 1
        finally:
            stop.set()
            for sampler in samplers:
                sampler.result()
    result['complete'] = True
    save_json(summary, result)
    return 0
