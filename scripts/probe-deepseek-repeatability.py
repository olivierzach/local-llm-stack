#!/usr/bin/env python3
"""Regression probe for observed first-token answer flips; not a quality benchmark."""
import argparse
import json
from pathlib import Path
import sys
import time

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--saved-plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=20)
    args = parser.parse_args()
    sys.path.insert(0, str(args.controller.resolve() / 'tools'))
    from spark_cluster.cli import save_json
    from spark_cluster.config import is_deepseek, read, validate_saved_plan
    plan = read(args.saved_plan)
    validate_saved_plan(plan)
    if not is_deepseek(plan['recipe']) or args.output.exists() or not 10 <= args.trials <= 100:
        parser.error('requires a DeepSeek plan, fresh output file, and 10..100 trials')
    native = plan['recipe']['kind'] == 'tensorfold'
    base = plan['endpoint']['base_url']
    payload = {
        'model': plan['recipe']['alias'], 'temperature': 0, 'seed': 0, 'max_tokens': 1,
        **({'return_token_ids': True} if native else {'logprobs': True, 'top_logprobs': 5}),
        'messages': [
            {'role': 'system', 'content': 'Your final answer must contain only the integer result. Do not include an equation, label, explanation, or markdown.'},
            {'role': 'user', 'content': 'Calculate 17 multiplied by 19.'}],
        'chat_template_kwargs': {'thinking': False, 'reasoning_effort': 'high'},
    }
    report = dict(complete=False, passed=False, deployment_digest=plan['digest'],
                  started_at=time.time(), request=payload, expected='323', records=[],
                  scope='Identical sequential first-token requests with fixed seed; no speculation-generated continuation. Does not establish general model quality or numerical determinism.')
    save_json(args.output, report)
    session = requests.Session()
    session.trust_env = False
    try:
        if native:
            # CUDA's DeepSeek lane returns emitted IDs, not logprob rows. Compare
            # the actual first token with an independent raw tokenizer request.
            encoded = session.post(base.removesuffix('/v1') + '/tokenize', json={
                'model': payload['model'], 'prompt': report['expected'], 'add_special_tokens': False}, timeout=30)
            encoded.raise_for_status()
            expected_ids = encoded.json()['tokens']
            if len(expected_ids) != 1 or type(expected_ids[0]) is not int:
                raise RuntimeError('regression answer must encode to one token')
            report['expected_token_ids'] = expected_ids
        for trial in range(args.trials):
            response = session.post(base + '/chat/completions', json=payload, timeout=120)
            response.raise_for_status()
            result = response.json()
            choice = result['choices'][0]
            answer = choice['message'].get('content')
            usage = result.get('usage') or {}
            if native:
                ids = result['tensorfold']['token_ids']
                matches = ids == expected_ids
                evidence = {'token_ids': ids}
            else:
                token_logs = (choice.get('logprobs') or {}).get('content') or []
                matches = len(token_logs) == 1 and token_logs[0]['token'] == answer
                evidence = {'logprobs': choice.get('logprobs')}
            passed = answer == report['expected'] and usage.get('completion_tokens') == 1 and matches
            record = dict(trial=trial, answer=answer, passed=passed, usage=usage,
                          finish_reason=choice.get('finish_reason'), **evidence)
            report['records'].append(record)
            save_json(args.output, report)
            print(json.dumps({'trial': trial, 'answer': answer, 'passed': passed}), flush=True)
        report['passed'] = all(r['passed'] for r in report['records'])
        report['complete'] = report['passed']
        if not report['passed']:
            raise RuntimeError('repeated first-token regression failed; do not publish this deployment')
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        session.close()
        report['ended_at'] = time.time()
        save_json(args.output, report)


if __name__ == '__main__':
    main()
