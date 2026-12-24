#!/usr/bin/env python3
"""Enable the tested DeepSeek V4 thinking toggle in one existing OMP override."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster.config import read, validate_saved_plan
from spark_cluster.gateway_node import write
from spark_cluster.clients import deepseek_omp_override

SETTINGS = {
    'reasoning': True,
    'thinking': {'mode': 'effort', 'efforts': ['high'], 'defaultLevel': 'high', 'requiresEffort': False},
    'compat': {
        'supportsReasoningEffort': False,
        'disableReasoningOnToolChoice': False,
        'reasoningContentField': 'reasoning',
        'maxTokensField': 'max_tokens',
        'extraBody': {'chat_template_kwargs': {'thinking': False}},
        'whenThinking': {
            'requiresReasoningContentForToolCalls': True,
            'extraBody': {'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'high'}},
        },
    },
}


def merge(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict):
            if not isinstance(target.get(key, {}), dict):
                raise ValueError('expected mapping at ' + key)
            merge(target.setdefault(key, {}), value)
        else:
            target[key] = copy.deepcopy(value)


def update(text, provider, model, contract=None):
    wanted = copy.deepcopy(yaml.safe_load(text))
    overrides = wanted['providers'][provider]['modelOverrides']
    native = contract and contract.get('kind') == 'tensorfold'
    if native:
        # A new alias may be previewed without repointing the older Mia alias.
        target = overrides.setdefault(model, {})
        target.update(deepseek_omp_override(contract))
    else:
        target = overrides[model]
        merge(target, SETTINGS)
    node = yaml.compose(text)
    keys = ('providers', provider, 'modelOverrides') + (() if native else (model,))
    for key in keys:
        matches = [value for field, value in node.value if field.value == key]
        if len(matches) != 1: raise ValueError('expected exactly one existing OMP model override')
        node = matches[0]
    suffix = '' if node.flow_style else '\n' + ' ' * node.end_mark.column
    changed = text[:node.start_mark.index] + json.dumps(overrides if native else target) + suffix + text[node.end_mark.index:]
    if yaml.safe_load(changed) != wanted:
        raise ValueError('update would change unrelated OMP configuration')
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--saved-plan', type=Path, required=True)
    p.add_argument('--models-file', type=Path, default=Path.home() / '.omp/agent/models.yml')
    p.add_argument('--provider', default='spark-context-guard')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    plan = read(args.saved_plan); validate_saved_plan(plan)
    recipe = plan['recipe']
    if not (recipe.get('deepseek_v4') and recipe['kind'] == 'vllm' or
            recipe['kind'] == 'tensorfold' and recipe['alias'] == 'local-deepseek-v4-1-flash-1214-mia'):
        raise ValueError('this mapping requires a DeepSeek V4 vLLM or native Mia 1214 recipe')
    path = args.models_file.expanduser()
    previous = path.read_text()
    model = plan['recipe']['alias']
    contract = {**recipe, 'request_timeout_s': 3600} if recipe['kind'] == 'tensorfold' else recipe
    changed = update(previous, args.provider, model, contract)
    report = {'provider': args.provider, 'model': model, 'applied': False,
              'deployment_digest': plan['digest'], 'supported_thinking': ['off', 'high'],
              'scope': 'Selected OMP model contract and thinking fields only; provider, defaults and other models unchanged.'}
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    write(args.output / 'models.yml.preview', changed)
    if args.apply:
        write(args.output / 'models.yml.before', previous)
        if path.read_text() != previous: raise RuntimeError('OMP configuration changed during preflight')
        write(path, changed, path.stat().st_mode & 0o777)
        report.update(applied=True, unrelated_configuration_preserved=True,
                      configuration_sha256=hashlib.sha256(changed.encode()).hexdigest())
    write(args.output / 'update.json', json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__': main()
