#!/usr/bin/env python3
"""Pin mini Qwen's OMP capabilities from the additive Context Guard publication receipt."""
import argparse
import copy
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster.clients import profiles
from spark_cluster.gateway_node import write

ALIAS = 'local-qwen3-4b-mini'
PROVIDER = 'spark-context-guard'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('publication', type=Path)
    parser.add_argument('--backup-dir', type=Path, required=True)
    parser.add_argument('--models-file', type=Path, default=Path.home() / '.omp/agent/models.yml')
    args = parser.parse_args()
    route = json.loads(args.publication.read_text())['semantic_diff']['added'][ALIAS]
    registry = {'version': 1, 'routes': {ALIAS: route}}
    generated = profiles(registry, 'context-guard', 4010)['omp/models.yml']['providers'][PROVIDER]['models'][0]
    override = {key: generated[key] for key in ('contextWindow', 'maxTokens', 'supportsTools', 'reasoning', 'input', 'compat')}
    path = args.models_file
    raw = path.read_text()
    prior = yaml.safe_load(raw)
    wanted = copy.deepcopy(prior)
    overrides = wanted['providers'][PROVIDER]['modelOverrides']
    if overrides.get(ALIAS) == override:
        print('OMP override already matches the published route')
        return
    if ALIAS in overrides:
        raise ValueError('existing mini override differs; refusing to replace it')
    overrides[ALIAS] = override
    node = yaml.compose(raw)
    for key in ('providers', PROVIDER, 'modelOverrides'):
        [node] = [v for k, v in node.value if k.value == key]
    if node.flow_style:
        end = node.end_mark.index - 1
        if raw[end] != '}':
            raise ValueError('unexpected flow mapping ending')
        changed = raw[:end] + (', ' if node.value else '') + json.dumps(ALIAS) + ': ' + json.dumps(override) + raw[end:]
    else:
        start = node.start_mark.index
        changed = raw[:start] + ALIAS + ': ' + json.dumps(override) + '\n' + ' ' * node.start_mark.column + raw[start:]
    if yaml.safe_load(changed) != wanted:
        raise ValueError('refusing unrelated OMP configuration changes')
    args.backup_dir.mkdir(mode=0o700, exist_ok=False)
    write(args.backup_dir / 'models.yml.before', raw)
    if path.read_text() != raw:
        raise RuntimeError('OMP configuration changed during preparation')
    write(path, changed, path.stat().st_mode & 0o777)
    print(json.dumps({ALIAS: override}))


if __name__ == '__main__':
    main()
