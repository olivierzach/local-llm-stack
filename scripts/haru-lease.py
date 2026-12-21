"""Acquire and release the shared Spark GPU lease for one haru.service run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from spark_cluster import node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('reserve', 'verify', 'release'))
    args = parser.parse_args()
    invocation = os.environ.get('INVOCATION_ID')
    if not invocation:
        parser.error('start Haru with systemctl --user start haru.service')
    inventory = json.loads((ROOT / 'cluster/inventory.json').read_text())
    host, = (n for n in inventory['nodes'].values() if n['hostname'] == platform.node())
    owner = 'haru-' + invocation
    request = {'node': host, 'owner': owner, 'digest': hashlib.sha256(owner.encode()).hexdigest()}
    if args.action == 'verify':
        saved = node.reservation()
        if not saved or saved.get('phase') != 'workload' or saved.get('owner') != owner or saved.get('digest') != request['digest']:
            sys.exit('Haru has no matching GPU lease. Use systemctl --user start haru.service during a maintenance window.')
        return
    # ExecStopPost also runs if admission failed. Never release another job's lease.
    if args.action == 'release' and (node.reservation() or {}).get('owner') != owner:
        return
    node.main({**request, 'action': args.action + '-workload', 'min_available_mib': 16384})


if __name__ == '__main__':
    main()
