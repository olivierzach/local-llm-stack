#!/usr/bin/env bash
# CPU-only, bounded staging. Invoke on e8f1 after copying this script,
# stage-mia-1214-weights.py and both manifests into $R/staging/.
set -euo pipefail
R=/home/statsparrot/projects/local-llm-stack/data/mia-1214
S=$R/staging
[[ $(hostname) == spark-e8f1 ]] || { echo 'Run the pair staging pipeline on spark-e8f1' >&2; exit 1; }
[[ ! -L $R && ! -L $S && ! -L $R/weights-pipeline.lock && ! -L $R/weights-stage.pid ]] || exit 1
exec 9>"$R/weights-pipeline.lock"
flock -n 9
printf '%s\n' "$$" >"$R/weights-stage.pid"
trap 'status=$?; printf "weights-pipeline-exit=%s\n" "$status"' EXIT
stage=(python3 "$S/stage-mia-1214-weights.py" --root "$R" --workers 8 --rate-mib 0 --verify-mib 64 --reserve-gib 384 --max-seconds 43200)
model=$S/deepseek-v41-1214-exl3.json
engram=$S/deepseek-v41-1214-engram-source.json
# Check each host before starting. The Engram phase checks headroom again after
# the model phase; the source's initial free space must fit both plus reserve.
python3 - "$R" "$model" "$engram" <<'PY'
import json, shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
remaining = 0
for kind, filename in zip(('model', 'engram-source'), sys.argv[2:]):
    for name, entry in json.loads(Path(filename).read_text())['files'].items():
        path = root / kind / name
        partial = path.with_name(path.name + '.partial')
        if not path.exists():
            remaining += max(0, entry['size'] - (partial.stat().st_size if partial.exists() else 0))
free = shutil.disk_usage(root).free
reserve = 384 * 1024**3
if free < remaining + reserve:
    raise SystemExit(f'Insufficient source capacity: free={free}, remaining={remaining}, reserve={reserve}')
print(json.dumps({'phase': 'pair-capacity-approved', 'source_free_bytes': free,
                  'remaining_bytes': remaining, 'reserve_bytes': reserve}), flush=True)
PY
peer_stage="ionice -c 3 python3 '$S/stage-mia-1214-weights.py' --root '$R' --kind model --manifest '$model' --reserve-gib 384 --verify-mib 64 --max-seconds 43200"
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes spark-66f1-wired "$peer_stage --capacity-only"
"${stage[@]}" --kind model --manifest "$model"
# The verified model is immutable while Engram downloads into a separate tree.
# Keep the pipeline lock until both branches exit, even if one fails.
(
  ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes spark-66f1-wired "$peer_stage --capacity-only"
  peer_kib=$((500 * 1024))
  echo "phase=peer-copy rate_limit_kib_s=$peer_kib"
  timeout --signal=TERM --kill-after=30s 43200 \
    rsync -rlt --no-links --partial-dir=.rsync-partial --bwlimit="$peer_kib" \
    --exclude='*.partial' --exclude='.rsync-partial/' \
    --rsync-path="flock -n '$R/weights.lock' ionice -c 3 nice -n 19 rsync" \
    -e 'ssh -o BatchMode=yes -o StrictHostKeyChecking=yes' \
    "$R/model/" "spark-66f1-wired:$R/model/"
  ssh -n -o BatchMode=yes -o StrictHostKeyChecking=yes spark-66f1-wired "$peer_stage --verify"
) &
peer_pid=$!
engram_rc=0
"${stage[@]}" --kind engram-source --manifest "$engram" || engram_rc=$?
wait "$peer_pid"
if (( engram_rc )); then exit "$engram_rc"; fi
echo 'phase=pair-complete gpu_access=false'
