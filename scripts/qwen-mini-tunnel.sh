#!/bin/bash
# launchd owns this foreground SSH process; no daemon or SSH policy changes.
set -euo pipefail
available=$(df -Pk / | awk 'NR == 2 {print $4}')
if (( available < 5 * 1024 * 1024 )); then
  echo 'Refusing mini transport: less than 5 GiB disk available' >&2
  exit 75
fi
if [[ $(sysctl -n kern.memorystatus_vm_pressure_level) == 4 ]]; then
  echo 'Refusing mini transport: critical memory pressure' >&2
  exit 75
fi
host=spark-66f1-wired
socket=/home/statsparrot/projects/local-llm-stack/data/context-guard-routes/qwen-mini/worker.sock
# Only remove this transport's stale Unix socket. launchd serializes the job.
/usr/bin/ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 "$host" \
  "python3 -c 'import os, pathlib, stat; p=pathlib.Path(\"$socket\"); s=p.lstat() if p.exists() else None; assert s is None or (stat.S_ISSOCK(s.st_mode) and s.st_uid == os.getuid()); p.unlink(missing_ok=True)'"
exec /usr/bin/ssh -NT -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o ExitOnForwardFailure=yes -o ConnectTimeout=10 \
  -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -o ForwardAgent=no -o RequestTTY=no \
  -R "$socket:127.0.0.1:8765" "$host"
