#!/usr/bin/env python3
"""Stage pinned source or build the CPU-only engine; never prepare or launch it.

Use --plan for offline command review. Build runs in the foreground so the caller
can supervise it; logs/status/identity stay in the dedicated mia-1214 root.
Explicit sync refuses a busy peer and never changes a different image tag.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

REPO = Path(__file__).resolve().parents[1]
REMOTE = r'''
set -euo pipefail
root=$1; action=$2; source_repo=$3; revision=$4; base=$5; tf_repo=$6; tf_ref=$7; image=$8
overlay=$9; peer=${10}; expected_host=${11}
test "$(hostname)" = "$expected_host"
mkdir -p "$root"
if [[ "$action" == status ]]; then
  for f in source.revision build.status image.id; do
    if [[ -f "$root/$f" ]]; then printf '%s: ' "$f"; cat "$root/$f"; fi
  done
  exit
fi
exec 9>"$root/engine.lock"
flock -w 10800 9
if [[ "$action" == sync ]]; then
  id=$(cat "$root/image.id")
  test "$(docker image inspect -f '{{.Id}}' "$image")" = "$id"
  test "$(docker image inspect -f '{{index .Config.Labels "local.mia.overlay"}}' "$image")" = "$overlay"
  ssh_opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes "$peer")
  ssh -n "${ssh_opts[@]}" 'test ! -e "$HOME/.local/state/local-llm-cluster/gpu.json" && test "$(df -BG --output=avail /home | tail -1 | tr -dc 0-9)" -gt 200' ||
    { echo "Peer reserved or insufficient Docker disk headroom; defer sync" >&2; exit 1; }
  old=$(ssh -n "${ssh_opts[@]}" "docker image ls --no-trunc --format '{{.ID}}' '$image'")
  if [[ -z "$old" ]]; then
    docker save "$image" | ssh "${ssh_opts[@]}" 'nice -n 15 ionice -c 3 docker load'
  else
    test "$old" = "$id" || { echo "Refusing to overwrite peer tag" >&2; exit 1; }
  fi
  test "$(ssh -n "${ssh_opts[@]}" "docker image inspect -f '{{.Id}}' '$image'")" = "$id"
  ssh -n "${ssh_opts[@]}" "printf '%s\\n' '$id' > '$root/image.id.tmp' && mv '$root/image.id.tmp' '$root/image.id'"
  exit
fi
if [[ "$action" == stage ]]; then
  if [[ ! -d "$root/source" ]]; then
    mkdir -p "$root/source.fetch"
    git -C "$root/source.fetch" init -q
    git -C "$root/source.fetch" -c fetch.fsckObjects=true fetch -q --depth 1 "$source_repo" "$revision"
    git -C "$root/source.fetch" checkout -q --detach FETCH_HEAD
    test "$(git -C "$root/source.fetch" rev-parse HEAD)" = "$revision"
    mv -T "$root/source.fetch" "$root/source"
  fi
  test "$(git -C "$root/source" rev-parse HEAD)" = "$revision"
  test -z "$(git -C "$root/source" status --porcelain --untracked-files=all)"
  printf '%s\n' "$revision" > "$root/source.revision"
  printf 'source staged: %s\n' "$root/source"
  exit
fi
# Do not source upstream config: local.sh is executable code and defaults point
# outside the staging root. Never invoke prepare.sh or asset/Engram generators.
test "$(git -C "$root/source" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$root/source" status --porcelain --untracked-files=all)"
test "$(docker info --format '{{.DefaultRuntime}}')" = runc
test "$(docker info --format '{{.Architecture}}')" = aarch64
exec > >(tee -a "$root/build.log") 2>&1
printf 'running\n' > "$root/build.status"
ctx=$(mktemp -d "$root/build.XXXXXXXX")
trap 'rc=$?; rm -rf -- "$ctx"; if (( rc )); then printf "failed:%s\n" "$rc" > "$root/build.status"; fi' EXIT
cp -r "$root/source/zig/." "$ctx/"
patch="$ctx/patches-upstream/0120-tokenize-parity.patch"
test ! -e "$patch"
printf '%s' '@OVERLAY@' | base64 -d > "$patch"
echo "$overlay  $patch" | sha256sum -c -
# Preserve upstream Dockerfile and patch ordering, including its -j4 compiler
# limit; cap the entire RUN cgroup at two CPUs and 12 GiB without swap.
# Legacy builder avoids starting a separate BuildKit service and has hard limits.
hash=$( (cat "$ctx"/patches-upstream/*.patch; cat "$ctx/Dockerfile";
  echo "$tf_repo $tf_ref zig-0.17.0 9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8 $base") | sha256sum | cut -c1-12)
if docker image inspect "$image" >/dev/null 2>&1; then
  test "$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")" = "$revision"
  test "$(docker image inspect --format '{{index .Config.Labels "tf.hash"}}' "$image")" = "$hash"
else
  DOCKER_BUILDKIT=0 nice -n 15 ionice -c 3 docker build \
    --cpu-period 100000 --cpu-quota 200000 --cpu-shares 128 \
    --memory 12g --memory-swap 12g --platform linux/arm64 \
    --build-arg "BASE_IMAGE=$base" --build-arg "TF_REPO=$tf_repo" \
    --build-arg "TF_REF=$tf_ref" --build-arg "IMAGE_HASH=$hash" \
    --label "org.opencontainers.image.revision=$revision" \
    --label "org.opencontainers.image.source=$source_repo" \
    --label "local.mia.base=$base" --label "local.mia.overlay=$overlay" \
    -t "$image" -f "$ctx/Dockerfile" "$ctx"
fi
test "$(docker image inspect --format '{{index .Config.Labels "local.mia.overlay"}}' "$image")" = "$overlay"
docker image inspect --format '{{.Id}}' "$image" > "$root/image.id.tmp"
grep -Eq '^sha256:[0-9a-f]{64}$' "$root/image.id.tmp"
mv "$root/image.id.tmp" "$root/image.id"
docker image inspect --format '{{json .Config}}' "$image" > "$root/image.config.json"
printf 'complete\n' > "$root/build.status"
cat "$root/image.id"
'''


def command(node, action, inventory, lock):
    entry = inventory["nodes"][node]
    root = str(Path(entry["cache"]).parent / "mia-1214/releases" / lock["source"]["revision"])
    args = [root, action, lock["source"]["repository"], lock["source"]["revision"],
            lock["base"]["registry"], lock["tensorfold"]["repository"],
            lock["tensorfold"]["revision"], lock["images"][0]["tag"],
            lock["overlay"]["sha256"], inventory["nodes"]["66f1"]["ssh"], entry["hostname"]]
    return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", entry["ssh"],
            "nice -n 15 ionice -c 3 bash -s -- " + shlex.join(args)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["stage", "build", "sync", "status"])
    parser.add_argument("--node", choices=["e8f1", "66f1", "both"], default="both")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    inventory = json.loads((REPO / "cluster/inventory.json").read_text())
    lock = json.loads((REPO / "cluster/deepseek-mia-1214-images.lock.json").read_text())
    if args.action in ("build", "sync") and args.node != "e8f1":
        parser.error("build and sync require --node e8f1")
    patch = (REPO / lock["overlay"]["path"]).read_bytes()
    if hashlib.sha256(patch).hexdigest() != lock["overlay"]["sha256"]:
        parser.error("TensorFold tokenizer patch does not match the image lock")
    script = REMOTE.replace("@OVERLAY@", base64.b64encode(patch).decode())
    nodes = ["e8f1", "66f1"] if args.node == "both" else [args.node]
    for node in nodes:
        cmd = command(node, args.action, inventory, lock)
        if args.plan:
            print(json.dumps({"node": node, "command": cmd, "stdin": script}))
        else:
            subprocess.run(cmd, input=script, text=True, check=True)


if __name__ == "__main__":
    main()
