# Relocation recovery: existing two-Spark Mia installation

The **2026-11-11** relocation audit below covered source and records, not
a live host check or cold-boot qualification. For a physical move, consult
the station's private packing and network guide before restoring service.
Do not reinstall an intact installation.

## Mini boot coordinator: 1214 only

`scripts/deepseek-boot-guard.py` watches the approved **TensorFold 1214** service,
not the historical 512K/K5 installation described below. It pins the complete
saved `data/cluster/image152-ahQNbTlW/start-e8f1/plan.json` for Mia v1.5.2,
the controller's node code, recovery helper, runtime identity, local image and gateway probe.
The prior `data/cluster/recover-1214-20261216T064601-Sl5ETSkq/restored/plan.json`
belongs to the previous release, not the current boot target.
Preserve these files. A new model, changed worker IDs or a different controller
requires review; never edit hashes or reservation records to bypass a block.
The coordinator does not pull images, publish routes or change restart policies.

Operational commands, from `/Users/statsparrot/projects/local-llm-stack`:

```sh
# Install/load the bounded observer in the existing logged-in Mini GUI session.
.venv/bin/python scripts/deepseek-boot-guard.py install
# Requires both healthy workers and vision; performs real Context Guard calls.
.venv/bin/python scripts/deepseek-boot-guard.py arm
.venv/bin/python scripts/deepseek-boot-guard.py status
# REQUIRED before a planned model stop, host shutdown or maintenance:
.venv/bin/python scripts/deepseek-boot-guard.py pause
# Re-arm after authorized recovery has restored the exact healthy deployment.
.venv/bin/python scripts/deepseek-boot-guard.py arm
```

`pause` is durable, including across Mini/Spark reboots. It does **not** stop a
service; obtain normal stop authority and follow the exact-plan procedure below.
Do not remove its state to reset a failure. An in-progress attempt holds the local
lock; a busy pause command has not paused anything, so do not proceed with a
planned stop. Resolve/finish that attempt first.

The LaunchAgent is `local.llm-stack.deepseek-boot-guard`, with `RunAtLoad`,
60-second observations and **no KeepAlive**. It requires the Mini user's GUI
login (including FileVault unlock where applicable), the existing noninteractive
SSH key/known-host configuration, both Sparks' Docker and user managers, and the
preserved packet/environment. No sudo, automatic login, key substitution or
user-login bypass is installed. Both Spark user managers currently use linger;
this does not bypass Mini login or guarantee SSH credentials after reboot.

Routine healthy checks are observational. On a changed kernel boot ID on
**either** Spark, both recorded workers must have failed (nonzero exit, no
Docker OOM flag). Same-boot worker exits disarm the guard. Missing or different
reservations, a still-running worker, a clean exit or an ambiguous sidecar
block startup. The guard never starts an absent deployment from an empty slot.
Use `pause` before any maintenance, even a planned reboot.

Two matching admission observations at least 45 seconds apart must establish
both RoCE links, peer reachability, current per-host GIDs, exact owners and
runtime, free ports, GPU admission, idle speech, cache and memory readiness.
An idle, unloaded 66f1 speech gateway or the healthy, idle original vision
sidecar can stay up. A busy GPU or research window blocks recovery. No memory
reclaim, forced termination or automatic speech unload is authorized.

A durable attempt fence precedes mutations. Normally the same exited container
IDs restart, follower first, then coordinator with its vision sidecar. Only for
a changed GID can an **already exited**, recorded 1214 worker be replaced:
retain its log tail privately on that Spark, remove just the old ID without
force or volume deletion, and recreate the worker with the current GID. A race
or partial replacement requires manual review; the GPU reservation stays held.
A failed attempt is never automatically repeated. A second outage within an
hour of success disarms recovery. After manual repair, explicitly arm again.

Health alone is not acceptance. The Mini checks real text, streaming, automatic
and streamed tool calls and tool-result continuation on `10.10.10.2:4010`,
requiring the approved deployment digest. Changed blocks and recovery are
reported through macOS notifications and the system log. Inspect
`~/.local/state/deepseek-boot-guard/status.json`, its `attempts/` receipts and
`launchctl print gui/$(id -u)/local.llm-stack.deepseek-boot-guard`. A healthy
arm validates the live service, not an actual reboot or unattended login.

**Historical 512K instructions follow. Do not run them against 1214.**

## 1. Select the actual deployment, not an older runbook

The latest checked local service record is `logs/pr-checks/20261111-merge-refresh/service-preservation.json`: both named Mia containers were unchanged and inference health returned HTTP 200 in that earlier operation. The November 1 promotion's `closure.json` says `promoted: true`, with no restoration errors. These are dated records, not present reachability.

| Recovery identity | Recorded value |
|---|---|
| Owner | `deepseek-tp2-mia-512k-e8f1-d0d964379529` |
| Full plan digest | `d0d9643795291234c6ca9f45825b3646b8b771728f017a2c27531381dad97327` |
| Saved plan on Mini | `/Users/statsparrot/projects/local-llm-stack/logs/mia-k5-strict-1793510523600-promotion/candidate-up/plan.json` |
| Manifest / recipe in canonical source | `cluster/deployments/deepseek-tp2-mia-512k-e8f1.json` / `cluster/recipes/deepseek-v4-0731-512k-mia.json` |
| Both Spark controller releases at promotion | `/home/statsparrot/projects/local-llm-stack-cluster/releases/dc90e0313f70bd0c4ad7f3ed5998ee503c55451c` |
| Model / revision | `deepseek-ai/DeepSeek-V4-Flash-0731` / `7872f01b1d1fe23eabc4c98b48bffcef5a386062` |
| Image | `ghcr.io/anemll/dspark-vllm-gx10@sha256:a83948492cf13df455170fb42885f5ef4db54fefe0feff0f841ecbff464ac9d8` |
| Service | e8f1 coordinator, 66f1 worker; TP2; backend `http://10.10.20.2:8124/v1`; master port `29544` |
| Client | `local-deepseek-v4-flash-mia` through `http://10.10.10.2:4010/v1` |
| Limits | 524,288 context; 8,192 output; one sequence; 0.78 GPU-memory fraction; BF16 expert activations, FP8 KV; DSpark K=5; 8,192 prefill budget; async scheduling; text/tools/streaming, **no vision** |

Preserve the entire promotion directory privately, including the two qualification evidence trees, publication receipts, controller bundle, installed-release record and OMP context update. The saved plan's initial `endpoint.ready: false` is rendered intent, not a current health verdict; successful startup writes separate `endpoint.json` and acceptance evidence.

**Superseded instructions:** October 17 GLM `54723…`, later GLM `320213…`, October 29 Mia 1M/K2 `fd91…`, and the isolated `local-llm-stack-mia-lane` recovery source are historical. Do not run their down/up, route-publication or source-restoration blocks against the 512K deployment. The two station outage runbooks retain useful network/client procedures but hard-code old model identity. The canonical README's generic `make up` is a different single-node deployment, not recovery. Even `make deepseek-tp-up` defaults to **eugr** unless `DEEPSEEK_TP_RUNTIME=mia` is explicit.

The Mini's `/Users/statsparrot/projects/local-llm-stack-cluster/current` resolves locally to older `releases/65b05d5503e6ffefd2f07d07ebe86333917d5086`; it is **not** proof of the Spark release or the intended Mia implementation. `local-llm-stack-recovery` is a separate older documentation/source variant, not a production selection mechanism. Do not change release pointers to make documentation agree. Use the canonical source below only after the exact-plan comparison passes; if dependencies/source are missing, preserve state and recover the matching complete source, not individual modules.

## 2. Preserve storage and credentials before packing

Both nodes need their own existing NVMe, cached checkpoint, pinned image and NCCL library. The saved Compose plan binds:

- `/home/statsparrot/projects/local-llm-stack/data/huggingface` read-only at `/cache` (retain symlink targets and all shards).
- `/home/statsparrot/projects/local-llm-stack/data/runtime-libraries/nccl/fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0/libnccl.so.2` read-only into the runtime.
- Existing external Docker runtime-cache volumes named in `candidate-up/plan.json`; these are local Docker volumes, **not an external USB backup**.

Preserve `/home/statsparrot/.local/state/local-llm-cluster` (ownership/reservations, gateway configuration, experiments/evidence), installed controller releases/state, source including uncommitted changes, Compose application data and `~/tts-service`. Preserve Mini ignored `logs/` and `data/`, its working controller environment, SSH configuration/known-hosts and privately held credentials. A Git clone does not restore these.

Secret locations only: Spark `local-llm-stack/.env`, gateway `~/.local/state/local-llm-cluster/gateway/api-key`, TTS `~/tts-service/{service.env,token}`; Mini `~/.ssh/id_ed25519_vector_bucket_spark`, `~/.omp/agent/models.yml`, Fam-Chat production state/registry. Recover through the existing password manager, authenticated local account or approved console public-key enrollment; never disable SSH checking or generate substitute API credentials during a move.

Follow the station [backup gates and exact export/restore commands](../../spark-station-ops/backups.md). Logical PostgreSQL exports and SQLite online backups must finish while their services/data are available. Never copy live PostgreSQL files as a backup. Prometheus history needs a separate supported snapshot/quiesced copy if required. Existing selected backups deliberately exclude bulk HF caches and virtualenvs: that is **not an offline bare-disk restoration kit**. Without internet, retain the current working disks/images/dependencies or independently prepare and verify all required offline artifacts before shutdown. Do not assume a drive, UPS, schedule or first successful restore exists.

## 3. Establish identity and exact inputs

**Mini Terminal; future read-only network/status commands:** first complete station power, disk, network and trusted-SSH checks. No inference is issued by these commands. Both nodes must be reachable; inspect JSON, not just the exit code.

```sh
cd /Users/statsparrot/projects/spark-station-ops
python3 bin/services.py
cd /Users/statsparrot/projects/local-llm-stack
.venv/bin/python scripts/sparkctl status --saved-plan logs/mia-k5-strict-1793510523600-promotion/candidate-up/plan.json
.venv/bin/python scripts/sparkctl doctor
```

Require the exact owner/digest above and account for every other job/lease/reservation before disruptive work. `healthy: false` does not authorize removal; an unreachable node is unknown, not released. If already healthy, leave the model alone and proceed to client acceptance. If a newer legitimate owner exists, stop here and recover its matching source/receipts with that owner; do not force this dated deployment.

**Mini, dedicated Bash shell; local receipt writes only.** Use for an authorized planned stop or recovery. Keep this shell open; stop at any error. This compares the current rendered recipe against the recorded promoted plan before anything is stopped. Source/inventory must remain frozen during the attempt.

```sh
/bin/bash
set -eu
umask 077
cd /Users/statsparrot/projects/local-llm-stack
export SAVED_PLAN="$PWD/logs/mia-k5-strict-1793510523600-promotion/candidate-up/plan.json"
export DEPLOYMENT=cluster/deployments/deepseek-tp2-mia-512k-e8f1.json
export RECEIPT="$(mktemp -d "$PWD/data/cluster/relocation-202611-XXXXXX")"
cp -p "$SAVED_PLAN" "$RECEIPT/before-plan.json"
.venv/bin/python scripts/sparkctl render --deployment "$DEPLOYMENT" --output "$RECEIPT/render"
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path
old = json.loads(Path(os.environ['SAVED_PLAN']).read_text())
new = json.loads((Path(os.environ['RECEIPT']) / 'render/plan.json').read_text())
if old['owner'] != 'deepseek-tp2-mia-512k-e8f1-d0d964379529' or old['digest'] != 'd0d9643795291234c6ca9f45825b3646b8b771728f017a2c27531381dad97327':
    raise SystemExit('STOP: saved plan is not the recorded promoted deployment')
for key in ('owner', 'digest', 'nodes', 'deployment', 'recipe', 'compose', 'endpoint'):
    if old[key] != new[key]:
        raise SystemExit('STOP: rendered input differs: ' + key)
print('Exact promoted inputs match; this does not authorize a service change.')
PY
```

A mismatch is a source/recovery-material problem, not a reason to edit the plan, downgrade to 1M or install whatever `current` happens to contain. Preserve the existing plan/source and obtain the complete matching controller release. Missing Python/dependencies require an independently verified matching environment; do not run generic initialization or upgrade packages on move day. See [runtime selection and pinned offline installer requirements](DEEPSEEK_TP.md#runtime-selection-one-controller).

## 4. Planned model stop before host shutdown

**GPU-disruptive; only after fresh downtime approval, current owners accounted for, clients/schedules drained, backups verified and §3 passed.** Record which speech units were active and preserve a private copy of the whole original receipt directory before `down`: `down` also removes the original sibling `endpoint.json` readiness advertisement. Do not replay the old GLM shutdown helper.

**Mini, same shell:**

```sh
.venv/bin/python scripts/deepseek-boot-guard.py pause
ssh spark-66f1-wired systemctl --user show fam-chat-tts.service -p ActiveState -p SubState
ssh spark-e8f1-wired systemctl --user show fam-chat-tts.service -p ActiveState -p SubState
ssh spark-66f1-wired systemctl --user stop fam-chat-tts.service
ssh spark-e8f1-wired systemctl --user stop fam-chat-tts.service
.venv/bin/python scripts/sparkctl down --saved-plan "$SAVED_PLAN"
.venv/bin/python scripts/sparkctl status --saved-plan "$SAVED_PLAN"
```

Require both exact-owned containers/reservations gone; `healthy: false` is expected after deliberate teardown. Unknown jobs must finish or have their own authorized stop procedure. Do not power off after a timeout/partial down. Then use the [station host-power-off sequence](../../spark-station-ops/relocation-2026-11.md#3-before-pack-order): Sparks first, Mini last, switch available throughout.

## 5. Recovery after reconnection

1. Restore physical power, storage, trusted management SSH and **both** direct fabric rails. Preserve private management `10.10.10.0/24`, fabric `10.10.20.0/30` and `10.10.21.0/30`; changed home Wi-Fi DHCP does not require renumbering them. CPU PostgreSQL → LiteLLM → managed gateway → legacy Context Guard → 66f1 UI/monitoring may recover separately, using only the station allowlist.
2. Run §3 status/doctor. A healthy matching Mia requires no restart. For stopped/unhealthy exact-owned Mia, obtain new stop/start authority and run §3 receipt comparison. Inspect cached artifacts, free disk, image availability, RDMA links and competing GPU consumers; do not pull a newer image or start a download without network/capacity approval.
3. TTS can auto-start after boot. Record its state and stop only authorized speech units using §4's two TTS stops. For existing stopped/stale matching reservations, use §4's exact-plan `down` and verify both peers released. If **both** peers prove the owner absent, omit `down`. Never delete `gpu.json`, bypass admission or use `docker start` for a lone rank.
4. **Mini, same verified shell; remote preflight plus private receipt writes:**

   ```sh
   .venv/bin/python scripts/sparkctl preflight --saved-plan "$RECEIPT/render/plan.json" --output "$RECEIPT/preflight"
   ```

   Require `launchable: true` on both nodes. The recipe's `min_available_mib` is 102400; admission failure is not permission to lower it. A partial check or busy host is a stop boundary.
5. **Only after the preceding gates: GPU-disruptive launch from the same canonical source.**

   ```sh
   .venv/bin/python scripts/sparkctl up --deployment "$DEPLOYMENT" --output "$RECEIPT/started" --timeout 3600
   .venv/bin/python scripts/sparkctl status --saved-plan "$RECEIPT/started/plan.json"
   ```

   This is the explicit CLI equivalent of `make deepseek-tp-up DEEPSEEK_TP_RUNTIME=mia COORDINATOR=e8f1 OUTPUT=...`; no `up --saved-plan` exists. Require the same owner/digest, healthy containers on both peers, successful built-in inference acceptance and a new ready endpoint receipt. Do not interpret process startup alone as recovery.
6. Inspect existing routes first. Both 4010 legacy Context Guards and both loopback-only 4110 managed gateways should retain alias `local-deepseek-v4-flash-mia`, backend `10.10.20.2:8124/v1`, digest above and 524288 context. The Mini need not route directly onto the fabric: it uses 4010 on management. Same-plan restart normally needs no republishing. If a registry is missing/different, stop route edits and use [exact-plan publication requirements](DEEPSEEK_TP.md#publish-only-an-accepted-bf16-recipe) with the preserved promotion's **matching** evidence for both coordinator roles. Do not copy October 29's 1M registries or advertise a test merely because its model list responds. Publication mutates private registries and requires separate approval.
7. Confirm real short, synthetic client generation and a tool roundtrip through the existing authenticated client. OMP selection is `spark-context-guard/local-deepseek-v4-flash-mia`; its catalogue should say **524K** (decimal display), not 1M. See [catalog alignment](DEEPSEEK_TP.md#keep-the-omp-catalog-aligned) only if stale, preserving all unrelated settings. Do not dump the models file or keys. Do not run long-context qualification/load tests as move acceptance.
8. Restore only speech units stopped for this attempt/intended to be available, sequentially and after inference passes. Use [existing lazy speech recovery](../../spark-station-ops/power-outage-user-runbook.md#restore-speech-after-mia-inference-passes) for the service/memory procedure, **not its old model setup**. Preserve 4 GiB self-stop, 12 GiB tier-load after old-worker reaping and 6 GiB synthesis guards. Empty gateway start is not a 12 GiB tier-load. Test Standard and Large on each Spark, verify actual requested server/tier (CPU fallback is a separate result), then browser playback. The old coexistence evidence was for 1M/K2: repeat bounded real application checks rather than assuming it qualifies today's combination.

## 6. Failure, rollback and acceptance

- Failed SSH/fabric/disk/credential gate: repair that layer locally; retain intact data. No reinstall, reflash, driver update, reservation reset or generic Compose recreation.
- Failure before model teardown: leave healthy original Mia alone; restore only speech stopped by this attempt when existing memory guards permit.
- Failure after teardown: there is no container undo. Preserve fresh receipts, inspect both nodes and any controller cleanup errors. Use only that attempt's saved plan to clean its confirmed owner; retry into a **new** receipt directory after cause resolution. Never restore old reservation JSON or claim cleanup based on an unreachable peer.
- Missing/bad data: stop affected writes and protect the disk. Restore from a verified independent application-consistent backup under a separate restore procedure. If no verified backup exists, explicitly record that gap; do not initialize empty databases to obtain green status.
- No internet: intact caches/images/environment plus local management may support inference. New downloads, package installation, cloud OAuth, Telegram and remote Tailscale connectivity may not. Keep local console/admin access and this guide independently accessible; lack of WAN is not proof the Spark model is broken.

Mark each gate **PASS / FAIL / DEFERRED**, with time and evidence: disk/mounts; both trusted SSH identities; both fabric rails; CPU dependencies; exact owner/digest and built-in inference; authenticated 4010 routes; Fam-Chat real text; OMP tools/context; both speech tiers on both hosts and actual playback. Two-node Mia has **no automatic single-node failover**. Cold boot, unattended coordinated recovery, post-change Mini reboot persistence and any new LAN migration remain untested by this audit.

### Source map

Source-checked, not executed: `scripts/sparkctl`; `tools/spark_cluster/cli.py` (up/status/down/preflight and receipt behavior); `Makefile` DeepSeek selectors; `cluster/inventory.json`; pinned deployment/recipe above; [DeepSeek runtime/qualification record](DEEPSEEK_TP.md); station `bin/services.py`; `logs/mia-k5-strict-1793510523600-promotion/{installed-release.json,closure.json,final-report.json,candidate-up/plan.json,publication-e8f1/publication.json}` and `logs/pr-checks/20261111-merge-refresh/service-preservation.json`. Private evidence is not committed documentation and must be included in the recovery packet.
