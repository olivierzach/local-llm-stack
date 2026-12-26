# Non-serving Qwen3-4B TP2 → Mac mini experiment

Release: **`live-tp2-mini-v1`**. Recipe: [`cluster/workloads/qwen3-4b-tp2-mini.json`](../cluster/workloads/qwen3-4b-tp2-mini.json).
Admission helper: [`scripts/spark-mini-tp2`](../scripts/spark-mini-tp2).
Dedicated producer and full launch/cleanup instructions live in the sibling
[disagg-lab TP2 reproduction runbook](https://github.com/olivierzach/disagg-lab/blob/experiment/spark-prefill-mini-decode/experiments/mini/tp2-reproduction.md).
Pin an immutable lab commit from that branch before staging either host.

This is an operator recipe, **not** a `sparkctl` vLLM deployment/model registration.
Do not feed it to `sparkctl up` or add it to a production route registry.
The two GB10s run real BF16 tensor-parallel Qwen prefill only: rank0 on
`spark-66f1`, rank1 on `spark-e8f1`. Rank0 sends the existing wire-compatible
split to `live_mini.py` for CodeNeedle decode on the mini. Neither Spark decodes.
The original TP1 producer remains unchanged. No measured TP2 correctness,
performance, quality or successful hardware run is claimed by this recipe.

**Planning is offline. Execution is not.** `scripts/spark-mini-tp2` manages
workload leases, not a Spark Queue job, service outage or Mini GPU reservation.
It does not implement an end-to-end coordinator. Do not submit its individual
subcommands as jobs or run the lab's two terminals alongside a queued job.

**Profiling the inter-Spark link is a different recipe.** The [16k prefill profiling runbook](https://github.com/olivierzach/disagg-lab/blob/experiment/spark-prefill-mini-decode/experiments/mini/profile-reproduction.md) compares one Spark with TP2 on verified Socket and host-staged RoCE transports. It retains KV on the Sparks and needs no Metal/LAN handoff, mini model, or speech outage. Use the profile recipe's own saved plan and rank-specific reservations, not `spark-mini-tp2`'s. It does not register a model or change Context Guard. Follow the same owner-scoped DeepSeek drain, restore and end-to-end client acceptance rules below.

## CPU-only validation and planning

From this repository, without SSH, CUDA, Metal, or service changes:

```bash
python3 scripts/spark-mini-tp2 validate
python3 scripts/spark-mini-tp2 --help
```

The first command validates the non-serving recipe and inventoried rank identities;
it does not prove admission, installed dependencies, fabric connectivity, or producer
correctness. Use the lab runbook's CPU validation for the producer/wire contract too.

Prepare a **fresh private** run directory (the helper creates it):

```bash
RUN="data/cluster/mini-tp2/$(date -u +%Y%m%dT%H%M%SZ)"
LAB_REVISION=$(git -C ../disagg-lab rev-parse HEAD)
python3 scripts/spark-mini-tp2 plan --job "tp2-$(date -u +%Y%m%d%H%M%S)" \
  --lab-revision "$LAB_REVISION" --output "$RUN"
python3 scripts/spark-mini-tp2 validate --saved-plan "$RUN/plan.json"
```

Check that this is the intended committed lab revision, not merely a checkout with
uncommitted code. The plan pins the recipe, inventory, lab revision, unique job,
owner and digest. `$RUN/rank0.json` and `$RUN/rank1.json` are controller request
identities, **not proof of a lease**. Preserve all three files through recovery.
Do not publish runtime plans/receipts, host state, or private logs with the recipe.

## Exclusive window: both Sparks AND mini

Both Sparks are needed for prefill. The Mini needs exclusive Metal access for
decode. This conflicts with DeepSeek TP2 and the production Mini Qwen worker.

### Submit once through Spark Queue

For agent work, follow the station's `spark-queue/AGENTS.md` and
`spark-queue/MAINTENANCE.md`. Check access, live work and duplicates first:

```bash
sparkq whoami
sparkq status
sparkq jobs
```

Use **one** reviewed Mini coordinator that drives the whole experiment,
including paired admission, joining the remote workers and releasing both
leases on failure. Neither `live_mini.py` nor `tp_pair.py` alone does this.
If that coordinator, authorized staging or the separate Mini window is
missing, stop at planning. Do not substitute direct SSH or a dummy job.

From the trusted Mini project checkout, use this Bash submission form only
with the reviewed command and its literal arguments in the `coordinator`
array. Set a stable `KEY` per run, per-Spark CPU and memory budgets and a
runtime covering setup, execution and cleanup. Use the project-relative
`RUN` from planning. Do not put credentials in the arguments.

```bash
: "${KEY:?}" "${CPUS:?}" "${MEMORY_MIB:?}" "${SECONDS_LIMIT:?}" "${RUN:?}"
: "${coordinator[0]:?reviewed coordinator required}"
sparkq run --key "$KEY" --name qwen-tp2-mini --nodes both --gpu \
  --cpus "$CPUS" --memory-mib "$MEMORY_MIB" --seconds "$SECONDS_LIMIT" \
  --input "$RUN/plan.json" --input "$RUN/rank0.json" --input "$RUN/rank1.json" \
  -- "${coordinator[@]}"
```

Without `--image` the coordinator runs **once on the Mini**. The inputs are
readiness checks, not lease grants or a substitute for validating the saved
plan. Record the returned ID; use `sparkq show "$ID"` and `sparkq wait "$ID"`.
A pending job or a wait timeout is not permission to start another copy.

- **Normal mode above:** the queue drains, stops and restores the protected
  DeepSeek and speech services. The coordinator must not run a second service
  controller. The operator must separately arrange the Mini worker outage,
  verify Metal is free and restore its prior state. Leave its tunnel intact.
- **Delegated maintenance only:** add `--maintenance` before `--` only for an
  existing coordinator that owns the entire saved-plan stop and restore cycle
  and budgets time for both. Require a signed `service_manager: coordinator`
  window. The queue still captures the baseline, pauses the guard, checks
  traffic and verifies handback. This recipe does not supply such a coordinator.

Ordinary job approval does **not** authorize downtime. Require the operator's
signed exclusive two-node window and a separate Mini agreement. Fence new
requests at clients and schedules, including speech and direct backend callers,
until verified restoration. An idle sample is not a fence. Record the deadline,
rollback owner, service states and private recovery evidence before stopping
anything. Do not change aliases, credentials, routes or the production default.

### Service owner preflight

The following lifecycle checks belong to the designated service manager,
**not** a second set of commands to run beside the queue. For owner-managed
maintenance outside the queue, follow the same checks under explicit authority.

1. Use a clean, approved controller release and the current **Mia 1214**
   [recovery procedure](RELOCATION_RECOVERY.md#mini-boot-coordinator-1214-only),
   not the historical 512K instructions. Save the actual production plan,
   deployment, recipe override if any, controller revision, gateway route
   hashes, worker and vision identities, speech and Mini worker states.
   Render to a fresh path and compare the complete plan with `$PRODUCTION_PLAN`
   **before** downtime. Do not proceed on a mismatch.
2. Check `scripts/sparkctl status --saved-plan "$PRODUCTION_PLAN"` and
   `scripts/deepseek-boot-guard.py status` with the approved Python environment.
   Require healthy matching owners on both hosts, no guard attempt in progress,
   and enough time to restore. Record whether the guard was armed. Outside
   queue management, run `scripts/deepseek-boot-guard.py pause` and confirm
   `armed: false` before stopping services. Pause persists across reboots.
3. Recheck traffic after pausing. If the drain fails, abort before teardown
   and restore the guard's original state. Only the designated manager may
   stop the exact deployment with `scripts/sparkctl down --saved-plan
   "$PRODUCTION_PLAN"` and handle authorized speech units. Resolve unknown
   owners or active research windows through their operators. Never evict them.
4. Before the experiment, the Mini owner drains the production Qwen worker,
   stops it through its existing launchd procedure if running, and confirms
   that it exited and Metal is free. Preserve its plist, tunnel and routes.

## Real paired admission, then launch

These are steps **inside the approved allocation** for the coordinator or
authorized owner. Run as the inventoried rank account. Before reserving,
verify the approved staged lab revision, pinned BF16 snapshot and fixtures
on each host. Rank 0 needs `$RUN/rank0.json` and rank 1 needs `$RUN/rank1.json`
as `<DEDICATED_RELEASE>/admission-request.json`. The Mini needs both originals.
Confirm production has drained and `scripts/sparkctl doctor` reports no
conflicting owners. A queue allocation does not replace the two controller
leases; those leases do not reserve Metal.

```bash
python3 scripts/spark-mini-tp2 reserve --saved-plan "$RUN/plan.json"
python3 scripts/spark-mini-tp2 status --saved-plan "$RUN/plan.json"
```

Both commands must succeed before either rank starts. `reserve` calls the existing
`spark_cluster.cli.remote` → `node.py reserve-workload` controller on **each** host,
with the saved owner/digest and memory admission floor. The controller checks GPU
processes, GPU containers, other reservations, unresolved research windows and
available shared memory. The leases protect the real producer workload; no dummy
process/gate is used. `status` reads the real host reports and fails unless both
reservations match owner/digest and `phase=workload`.

Paired acquisition is sequential, not atomic. If rank1 refuses or a reply is lost,
**do not launch either rank**. The helper deliberately retains possible rank0/rank1
leases rather than guessing whether a process launched. Inspect with the saved plan,
reconcile both hosts and follow cleanup below. Do not resubmit, create a new
owner or clear a reservation to bypass an ambiguous admission. Each producer
must verify the **real local** `~/.local/state/local-llm-cluster/gpu.json`
against its request before CUDA work.

Use `/home/statsparrot/disagg-lab-releases/live-tp2-mini-v1` as
`<DEDICATED_RELEASE>` on each Spark; its pinned fixtures are
`fixture-manifest.json` and `cases/`.

| Environment | rank0 / spark-66f1 | rank1 / spark-e8f1 |
| --- | --- | --- |
| `WORLD_SIZE` | `2` | `2` |
| `RANK` | `0` | `1` |
| `LOCAL_RANK` | `0` | `0` |
| `MASTER_ADDR` | `10.10.20.1` | `10.10.20.1` |
| `MASTER_PORT` | same operator-selected free private port | same port |
| `NCCL_SOCKET_IFNAME` | `enp1s0f0np0` | `enp1s0f0np0` |
| `GLOO_SOCKET_IFNAME` | `enp1s0f0np0` | `enp1s0f0np0` |

Verify these fabric addresses/interfaces against the saved inventory and live host
before launching. Rank1's first-rail address is `10.10.20.2`. Do not use public
listeners or expose rendezvous to the LAN. The workload admission helper does not
check rendezvous port availability. No inference about RDMA performance follows
from setting these interfaces.

Follow the linked lab runbook for the exact dedicated producer entry point, systemd
units, prepared manifest/cases, endpoint/transport, and mini invocation. In order:

1. Start `live_mini.py` in the approved mini window with `--lease-request "$RUN/rank0.json"`
   and `--tp-peer-lease "$RUN/rank1.json"`. Use `tp_pair.py run` as its producer command.
   The mini builds native references and publishes the **local** ready marker before either Spark starts.
2. Confirm both live leases, mini exclusivity, the actual remaining deadline, private fabric
   firewall policy and staged fixture identity. Use `tp_pair.py gate` with both saved requests;
   it verifies remote ownership and publishes a fresh gate, not a lease.
3. The mini then spawns `tp_pair.py`, which starts one bounded SSH/systemd worker on
   each Spark, pins the fabric and relays only rank0's protocol. **Do not** start separate
   rank processes or pass the TP1 worker. The mini checks both rank identities on readiness
   and checks both ranks' per-request contribution before decoding. Retain private logs.
4. Collect correctness/qualification evidence before any performance claim. On
   error/deadline, stop the experiment; do not fall back to TP1, Spark decode,
   production routing, or an unleased retry.

## Cleanup and exact production restoration

1. Stop the mini experimental consumer and **both** identified rank units/processes
   using the lab runbook. Wait for process exit on each host; check for surviving
   child CUDA processes. A closed SSH terminal or one dead rank is not cleanup.
2. Release both leases using the same saved plan, even after partial admission:

   ```bash
   python3 scripts/spark-mini-tp2 release --saved-plan "$RUN/plan.json" --ranks-stopped
   python3 scripts/sparkctl doctor
   ```

   `--ranks-stopped` records operator intent, not fabricated verification: each real
   `release-workload` checks ownership and refuses to release a held lease while
   GPU processes or GPU containers remain. Both hosts are attempted even if one
   release fails. Preserve the plan and remaining lease on failure. Reconcile
   ownership before retrying cleanup only; never replay the experiment.
   An absent reservation is idempotent; a different owner is never released. Check
   both doctor reports for absence of this experiment's lease and GPU processes.
   Do not restore old `gpu.json`, unlink leases manually, or treat an unreachable
   peer as released. `spark-mini-tp2 status` intentionally fails after release.
3. **Normal queue jobs:** finish workload cleanup and return control to the
   queue. Do not wait inside the job for the service restoration it triggers
   on exit. **Delegated or owner-managed restoration:** the designated manager
   restores DeepSeek using the saved inputs. Re-render to a fresh directory,
   compare the full plan again, require `scripts/sparkctl preflight --saved-plan
   "$PRODUCTION_PLAN"` to be launchable, then run `scripts/sparkctl up
   --deployment "$PRODUCTION_DEPLOYMENT" --output "$RESTORE_RUN"` with the
   original recipe override and bounded timeout. There is no `up --saved-plan`.
   Never fall back to a different model or force a remembered RoCE GID.
4. Require the original owner, digest, healthy workers and vision sidecar,
   matching route hashes, and authenticated inference on both gateways
   (4010 and 4110 on each host). For manual recovery, compare the restored
   plan with the original and run `sparkctl status` and `sparkctl probe`
   with `--saved-plan "$RESTORE_RUN/plan.json"`. Restore the original speech
   states and wait for their listeners to be ready before guard acceptance.
5. The queue verifies handback and restores the guard's original armed state,
   including for delegated maintenance. For manual recovery only, if previously
   armed, run `scripts/deepseek-boot-guard.py arm`, then `check` and `status`.
   Verify healthy checks, matching current leases and no pending attempt.
   Leave a previously disarmed guard disarmed. Never replay stale worker IDs.
6. The Mini owner restores `local.llm-stack.qwen-mini` only if previously
   running. In that case check `/health` and `/status` on `http://127.0.0.1:8765`.
   Exercise the previously active Mini and DeepSeek routes through the
   original clients. Keep the client fence until those checks pass and, for
   queued work, the window reports `verified`. If recovery is blocked, retain
   the journal, leases and evidence for the operator. A job result alone is
   not proof of service restoration.
