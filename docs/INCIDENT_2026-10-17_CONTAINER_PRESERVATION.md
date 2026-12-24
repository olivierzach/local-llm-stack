# 2026-10-17 GLM-5.3-Flash CUDA fault / coordinator hang — preservation & cleanup record

Status: **operational incident restored; initiating CUDA fault unresolved.** This record
captures the incident, the evidence that was preserved, what is retained in durable
form, and the heavy artifacts deleted during the December 2026 storage cleanup.

## What happened (summary)

- **Time:** 2026-10-17, ~01:59:50 UTC.
  Two-host GB10 GLM-5.3-Flash TP2 deployment (vLLM `0.1.dev20051+g487ecf187`,
  eager execution, async scheduling, DFlash2, context 262,144).
- **Fault:** remote TP rank 1 (`spark-66f1`) logged `cuModuleGetFunction
  mhc_pre_big_fuse_with_norm_tilelang_kernel` failed with
  `CUDA_ERROR_NOT_PERMITTED`.
- **Hang:** both workers stayed alive, EngineCore waited on an RPC response;
  `running=2` with generated-token counts unchanged across samples, `/health`
  still returned success. Workers were stopped manually at ~02:24 UTC.
- **Two distinct problems:**
  1. **Originating CUDA failure** — unresolved; no reproduction or root-cause fix.
  2. **Coordinator hang after remote-worker failure** — the installed worker loop
     reports a failure only for the output rank; a remote non-output-rank failure
     does not fail the coordinator. vLLM PR #61558 (with prerequisite #53597) is
     the expected containment path; it was **not installed** in the incident
     deployment.
- GLM was restored and verified. Detailed findings, limits, and next actions:
  `logs/incidents/root-cause-2026-10-17/investigation-report.txt`.

## Evidence captured 2026-10-17

Per host under
`/home/statsparrot/projects/local-llm-stack/logs/incidents/container-preservation-20261017/`:

| Per host | Size | Contents |
| --- | ---: | --- |
| `66f1/` or `e8f1/` | ~197G | committed image archive (15.0G), runtime-cache archive (2.34G), final log, private inspections, bind overlays/template, model-revision pins (180G hardlinks), integrity receipts |
| `host-drivers-*` | ~157M | injected driver libraries + kernel modules (not in the Docker image) |
| `isolated-kernels-*` | ~5.0G | LAZY/EAGER probes, cloned caches, cubins, manifests, receipts |

Authoritative preserved identities:

- **Preserved committed image IDs**
  (tags `spark-incident-preserved:20261017-66f1` / `…-e8f1`):
  - 66f1: `sha256:ccc54490166765bb2a5018ae75966347d8579116b12937212982b28df25462d3`
  - e8f1: `sha256:003d05a8875762a1a7857fe6adc4246bbb66a031eacfd181b2fa7f2d96cc650f`
- **Original runtime image ref:**
  `ghcr.io/tonyd2wild/vllm-glm53-flash@sha256:4def0ef644cb2e9814136dcffd5e385e21bc594f48f3b292234051904abe85a6`
  (image id `sha256:35c6f70ffcba62fd67d7b9d4b4e8300ad177201792ce9cdb1ea18fd449bc23b6`).
- **Containers:**
  - 66f1: `b29e097bb9d8ba7278d7dd2d323950d9a2aae9736c1c1408f4ff12bad6853174`
  - e8f1: `46354da5d33ba9a5125adf3a5eee16fbdb7590cd4aeaa6a7531dee2f45bc6bfe`
- **Model revision** (hardlinked pin; 26 files, 193,198,624,765 B per host):
  `canada-quant/glm-5.3-w4a16-mtp`, snapshot `4eeb77a3499fc2503290197118102eae2ed44553`.
- **Runtime-cache volumes:**
  - 66f1: `spark-runtime-5a7225453519fed192ce23833419154825c41784f8eacf3db3ac4c49362a5e91`
  - e8f1: `spark-runtime-6c0a6856defad2d914c0df4348147a27c9b74b2a222026f7e450888803bef0b3`
- **Companion sealed snapshot (Mini):**
  `logs/incidents/live-hang-2026-10-17T02-04-44-351Z/`
  (108 checksummed files, 473,220,012 B) and the root-cause working directory
  `logs/incidents/root-cause-2026-10-17/`.

## Retained after cleanup

Paths relative to this `local-llm-stack` checkout:

- `logs/incidents/container-preservation-20261017-metadata/`
  - `66f1-metadata.tar.gz` (4,663,697 B, SHA-256 `b6e0f5b20f36711b6c914171ab80ac176411b2aca30bf517a10caabf4521f78b`)
  - `e8f1-metadata.tar.gz` (5,129,038 B, SHA-256 `a07053929e5c5e7ef9edf9a104d5c36df00c1696c4e879046faa232da93fcf11`)
  - extracted `66f1/` and `e8f1/` trees + `SHA256SUMS`.
  Each bundle holds the host's preservation receipt, SHA256SUMS, container final
  log, container diff, bind-file manifest + bound overlay/template files, private
  inspections, image-archive validation manifest, model-revision manifest,
  snapshot-image metadata, isolated-kernel probe results/manifests, and driver
  manifest. The per-host SHA256SUMS in the bundles also cover the deleted
  large artifacts, so the deleted payload remains referenced/verifiable.
- `logs/incidents/root-cause-2026-10-17/` — investigation report, analysis
  manifest, isolated-diagnostic summary, and related artifacts.
- `logs/incidents/live-hang-2026-10-17T02-04-44-351Z/` — sealed original snapshot.
- `logs/incidents/2026-10-01-vllm-worker-failure/` — original pre-existing archive.
- Tracked in repo: this document and `docs/GLM53_CUDA_INVESTIGATION.md`.

Model weights were **not** lost: the preservation `model-revisions/*` entries were
hardlinks (`nlink=2`) into `data/huggingface/hub/.../blobs/*`; that HF cache copy
remains.

## Heavy payload deleted in the December 2026 cleanup

Deleted from both Sparks on 2026-12-15/16 UTC (storage cleanup, unrelated to
serving):

- `logs/incidents/container-preservation-20261017/` per host (202G apparent), of
  which:
  - `container-image.tar.gz` ~15.0G (66f1 15,013,173,969 B; e8f1 15,014,314,652 B)
  - `runtime-cache.tar.gz` ~2.34G
  - `isolated-kernels-*` ~5.0G (probe caches and related artifacts)
  - `host-drivers-*` ~157M
  - `model-revisions/` 180G of hardlinks to the HF cache — removing these
    directory entries frees no data blocks; the 180G stays accounted to the HF
    cache and is not reclaimed here
- preserved Docker images `spark-incident-preserved:20261017-66f1` / `…-e8f1`
  (~31.3G each)
- unreferenced experiment/`vllm-worker-failure-*` images and dangling layers
- Docker named volumes with zero container links; Docker build cache

Because `model-revisions` were shared hardlinks, the preservation-dir deletion
reclaims only its unshared unique content (~22.6G/host), not 202G. Measured
before/after disk figures are in the cleanup log at
`logs/incidents/2026-12-15-storage-cleanup.md`.

## Reconstruction references if ever needed

- **Model weights:** remain in
  `data/huggingface/hub/models--canada-quant--glm-5.3-w4a16-mtp`
  (snapshot `4eeb77a3499fc2503290197118102eae2ed44553`); re-downloadable from HF
  by repo + revision.
- **Container runtime:** original image ref/digest recorded above; the committed
  preservation image is not recreatable after this cleanup, but the base image
  reference and investigation patches/source are tracked in this repo
  (`patches/vllm-remote-worker-failure/`, `scripts/probe-glm53-cuda.py`,
  `cluster/recipes/glm53-w4a16-256k-dflash2-cuda-log.json`).
- **Probe results/claims:** `isolated-kernels-*/results.json` and manifests in
  the metadata bundle; full detail in `investigation-report.txt`.

## References

- `docs/GLM53_CUDA_INVESTIGATION.md` — central GLM CUDA/hang investigation and runbook.
- `logs/incidents/root-cause-2026-10-17/investigation-report.txt`
- `logs/incidents/root-cause-2026-10-17/analysis-manifest.json`
- `logs/incidents/root-cause-2026-10-17/isolated-diagnostic-summary.json`
- `logs/incidents/root-cause-2026-10-17/pr-61558-incident-update-draft.txt`
- `logs/incidents/live-hang-2026-10-17T02-04-44-351Z/incident-summary.json` (+ `manifest.json`, `SHA256SUMS`)
- `logs/incidents/container-preservation-20261017-metadata/` (retained metadata + `SHA256SUMS`)
- Upstream PRs: <https://github.com/vllm-project/vllm/pull/61558>,
  <https://github.com/vllm-project/vllm/pull/53597>
