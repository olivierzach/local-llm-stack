# Local LLM Stack

## Existing station relocation and recovery

Start with [two-Spark recovery](docs/RELOCATION_RECOVERY.md) for the existing
**Mia 1214** service. Verify the saved deployment, sources and backups before
startup. The older 512K/K5, 1M/K2 and GLM instructions are historical.

**Do not run generic `make up`, `make init` or fresh-host setup to recover the existing station.** Those sections are installation/lab instructions, not a production selection mechanism. The move audit was documentation/source-only; no live recovery or cold boot was performed.

Self-hosted private assistant and fine-tuning lab for this Spark host.

Deep explainers live in [docs/README.md](docs/README.md). For a full reproducible setup, start with [Spark Setup Runbook](docs/spark-setup-runbook.md).

For optional interchangeable compute nodes, independent Context Guard gateways,
and explicit multi-node deployments, see [the Spark cluster runbook](docs/CLUSTER.md).
The separate [higher-precision DeepSeek TP recipe](docs/DEEPSEEK_TP.md) preserves
the existing single-node DeepSeek setup and can be staged while Qwen is serving.
The [GLM-5.3-Flash TP2 recipe](docs/GLM53_TP.md) adds W4A16 weights, DFlash2
speculative decoding, tools and image input through a separate model alias.
Existing single-host Compose and Make workflows continue to work. The
[implementation record](docs/CLUSTER_IMPLEMENTATION.md) distinguishes tested
capabilities from pending hardware and client acceptance.

## Mac mini Qwen through OMP

On the mini, run `omp --model spark-context-guard/local-qwen3-4b-mini` for a new session.
This selects Qwen explicitly; it does not change any OMP role or replace DeepSeek.
OMP uses its existing authenticated `spark-context-guard` provider on 66f1 (`:4010/v1`).
Context Guard checks the templated input with the worker’s tokenizer and forwards over
a private SSH tunnel. Inference runs on the **mini’s Metal GPU**. Weights come from
the pinned BF16 Spark snapshot once per worker process, not once per prompt.

- **Monitor on the mini:** `curl -fsS http://127.0.0.1:8765/status | jq`.
  `model_loads`, `requests_completed`, `last_request`, MLX bytes, memory pressure
  and disk space are visible without logging prompt text. `/health` returns 503 while loading.
  Port 8765 is a trusted local-process interface, not a LAN endpoint.
- **Contract:** text, streaming and automatic function calls; 32,768 tokens total,
  up to 2,048 generated, one request at a time. No vision, thinking mode, structured
  output, or forced/named function choice. KV is per request; weights stay resident.
  A direct capacity check processed 32,767 input tokens plus one output token in
  107 s, peaking at 12.38 GiB MLX memory; that is not an interactive latency target.
  The guarded OMP two-turn file-read check used 2,178 and 2,254 input tokens.
- **Recovery:** in the logged-in mini account, use
  `launchctl kickstart gui/$(id -u)/local.llm-stack.qwen-mini` to start a stopped worker.
  It stops on critical macOS memory pressure or less than **5 GiB free disk**; clear
  the condition before restarting. No automatic crash-restart loop. The independent
  `local.llm-stack.qwen-mini-tunnel` login agent reconnects SSH.
- **If the legacy Guard container is recreated:** on 66f1, from this repository,
  `docker compose -p qwen-mini-private -f cluster/qwen-mini-transport.compose.yml up -d --force-recreate`
  rejoins its new network namespace without publishing any ports. Do not restart DeepSeek.
- **Deployment evidence:** `data/cluster/qwen-mini-guard-20261119/` on the mini contains
  the launch plists, registry publication receipt, client backup and acceptance results.
  Keep the directory private. `scripts/configure-omp-qwen-mini.py` can reapply only this
  model’s OMP override from the publication receipt; `omp models refresh spark-context-guard`
  refreshes discovery.

## Historical October 17 GLM with optional Spark speech

For Fam-Chat speech on either Spark while GLM remains resident, use
`cluster/deployments/glm53-tp2-256k-dflash2-tts-e8f1.json`. Its dedicated
`glm53-w4a16-256k-dflash2-tts` recipe lowers GPU memory utilization from 0.82
to **0.80**. It preserves the previously deployed model, DFlash2 settings,
262,144-token context, endpoint and one-image-per-prompt limit; it does not
replace the separate four-image recipe.

```bash
./scripts/sparkctl validate \
  --deployment cluster/deployments/glm53-tp2-256k-dflash2-tts-e8f1.json
```

Changing deployments requires a maintenance window: save the current plan,
pause the dedicated `fam-chat-tts.service` on both nodes, stop only the owned
GLM deployment, start the new profile through normal GPU admission, then
restore TTS and verify both models. Do not bypass admission or lower TTS's
12 GiB startup, 6 GiB synthesis-admission, or 4 GiB shutdown safeguards.
An exit-78 TTS failure deliberately requires a manual restart once headroom
is sufficient.

The 2026-10-17 maintenance verified the 262,144-token advertised context and
fresh Fam-Chat Standard/Kokoro and Large/F5 responses explicitly selected from
each Spark, with simultaneous successful GLM generation requests. All four
speech checks used the requested server and tier, with cache misses and no CPU
fallback. Both TTS instances remained active afterward.

The capacity tradeoff is smaller KV cache: startup reported **552,283 cached
tokens / 2.11x maximum-length concurrency**, versus 783,886 / 2.99x in the
preceding 0.82 run. This was a short concurrent functional check, not a
256K-token load test or sustained-load qualification. Saved before/after
plans, rollback inputs, maintenance receipts and request evidence are under
`data/cluster/glm-tts-coexistence-20261017/` (ignored runtime data).

## What This Runs

- vLLM inference backends for `local-fast`, `local-balanced`, and optional `local-large`.
- LiteLLM router on `:4000` with OpenAI-compatible `/v1` APIs.
- Open WebUI on `:3000`.
- Optional AIChat and opencode terminal clients through Context Guard.
- Prometheus on `:9090` and Grafana on `:3001`.
- Optional training notebook on `:8888` with LoRA/QLoRA-oriented Python packages.

## First-Time Host Setup

If your user is not in the `docker` group yet, pick one:

```bash
sudo usermod -aG docker "$USER"
newgrp docker
```

or run Docker/Compose commands with `sudo`. For the Makefile, use `DOCKER_COMPOSE="sudo docker compose"`; for helper scripts, use `DOCKER_BIN="sudo docker"`.

Then initialize the project:

```bash
cd /path/to/local-llm-stack
make init
```

`make init` creates `.env` from `.env.example` and replaces placeholder secrets with random local values. Set `HF_TOKEN` if a selected model is gated.

## Validate the Host

```bash
make check
make gpu-check

# If Docker group membership is not active yet:
DOCKER_BIN="sudo docker" make check
DOCKER_BIN="sudo docker" make gpu-check
```

`make gpu-check` must show the GB10 GPU inside a container before vLLM will work.

## Start the Assistant Stack

```bash
make up
make ps
make logs

# If Docker group membership is not active yet:
DOCKER_COMPOSE="sudo docker compose" make up
```

Open:

- Open WebUI: `http://<spark-lan-ip>:3000`
- LiteLLM API: `http://<spark-lan-ip>:4000/v1`
- Grafana: `http://<spark-lan-ip>:3001`

Run an API smoke test:

```bash
make smoke
```

If models list but chat returns HTTP 500, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Model Router

LiteLLM exposes these aliases:

- `local-fast`
- `local-balanced`
- `local-coder`
- `local-large`
- `local-vision` (starts with `make vision-up`)

The default stack starts `local-fast`. Start `local-balanced` or the large backend separately:

```bash
make balanced-up
make large-up
```

If the large model causes memory pressure, stop another vLLM backend first:

```bash
docker compose stop vllm-fast vllm-balanced
make large-up
```

## Terminal UI

Use AIChat for a lightweight terminal chat client routed through Context Guard:

```bash
make aichat-build
make aichat
```

Use opencode for a coding-agent TUI routed through the same guard:

```bash
make opencode
```

See [Terminal UI](docs/tui.md).

## AI Engineering Tools

Create a small host-side Python environment for tracing, load tests, and evals:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r tools/requirements.txt
```

Useful commands:

```bash
set -a; source .env; set +a
python scripts/request-trace.py --model local-fast --prompt "Reply with exactly: trace ok"
python scripts/load-test.py --model local-fast --concurrency 2 --requests 4 --max-tokens 64
python scripts/run-evals.py --models local-fast local-balanced --prompt-file evals/prompts/smoke.jsonl
make throughput-eval
make download-vision
make vision-up
make vision-eval
```

Read [Request Trace Lab](docs/request-trace.md), [vLLM Concurrency Lab](docs/vllm-concurrency.md), and [Evals Lab](docs/evals.md). Read [Throughput Evals Lab](docs/throughput-evals.md) for tok/s measurement and [Vision Model Lab](docs/vision-models.md) for multimodal serving.

The root `requirements.txt` includes both host tooling and training dependencies. Use `tools/requirements.txt` for the lightweight local CLI/test environment; use the training container for LoRA work so PyTorch matches the NVIDIA/CUDA stack.

## Fine-Tuning Lab

Start the training notebook only when needed:

```bash
make training-up
```

Open `http://<spark-lan-ip>:8888` with the token from `JUPYTER_TOKEN` in `.env`.

Directory layout:

- `data/datasets/raw`: source datasets
- `data/datasets/processed`: chat JSONL datasets
- `models/adapters`: LoRA outputs
- `models/merged`: merged/exported models
- `evals/results`: legacy evaluation outputs
- `evals/runs`: JSONL outputs from `scripts/run-evals.py` and load-test records

The included `training/configs/qwen3-lora-smoke.yaml`, `data/datasets/processed/smoke.jsonl`, and `data/datasets/processed/smoke_lora.jsonl` are only for proving the plumbing works. See [LoRA Adapter Lab](docs/lora-adapters.md).

## Notes

- The vLLM image defaults to NVIDIA's container image because this is an ARM64 GB10 host. The default tag is pinned to `nvcr.io/nvidia/vllm:25.09-py3` for the installed 580-series driver. Newer vLLM images can require newer NVIDIA drivers; if vLLM restarts with a driver requirement error, either upgrade the host driver or choose an older compatible `VLLM_IMAGE` in `.env`.
- This stack binds to localhost by default through `BIND_HOST=127.0.0.1`. Set `BIND_HOST=0.0.0.0` only when you want LAN access.
- Do not expose this directly to the public internet without adding TLS, stronger auth policy, rate limiting, backups, and log retention.
