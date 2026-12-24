# Inkling 2 Mini on the Spark pair

This deployment runs one independent, identical Inkling 2 Mini endpoint on each
DGX Spark and exposes the pair as `local-inkling-2-mini`. It is a replica setup,
not tensor parallelism: every Spark holds the complete model and can serve a
request independently.

## Pinned contract

- Model: `thinkingmachines/Inkling-2-Mini`
- Model revision: `ed40e7da625f594fc9c4990f5f66be24873c22d7`
- Runtime image: `vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`
- Per-node endpoint: port `8125`
- Context: 262,144 tokens
- Maximum output reserve in Context Guard: 8,192 tokens
- Tool and reasoning parsers: `inkling`
- Speculation: DSpark, seven draft tokens, probabilistic sampling

The immutable image digest and full Hugging Face commit are part of
`cluster/inkling-2-mini.compose.yml`. The Compose file defaults to the cache path
used by both Sparks; override `INKLING_MODEL_CACHE` only when the same pinned
snapshot is stored elsewhere.

## Resource exclusion with DeepSeek

Inkling and the DeepSeek V4 TP=2 service do not fit in memory concurrently. A
switch must stop both DeepSeek ranks before starting Inkling on either node. To
switch back, stop both Inkling replicas before starting both DeepSeek ranks.
Stopping a container preserves its image, weights, and configuration.

Do not start or stop only one DeepSeek rank: its two containers form one TP=2
service. Inkling replicas, by contrast, are independent and can be started or
stopped separately.

## Start both replicas

Run the same pinned Compose project on both Sparks:

```bash
for host in spark-66f1.local spark-e8f1-wired; do
  ssh "$host" 'cd /home/statsparrot/projects/local-llm-stack && \
    docker compose -p inkling-2-mini-ed40e7d \
      -f cluster/inkling-2-mini.compose.yml up -d'
done
```

Wait until both report healthy:

```bash
for host in spark-66f1.local spark-e8f1-wired; do
  ssh "$host" "docker inspect inkling-2-mini \
    --format '{{.State.Status}}/{{.State.Health.Status}} restarts={{.RestartCount}}'"
done
```

## Publish the route

`cluster/routes/inkling-2-mini.json` is the source-controlled replica contract.
Install it on each controller with the generic Context Guard publisher, then
recreate only the guard so it reloads the registry:

```bash
python3 scripts/configure-context-routes.py \
  --registry cluster/routes/inkling-2-mini.json --merge
docker compose up -d --no-deps context-guard
```

The two matching entries in `config/litellm.yaml` preserve direct LiteLLM
least-busy routing as well. Recreate LiteLLM after updating the checkout:

```bash
docker compose up -d --no-deps litellm
```

## Acceptance evidence

On 2026-11-20 both replicas loaded the same pinned checkpoint, remained at zero
restarts, and produced identical reasoning, answer (`55`), and token counts for
the deterministic parity prompt. Warm latency was 1.111 seconds on 66f1 and
1.104 seconds on e8f1. Two sequential requests through the shared alias reached
different replicas. The full OpenClaw path returned `PROVIDER-PROOF-OK` after
the route was registered with its real 262K context.

The proved path was:

```text
OpenClaw -> Context Guard -> LiteLLM/replica route -> Inkling
```

The live deployment is currently stopped while DeepSeek is active. That is an
intentional resource switch, not a failed Inkling deployment.
