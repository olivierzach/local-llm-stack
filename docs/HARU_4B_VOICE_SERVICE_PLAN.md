# Haru-4B Full-Duplex Voice Service — Deployment Plan

**Operating mode:** on demand, disabled on both Sparks. Keep Haru stopped while
DeepSeek owns the GPUs. Start on **one** Spark only in an approved maintenance
window. A manual start does not switch off DeepSeek or queue a future launch.

**Scope:** distinct voice service on one Spark node, coexisting with the existing
GLM/DeepSeek text stack.
Haru-4B is a **full-duplex speech-to-speech** model (listens + speaks every
133 ms frame). It is **not** a text LLM to slot into the vLLM/LiteLLM router —
it is a *conversational voice endpoint* that takes **microphone audio in** and
returns **spoken audio out**. Everything below follows the repo's standalone
service precedent (`fam-chat-tts.service`) rather than the sparkctl
vLLM recipe/deployment machinery, because Haru is not a vLLM text model.

---

## 1. Why this is a distinct service, not a vLLM deployment

The repo's `sparkctl` deployments/recipes are all `kind: vllm` OpenAI-style
models served on ports 8101–8125. Haru has **three** serving implementations and
none is a plain vLLM OpenAI text model:

| Impl | Path | Fit here |
|---|---|---|
| **`haru.server --backend local`** | PyTorch, runs model in-process, web demo on **:8998** | ✅ **Recommended** — matches a systemd-run standalone service (like `fam-chat-tts`) |
| `haru_vllm` plugin | Serves via **vLLM-Omni** (`/v1/realtime?duplex=1`) for many concurrent sessions / lowest latency | ⚠️ Heavy: needs a fresh vLLM-Omni image + version matching; overkill for 1 user |
| `haru_mlx` | Apple-silicon native app | ❌ Spark nodes are NVIDIA aarch64, not Apple Silicon. The mini could, but user asked "on either Spark" |

**Pick:** PyTorch `haru.server --backend local` as a systemd **user** service on
**one** Spark node, mirroring `fam-chat-tts.service`.

---

## 2. Hardware / memory profile (2026-11-29 live)

Profiled both Sparks live. Each is a **GB10 with 121 GiB unified memory**
(127.6 GiB total per `/proc/meminfo`).

| Metric | 66f1 | e8f1 |
|---|---|---|
| Total memory | 127.6 GiB | 127.6 GiB |
| **Available now** | **13.7 GiB** | **13.8 GiB** |
| DeepSeek TP worker | **98.1 GiB** | **98.1 GiB** |
| GPU util (DeepSeek active) | 93% | 94% |
| Swap already in use | 3.2 GiB | 3.4 GiB |
| Reservation | `deepseek-tp2-mia-512k` active | same |
| Free disk | 918 GiB | 1.1 TiB |

**Consequence:** Haru needs **~12 GiB** bf16. The free pool is **~13.7 GiB on a
node already swapping (3.3 GiB) and compute-saturated (93%)**. 12 GiB fits the
byte budget but leaves **<2 GiB margin** — and Haru is a **real-time 7.5 Hz
full-duplex service** needing predictable GPU scheduling every 133 ms. During
DeepSeek generation the frame budget breaks.

**Decision (owner):** do **not** co-reside yet. Cache weights on **both** Sparks
now (disk has headroom); run **everything short of the GPU launch**; defer the
actual Haru serving to a short maintenance window that pauses and restores
DeepSeek. `haru.server --backend local` is a native CUDA/bare process, outside
the `sparkctl` admission protocol per `docs/SPARK_GPU_ADMISSION.md` (direct
systemd is low-level).

---

## 2b. Allowed now vs deferred

| Task | Now (DeepSeek up) | After maintenance window |
|---|---|---|
| Download/cache Haru weights to **both** Sparks | ✅ | — |
| Clone Haru repo, build venv + deps (CPU-only) | ✅ | — |
| Write `haru-server.sh` + `haru.service` unit | ✅ | — |
| Validate config/CLI (`--help`, import) off-GPU | ✅ | — |
| **Launch `haru.server` on the Spark GPU** | ❌ deferred | ✅ |
| Real-time frame checks + acceptance | ❌ deferred | ✅ |

---

## 3. Prerequisites / order of work

On the chosen node (e.g. `66f1`):

1. **Venv + deps** — a Python env with torch (CUDA-capable, GB10 aarch64),
   `aiohttp`, codec deps. The repo's training/`api` containers already carry a
   matching CUDA torch stack; reuse an existing image env or a venv built from
   it. (`haru[share]` / `haru[webrtc]` extras only if those features are wanted.)
2. **Download the checkpoint** into the HF cache:
   ```bash
   DOCKER_COMPOSE="docker compose" ./scripts/download-model.sh higurashi-ai/Haru-4B
   ```
   (safetensors ~4B weights; lands in `data/huggingface`).
3. **Voice reference clip** — Haru ships **no voices**; needs a 3 s–3 min clean
   clip of the target voice (rights required). Provide at runtime via the web
   UI, or pre-seed as `<lang>.flac` in `haru/haru/assets/voices/` for a default.
4. **Character card** — persona via fixed-format system-prompt card (repo ships
   `haru/haru/assets/cards/{lang}.json` templates).
5. **Wire in the repo** — follow the `fam-chat-tts` convention:
   - `scripts/haru-server.sh` (env, exec line) or an inline `systemd` user unit
     `haru.service` created per `docs/RELOCATION_RECOVERY.md` ops pattern
     (`systemctl --user`, actual service file lives on the node under the same
     private area as `~/tts-service`, **not** committed; wire the launch command
     into the standard operational docs instead of storing secrets here).
   - Port **8998** (unused in the repo's deployment port survey 8101–8125).

---

## 4. Interaction — do you need a mic?

**Yes.** Haru is audio-in / audio-out. The server is **headless** — the mic and
speakers live on the **client (browser)**, not on the Spark.

**The critical gotcha:** the browser grants `getUserMedia` microphone access
**only on `localhost` or HTTPS**. So you cannot just open `http://<spark-ip>:8998`
on your laptop and talk — insecure origin blocks the mic. Working options:

| Method | Mic works? | Notes |
|---|---|---|
| **SSH local port-forward** to the Spark | ✅ | `ssh -L 8998:localhost:8998 spark-66f1-wired`, open `http://localhost:8998`. Mic OK on localhost. **Recommended** |
| Browser on the Spark node itself (`localhost:8998`) | ✅ | If you sit at the Spark (headphones + wired mic) |
| `haru.server --share` (Gradio HTTPS tunnel) | ✅ | Public HTTPS link; convenience, but traffic goes through Gradio's share servers + anyone with the link can use it — fine for homelab testing, not for a persistent service |
| Plain `http://<spark-ip>:8998` | ❌ | Insecure origin blocks mic |

Recommended persistent setup: **SSH tunnel for audio** (localhost mic) while the
service binds `--host 127.0.0.1 --port 8998`, keeping it off the LAN (matching
the stack's default `BIND_HOST=127.0.0.1` posture). Use **wired** headphones +
mic; Bluetooth adds ≥100 ms.

---

## 5. Inference path (trace)

`python -m haru.server --backend local --host 127.0.0.1 --port 8998`

```mermaid
sequenceDiagram
    participant B as Browser (laptop)
    participant S as haru.server (Spark :8998)
    participant M as Haru-4B model (GPU)

    B->>B: getUserMedia: 24 kHz mono mic (Opus encoder)
    B->>S: WS /api/chat — Ogg/Opus audio frames (KIND_AUDIO)
    S->>S: FrameBuffer: collect decoded mic audio into 133 ms frames
    S->>M: 3200 samples (133 ms) user audio
    M->>M: VibeVoice causal codec encode → 1× 64-d audio latent
    M->>M: LM step (Qwen3.5-4B): latent+prev-text+prev-speech summed at 1 position
    M->>M: MeanFlow MLP head, 1 sampling step → next 64-d latent (+ text token)
    M->>M: VibeVoice decode → 3200 samples (133 ms) model audio
    M-->>S: frame.audio + frame.text
    S->>B: WS audio back (KIND_AUDIO) + text (KIND_TEXT)
    B->>B: AudioWorklet (haru-processor) plays via speakers (WSOLA for jitter/latency)
    Note over B,M: repeats at 7.5 Hz; model is 1 frame ahead (full-duplex)
```

Concrete numbers confirmed from source:
- `SAMPLE_RATE = 24_000`, `FRAME_SAMPLES = 3200` → **133 ms / 7.5 Hz frame**.
- One frame in → one frame out; `start()` returns model frame 0, each `step(user-k)`
  returns model frame `k+1` (model is one frame ahead).
- Codec: **torch backend** by default; **Triton** (`--codec-backend triton`)
  cuts encode/decode from ~6 ms to ~0.7 ms/frame on NVIDIA — enable it for
  real-time headroom (needs Triton + CUDA + bf16; the repo's NVIDIA container
  stack already qualifies).
- API surface: `POST /api/session`, `GET /api/chat` (WebSocket),
  `POST /api/reference_audio`, optional `POST /api/webrtc/offer`.

---

## 6. Staged rollout & acceptance

**Phase A — offline preparation on either Spark**

The host needs the Haru checkout in `~/projects/Haru`, the cached Haru-4B
snapshot, CUDA 13 `ptxas`, a C compiler and Python development headers.
If the system lacks `Python.h`, place the matching development package's
`usr/include` tree under `~/haru-venv/include/haru-python`. The default Triton
backend checks its compiler prerequisites during preparation.

```bash
cd ~/projects/Haru
stack=~/projects/local-llm-stack
"$stack/scripts/haru-server.sh" prepare
"$stack/scripts/haru-server.sh" check
install -Dm644 "$stack/cluster/haru.service.example" ~/.config/systemd/user/haru.service
systemctl --user daemon-reload
systemctl --user is-enabled haru.service  # expected: disabled
systemctl --user is-active haru.service   # expected: inactive
```

**Phase B — approved window only, after coordinated DeepSeek shutdown**

The user service acquires the shared GPU lease and requires at least 16 GiB
available. It uses the cached model offline and listens only on loopback.
Do not enable it at login. A GPU reservation blocks startup; do not remove it.

```bash
systemctl --user start haru.service
journalctl --user -u haru.service -f
# After warmup, require the JSON ready flag, not just HTTP 200:
curl -fsS http://127.0.0.1:8998/api/ready | jq -e '.ready'
# After testing, before restoring DeepSeek:
systemctl --user stop haru.service
```

Acceptance (Phase B):
- [ ] Service runs on **one** Spark node; model loads from `data/huggingface`.
- [ ] `/api/ready` returns `{"ready":true}`.
- [ ] Voice reference uploads + plays back; persona card rendered.
- [ ] Full-duplex: speak over the model and it reacts mid-sentence.
- [ ] SSH-tunnel mic path verified; wired audio latency acceptable.
- [ ] DeepSeek restored after the window; no residual GPU workers / reservation
      left held by Haru (`scripts/haru-server.sh check` shows no worker).

---

## 7. Rollback

- `systemctl --user stop haru.service` stops only Haru and releases its GPU
  lease after the process exits. Confirm the lease is gone before restoring
  DeepSeek. If release fails, inspect the unit journal; never force-clear it.
- No router/LiteLLM/port changes made → nothing to revert on the text stack.
- Checkpoint cached in `data/huggingface` (reuse or delete at leisure).

---

## 8. Open questions / not decided

- **Which node** (`66f1` vs `e8f1`) — choose one free Spark. Both codecs were
  tested live on 66f1; e8f1 still needs a GPU acceptance run.
- **Single-host PyTorch enough?** Yes for one user. Move to **vLLM-Omni**
  (`haru_vllm` + `--backend vllm`) only if multi-concurrent-session or lower
  latency is later required — that is a separate, heavier image build.
- Whether to also seed a `haru/server.sh` helper + systemd unit into the repo
  (`scripts/`) or keep them node-private like `fam-chat-tts`. Recommend the
  former for reproducibility, secrets kept node-side.
