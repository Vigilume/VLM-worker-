# Layer 7 — Server Engine (Separated GPU Script — `vLLM`)

> **Status:** Locked & Documented  
> **Plane:** Compute Plane (Dedicated GPU Process — Independent of VLM Worker)  
> **Launcher Target:** `scripts/start_vllm_server.sh` + optional `docker-compose.vllm.yml`

---

## 1. Role & Strict Boundary

Layer 7 is the **separated GPU inference engine (`vLLM`)** running in its own process (and optionally on its own GPU host or cloud VM — RunPod, AWS, Google Cloud, or Azure). It loads the VLM weights into GPU VRAM **once at startup** and stays hot continuously so Worker restarts or prompt updates never trigger a 30–60s model reload.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Loading VLM weights into GPU VRAM once at startup (`Qwen3.5-27B` or `Qwen3-8B` via `.env`) | RabbitMQ queues, `ACK`/`NACK`, or JSON contracts (**Layers 1–2, 12**) |
| Running Vision Encoder, PagedAttention KV-Cache, Automatic Prefix Caching, Chunked Prefill, and Continuous Batching | Reading `.mp4`/`.jpg` files from Shared Storage (**Layer 3**) |
| Serving **Pass 1** (Layer 8 multimodal chunk descriptions) and **Pass 2** (Layer 10 text-only group summarization) over OpenAI-compatible HTTP | 3-second chunking, 8 FPS sampling, or JPEG resizing (**Layer 4**) |
| Exposing `POST /v1/chat/completions`, `GET /health` (readiness gate), and `GET /metrics` (Prometheus) | BERTScore semantic merging (runs on **CPU** in **Layer 9** to protect GPU KV-Cache) |
| Enforcing optional Bearer auth (`--api-key` from `VLLM_API_KEY`) | |

---

## 2. Locked Design Decisions

1. **`.env`-Driven Model Selection with Two Documented Presets:**
   - **Production Baseline:** `Qwen/Qwen3.5-27B` in `bfloat16` on 1× NVIDIA A100 80 GB (`~50.3 GiB` weights + `~2 GiB` KV-Cache @ `32K` context).
   - **Lightweight / Dev Preset:** `Qwen/Qwen3-VL-8B-Instruct` in `bfloat16` (fits 24 GB GPUs like L4/RTX 4090 for faster iteration).
2. **Tuned for `3s @ 8 FPS` + `896px` + Two-Pass Inference:**
   - **`--limit-mm-per-prompt '{"image": 32}'`:** Raised from `16` to `32` so 24-frame chunks (and up to 28-frame merged-tail chunks from Layer 4) never hit a multimodal limit error.
   - **`--enable-prefix-caching`:** Caches both `FIXED_VISION_SYSTEM_PROMPT` (Pass 1) and `FIXED_SUMMARY_SYSTEM_PROMPT` (Pass 2) across all requests.
   - **`--enable-chunked-prefill`:** Prevents large 24-frame vision prefills from stalling concurrent decode steps.
   - **`--max-num-seqs 4`:** Enables Continuous Batching when Layer 8 or Layer 10 dispatches concurrent chunk/group requests.
3. **Cloud-Portable Packaging (RunPod / AWS / GCP / Azure / Local):**
   - Launched via a standalone script (`scripts/start_vllm_server.sh`) reading all flags from `.env`, plus an optional `docker-compose.vllm.yml` for containerized cloud deployments.
   - Migrating from RunPod to AWS, Google Cloud, or Azure later requires **zero Worker changes** — only updating `VLLM_BASE_URL` and `VLLM_API_KEY` in `.env`.
4. **Endpoint Security:**
   - Supports optional `--api-key` from `VLLM_API_KEY` in `.env`.
   - For cloud deployments (RunPod, AWS, GCP, Azure), keep the server inside a private VPC / WireGuard / Tailscale tunnel or restricted IP allowlist behind TLS rather than exposing an unauthenticated public port.

---

## 3. `.env` Server Configuration Table

| `.env` Variable | Production Default (`27B`) | Dev Preset (`8B`) | Description |
| :--- | :---: | :---: | :--- |
| `VLLM_MODEL` | `Qwen/Qwen3.5-27B` | `Qwen/Qwen3-VL-8B-Instruct` | Hugging Face repo ID or local model weights path. |
| `VLLM_HOST` | `0.0.0.0` | `0.0.0.0` | Bind interface for the HTTP server. |
| `VLLM_PORT` | `8000` | `8000` | HTTP listening port. |
| `VLLM_DTYPE` | `bfloat16` | `bfloat16` | Weight precision (`bfloat16` on Ampere+, `float16` on T4). |
| `VLLM_GPU_MEM_UTIL` | `0.90` | `0.85` | Fraction of GPU VRAM reserved by `vLLM` at startup. |
| `VLLM_MAX_MODEL_LEN` | `32768` | `32768` | Max combined input + output token context window. |
| `VLLM_MAX_IMAGES` | `32` | `32` | Passed to `--limit-mm-per-prompt` (covers 24–28 frames/chunk). |
| `VLLM_MAX_NUM_SEQS` | `4` | `4` | Max concurrent sequences scheduled by Continuous Batching. |
| `VLLM_TENSOR_PARALLEL` | `1` | `1` | Number of GPUs for tensor parallelism (`1` for single GPU). |
| `VLLM_API_KEY` | *(secret or `EMPTY`)* | `EMPTY` | Optional Bearer token enforced via `--api-key`. |

---

## 4. UML Component & Deployment Diagram

```mermaid
flowchart LR
    subgraph WORKER["Control Plane: VLM Worker Host (CPU)"]
        L6["Layer 6: VLLMHttpAdapter (httpx.AsyncClient)"]
        L9["Layer 9: BERTScore Merge (CPU Only - Zero GPU Usage)"]
    end

    subgraph GPU_HOST["Compute Plane: GPU Host (RunPod / AWS / GCP / Azure / Local)"]
        SCRIPT["start_vllm_server.sh (.env flags)"]
        subgraph VLLM["Layer 7: vLLM Server Process (:8000)"]
            API["OpenAI HTTP API (/v1/chat/completions, /health, /metrics)"]
            VE["Vision Encoder (JPEG -> Visual Tokens)"]
            CACHE["PagedAttention KV-Cache + Prefix Cache"]
            SCHED["Continuous Batching + Chunked Prefill Scheduler"]
            LLM["VLM Weights in VRAM (Loaded Once)"]
            API --> VE --> CACHE --> SCHED --> LLM
        end
        SCRIPT -.->|"launches once"| VLLM
    end

    L6 <-->|"HTTPS + Optional Bearer Key (Pass 1 Vision & Pass 2 Text)"| API
```

---

## 5. UML Sequence Diagram (Boot & Two-Pass Serving)

```mermaid
sequenceDiagram
    participant OPS as Launcher Script (start_vllm_server.sh)
    participant VLLM as Layer 7: vLLM GPU Server
    participant L1 as Layer 1 / Engine (Startup Gate)
    participant L6 as Layer 6: VLLMHttpAdapter

    Note over OPS,VLLM: Cold Boot (Runs Once)
    OPS->>VLLM: start with .env flags (model, dtype, max-images=32, prefix-caching)
    VLLM->>VLLM: load model weights into GPU VRAM (20-60s)
    VLLM->>VLLM: allocate PagedAttention KV-Cache pool

    Note over L1,VLLM: Worker Readiness Gate
    loop Poll until weights are hot
        L1->>VLLM: GET /health
        VLLM-->>L1: 200 OK
    end

    Note over L6,VLLM: Pass 1 - Multimodal Chunk Description (Layer 8)
    L6->>VLLM: POST /v1/chat/completions (24 resized JPEGs + FIXED_VISION_SYSTEM_PROMPT)
    VLLM->>VLLM: Vision Encoder + Prefix Cache Hit + Prefill/Decode
    VLLM-->>L6: 200 OK (chunk description + thinking + token usage)

    Note over L6,VLLM: Pass 2 - Text-Only Group Summarization (Layer 10)
    L6->>VLLM: POST /v1/chat/completions (merged group text + FIXED_SUMMARY_SYSTEM_PROMPT)
    VLLM->>VLLM: Prefix Cache Hit + Fast Text Decode (zero vision tokens)
    VLLM-->>L6: 200 OK (group summary + token usage)
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> Booting : start_vllm_server.sh launched

    Booting --> LoadingWeights : .env flags parsed
    LoadingWeights --> InitializingKVCache : weights loaded in VRAM
    LoadingWeights --> Crashed : OOM or invalid model path

    InitializingKVCache --> Ready : GET /health returns 200 OK
    InitializingKVCache --> Crashed : insufficient VRAM for KV-Cache

    Ready --> ProcessingBatch : Pass 1 (vision) or Pass 2 (text) request arrives
    ProcessingBatch --> Ready : all active sequences finished
    ProcessingBatch --> Overloaded : queue full or GPU timeout

    Overloaded --> Ready : backlog drained (Worker retries via Layer 1)

    Ready --> ShuttingDown : SIGTERM / pod stop
    ShuttingDown --> [*] : VRAM released cleanly
    Crashed --> [*]
```

---

## 7. Layer 7 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L7-TC-01`** | Cold boot via `start_vllm_server.sh` | Server loads weights once; `GET /health` returns `200 OK` only after weights & KV-Cache are ready. |
| **`L7-TC-02`** | Pass 1 multimodal request with `28` `896×504` JPEG frames | Accepted cleanly under `--limit-mm-per-prompt '{"image": 32}'` and returns valid description + token usage. |
| **`L7-TC-03`** | Pass 2 text-only summarization request | Completes rapidly with zero vision tokens and hits Prefix Cache on repeated groups. |
| **`L7-TC-04`** | Concurrent requests (`4` chunks at once) | Continuous Batching handles all 4 cleanly without OOM under `--max-num-seqs 4`. |
| **`L7-TC-05`** | Auth check with `VLLM_API_KEY` enabled | Missing/wrong Bearer token returns `401 Unauthorized`; valid token returns `200 OK`. |
| **`L7-TC-06`** | Prometheus observability check | `GET /metrics` exposes `vllm:gpu_cache_usage_perc`, `vllm:num_requests_waiting`, and TTFT histograms. |
