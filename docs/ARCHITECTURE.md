# Vigilume — VLM Worker Complete Architecture

> **Status:** Architecture & Layer Design Complete (12 Layers + Central Engine)  
> **Scope:** Asynchronous Background Video Enrichment Service (`VLM Worker` + Separated `vLLM` GPU Server)

---

## 1. System Role & Two-Plane Separation

Within **Vigilume** (**ASP.NET Core Backend**, **Perception**, **VLM Worker**, **LLM + RAG**), the VLM Worker is an **asynchronous background enrichment service**. It never runs continuously per frame, exposes no HTTP server, and never writes directly to SQL Server or the Vector Database.

The module separates cleanly into two independent planes:

| Plane | Component | Hardware | Core Responsibility |
| :--- | :--- | :---: | :--- |
| **Control Plane** | **VLM Worker (`src/`)** | CPU / I/O Host (next to Shared Storage & RabbitMQ) | Consumes `vlm.jobs` (`prefetch=1`), validates input, loads media, splits clips into **3s chunks @ 8 FPS (`896px`, Q92)**, runs Pass 1 chunk descriptions, merges consecutive similar chunks on **CPU via BERTScore (`F1 >= 0.65`)**, runs Pass 2 group summarization (`vLLM` or `Gemini`), validates structured `VLMOutput`, and publishes confirmed results to `vlm.results`. |
| **Compute Plane** | **GPU Server Engine (`vLLM`)** | Dedicated GPU Host (RunPod / AWS / GCP / Azure / Local) | Loads VLM weights (`Qwen3.5-27B` prod / `Qwen3-VL-8B` dev) into VRAM **once at startup**, manages Vision Encoder, PagedAttention KV-Cache, Automatic Prefix Caching, Chunked Prefill, and Continuous Batching behind `/v1/chat/completions`, `/health`, and `/metrics`. |

---

## 2. High-Level 12-Layer Architecture Diagram

```mermaid
flowchart TB
    RMQ_IN["RabbitMQ: vlm.jobs (or Local JSON)"]
    FS[("Shared Storage: /shared/evidence")]
    RMQ_OUT["RabbitMQ: vlm.results / Local File"]
    DLQ["RabbitMQ: vlm.jobs.dlq"]

    subgraph WORKER["Control Plane: VLM Worker Process (CPU)"]
        ENG["Central Spine: VLMWorkerEngine (src/engine/) + WorkerConfig (.env)"]

        subgraph STAGE_A["Stage A: Inbound Queue & Input Contract"]
            L1["Layer 1: Event Queue Receiver (src/messaging/)"]
            L2["Layer 2: Input Validation - Pydantic v2 (src/validation/)"]
        end

        subgraph STAGE_B["Stage B: Storage & 3s Chunking Pipeline"]
            L3["Layer 3: Clip & Media Loader - PyAV Probe (src/media/)"]
            L4["Layer 4: Preprocessing - 3s @ 8 FPS, 896px Q92 (src/preprocessing/)"]
        end

        subgraph STAGE_C["Stage C: Shared Prompting & Dual-Provider Client"]
            L5["Layer 5: Prompt Builder - Event & Summary Heads (src/prompts/)"]
            L6["Layer 6: Inference Client Factory - vLLM & Gemini + CostEstimator (src/inference/)"]
        end

        subgraph STAGE_D["Stage D: Two-Pass VLM + CPU Semantic Merge"]
            L8["Layer 8: Chunk Description - Pass 1 Sequential (src/services/describer/)"]
            L9["Layer 9: Semantic Chunk Merging - CPU BERTScore >= 0.65 (src/merging/)"]
            L10["Layer 10: Group Summarization - Pass 2 Sequential (src/services/summarizer/)"]
        end

        subgraph STAGE_E["Stage E: Output Contract & Confirmed Delivery"]
            L11["Layer 11: Output Parsing & Validation (src/output/, src/validation/)"]
            L12["Layer 12: VLM Result Sender - ResponseType & ResponseSignal (src/sender/)"]
        end

        ENG -.->|"wires & orchestrates"| STAGE_A
        L1 --> L2 --> L3 --> L4 --> L8 --> L9 --> L10 --> L11 --> L12
        L8 --> L5
        L8 --> L6
        L10 --> L5
        L10 --> L6
    end

    subgraph GPU["Compute Plane: Separated GPU Process"]
        L7["Layer 7: vLLM Server Engine (:8000, max-images=32, 32K ctx)"]
    end

    GEMINI["Optional Cloud LLM: Gemini API (Pass 2 Summary or Vision)"]

    RMQ_IN -->|"prefetch=1"| L1
    FS -->|"reads local media"| L3
    L6 <-->|"HTTPS /v1/chat/completions"| L7
    L6 <-->|"Optional HTTPS (SUMMARY_PROVIDER_TYPE=GEMINI)"| GEMINI
    L12 -->|"Persistent JSON + Confirm"| RMQ_OUT
    L1 -->|"Poison reject(requeue=False)"| DLQ
```

---

## 3. End-to-End Data Flow (Two-Pass VLM + CPU Semantic Merge)

For an example **108-second** surveillance recording clip:

1. **Ingress & Validation (Layers 1–2):** Layer 1 delivers raw UTF-8 JSON bytes (`prefetch=1`) to `VLMWorkerEngine`. Layer 2 decodes and validates them into a frozen Pydantic v2 `VLMInput` (`event_id`, `event_type`, `zone_id`, `clip_path`/`frame_paths`).
2. **Media Probe & Chunking (Layers 3–4):** Layer 3 enforces `SHARED_STORAGE_ROOT` containment and probes video metadata via **PyAV** (without decoding all frames into RAM). Layer 4 splits the clip into **36 chunks** (`3.0s` each @ `8 FPS` ≈ `24 frames/chunk`, merging tails `< 0.5s` into the previous chunk) and encodes resized **`896px` (Q92)** JPEG `bytes` into a uniform `list[MediaChunk]`.
3. **Pass 1 — Chunk Descriptions (Layer 8 via Layers 5–7):** Layer 5 builds the Pass 1 `PromptSpec` **once per job** (`FIXED_VISION_SYSTEM_PROMPT` first for `vLLM` Prefix Caching). Layer 8 sends **36 sequential multimodal requests** through Layer 6 (`VLLMHttpAdapter`) → Layer 7 (`vLLM` GPU) and collects 36 ordered `ChunkDescription`s with token/cost/latency metrics.
4. **CPU Semantic Merging (Layer 9):** `BertScoreCpuScorer` (preloaded once at startup on `device="cpu"` to protect GPU KV-Cache) computes batch pairwise BERTScore F1 across all `35` consecutive pairs. Consecutive chunks merge iff `same event_type AND F1 >= 0.65` (`.env` configurable) → producing `N` continuous `ChunkGroup`s.
5. **Pass 2 — Group Summarization (Layer 10 via Layers 5–7):** Layer 10 iterates sequentially over the `N` groups. Single-chunk groups pass through directly by default (`SUMMARIZE_SINGLE_CHUNK_GROUPS=false`). Multi-chunk groups build a text-only `GroupSummaryPromptBuilder` prompt and call Layer 6's `summary_client` — which can reuse **`vLLM`** or route to **`Gemini`** independently via `.env`.
6. **Structured Output & Confirmed Delivery (Layers 11–12):** Layer 11 assembles and validates a frozen Pydantic v2 `VLMOutput` containing:
   - Timestamped `description` (`[0.0s - 6.0s] ...`),
   - Structured `segments[]` (`SegmentSummary`),
   - Per-chunk `chunks[]` (`ChunkSummary`), and
   - Aggregated `metadata` (`ProcessingMetadata`: providers, models, chunk/group counts, total tokens, latency, and USD cost).
   Layer 12 tags the payload with `ResponseType` (`OK`, `DOMAIN_ERROR`, `INFRA_ERROR`), awaits broker publisher confirmation, and returns `ResponseSignal.PUBLISHED_ACK` before Layer 1 executes `ACK`.

---

## 4. Layer-by-Layer Specification Index

| Layer | Module Name | Package Target | Detailed Spec & UML |
| :---: | :--- | :--- | :--- |
| **Spine** | **Central `VLMWorkerEngine` & `WorkerConfig`** | `src/engine/`, `src/config/`, `src/main.py` | [`layer-00-worker-engine.md`](./layers/layer-00-worker-engine.md) |
| **1** | **Event Queue Receiver** *(+ Local Dev / Mock)* | `src/messaging/` *(mocks in `tests/mocks/`)* | [`layer-01-event-queue-receiver.md`](./layers/layer-01-event-queue-receiver.md) · [`mock`](./layers/layer-01-event-queue-receiver-mock.md) |
| **2** | **Input Validation** | `src/validation/`, `src/domain/` | [`layer-02-input-validation.md`](./layers/layer-02-input-validation.md) |
| **3** | **Clip & Media Loader** | `src/media/` | [`layer-03-media-loader.md`](./layers/layer-03-media-loader.md) |
| **4** | **Preprocessing & Clip Routing (`3s @ 8 FPS`)** | `src/preprocessing/` | [`layer-04-preprocessing.md`](./layers/layer-04-preprocessing.md) |
| **5** | **Prompt Builder (Pass 1 + Pass 2)** | `src/prompts/` | [`layer-05-prompt-builder.md`](./layers/layer-05-prompt-builder.md) |
| **6** | **Inference Client Factory (`vLLM` + `Gemini`)** | `src/inference/` | [`layer-06-inference-client-factory.md`](./layers/layer-06-inference-client-factory.md) |
| **7** | **Server Engine (Separated GPU `vLLM`)** | `scripts/start_vllm_server.sh` | [`layer-07-server-engine.md`](./layers/layer-07-server-engine.md) |
| **8** | **Chunk Description Service (Pass 1)** | `src/services/describer/` | [`layer-08-chunk-description.md`](./layers/layer-08-chunk-description.md) |
| **9** | **Semantic Chunk Merging (CPU BERTScore)** | `src/merging/` | [`layer-09-semantic-merging.md`](./layers/layer-09-semantic-merging.md) |
| **10** | **Group Summarization Service (Pass 2)** | `src/services/summarizer/` | [`layer-10-group-summarization.md`](./layers/layer-10-group-summarization.md) |
| **11** | **Output Parsing & Validation** | `src/output/`, `src/validation/` | [`layer-11-output-parsing-validation.md`](./layers/layer-11-output-parsing-validation.md) |
| **12** | **VLM Result Sender (`ResponseType` / `ResponseSignal`)** | `src/sender/` | [`layer-12-result-sender.md`](./layers/layer-12-result-sender.md) |

---

## 5. Unified Error Boundary & Reliability Guarantees

| Failure Class | Example | Layer 12 Action | Layer 1 Action |
| :--- | :--- | :--- | :--- |
| **Poison Message** | Corrupted JSON or missing `event_id` | Nothing sent | `REJECT_DLQ` → `basic_reject(requeue=False)` straight to `vlm.jobs.dlq` |
| **Permanent Domain / Config Error** | Bad schema (with `event_id`), missing/corrupt clip, empty output, HTTP `401` | Sends `status="error"` (`ResponseType.DOMAIN_ERROR`) | `ACK` (zero retries; Backend marks `Failed`) |
| **Transient Infra Error (Retries Left)** | GPU `vLLM` timeout, `503`, `429` (`delivery_count < 2`) | Nothing sent | `PAUSE_AND_NACK` → `pause_consuming()` **before** `nack(requeue=True)`, poll `/health`, resume |
| **Transient Infra Error (Final Attempt)** | GPU still down on final delivery (`delivery_count >= 2`) | Sends `status="error"` (`ResponseType.INFRA_ERROR`) | `ACK` (prevents Backend from hanging in `Pending`) |
| **Broker Publish Failure** | RabbitMQ disconnects during Layer 12 publish | Returns `ResponseSignal.PUBLISH_FAILED_RETRY` | `NACK_REQUEUE` (never `ACK`s before result is persisted) |

---

## 6. Key Non-Negotiable Architectural Rules

1. **Startup vs. Per-Job Separation:** `WorkerConfig` (loaded once from `.env`) is injected into layer constructors (`__init__`). `VLMInput` is passed strictly as a per-job method parameter.
2. **Zero GPU Contention from CPU Post-Processing:** Layer 9 BERTScore is preloaded once at startup strictly on `device="cpu"`, leaving 100% of GPU VRAM and KV-Cache for `vLLM`.
3. **Context & Token Safety:** At `MAX_IMAGE_SIDE=896`, 24–32 frames/chunk produce `~10.8K–18.5K` visual tokens; with `VLLM_MAX_IMAGES=32` and `VLLM_MAX_MODEL_LEN=32768`, every chunk fits comfortably with `>= 35%` context headroom.
4. **Clean `src/` vs. `tests/mocks/` Separation:** Production adapters and local dev runners (`LocalJsonQueueGateway`, `LocalFileResultSender`) live under `src/`; all unit test doubles (`MockQueueGateway`, `MockInferenceClient`, `MockSimilarityScorer`, `MockResultSender`) live under `tests/mocks/`.
5. **Cloud & Provider Portability:** Switching between RunPod, AWS, Google Cloud, Azure, or splitting Layer 8 (`VLLM`) and Layer 10 (`GEMINI`) requires **zero code changes** — only `.env` updates.
