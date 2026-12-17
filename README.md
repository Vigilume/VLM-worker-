# Vigilume — VLM Worker Module (MVP Design & Documentation)

This folder (`Surveillance-Video-Analytics/VLM worker`) is the dedicated workspace for the **Vision-Language Model (VLM) Worker** module of the **Vigilume Intelligent Surveillance Video Analytics** platform.

> [!NOTE]
> **Current Phase: Architecture & Design Complete (Pre-Implementation).**
> No application code has been written yet. All architectural decisions, RabbitMQ communication flows, `vLLM` engine guides, UML/Sequence/State Machine models, VRAM calculations, and Backend sync items are documented in [`docs/`](./docs/) to guide clean implementation.

---

## 1. Module Role & Core Boundary

Within Vigilume's four-service architecture (**ASP.NET Core Backend**, **Perception**, **VLM**, **LLM + RAG**), the VLM module is an **asynchronous background enrichment worker**—not a continuous per-frame detector and not an HTTP API server.

It splits cleanly into two independent planes:

| Component | Plane | Responsibility |
| :--- | :--- | :--- |
| **`VLM Worker`** *(this repo folder — we build this)* | **Control / Orchestration Plane** | Consumes jobs from RabbitMQ (`vlm.jobs`), reads `.mp4` clips or `.jpg` frames from Shared File Storage, runs optional SSIM filtering + uniform frame sampling, builds prompts by `event_type`, calls `vLLM` over HTTP/HTTPS, parses output into the JSON contract, publishes to `vlm.results`, and manages `ACK`/`NACK`. |
| **`vLLM` Server** *(off-the-shelf engine — we configure & operate this)* | **Compute / Data Plane** | Loads VLM weights (`Qwen3.5-27B`) into GPU VRAM **once at startup**, manages KV-Cache (PagedAttention, Prefix Caching, Continuous Batching), and exposes OpenAI-compatible `/v1/chat/completions` and `/health` endpoints. |

### Non-Negotiable Architectural Invariants
1. **No HTTP Server in the Worker:** External communication with Vigilume happens strictly over **RabbitMQ AMQP** (`vlm.jobs` → `vlm.results`) and **Shared File Storage** (Claim-Check pattern). Outgoing HTTP is used *only* from `VLM Worker` to `vLLM`.
2. **No Direct Database Writes:** The VLM Worker never touches SQL Server or the Vector Database; the ASP.NET Core Backend owns all persistence.
3. **Zero Hardcoded Knobs:** Hardware URLs, model names/versions, `VLLM_MAX_MODEL_LEN`, `enable_thinking`, `enable_ssim`, `default_max_frames`, `max_image_side`, `parser_mode`, `prefetch_count`, and timeouts are all loaded from `.env` via `WorkerConfig.from_env()`.
4. **Two-Bucket Error Handling (+ Poison Messages):**
   - **Poison Messages** (unparseable JSON or no `event_id`, so no error result can be correlated) → **`basic_reject(requeue=False)`** → straight to `vlm.jobs.dlq`.
   - **Permanent / Domain Errors** (missing file, corrupt clip, invalid input schema) → publish `status: "error"` to `vlm.results` and **`ACK`** (do not retry).
   - **Transient / Infrastructure Errors** (`vLLM` unreachable or HTTP timeout) → **`NACK`** so RabbitMQ Quorum Queue retries up to a bounded limit (`x-delivery-limit = 3`) before routing to the Dead-Letter Queue (`vlm.jobs.dlq`).
5. **The Worker Owns Contract Validation; RabbitMQ Owns Retry Mechanics:** RabbitMQ never inspects payloads, so `InputValidator` (on consume) and `OutputValidator` (before publish) live in the Worker. The Worker *decides* ACK / NACK / reject; RabbitMQ *executes* delivery counting, requeue, and dead-lettering.

---

## 2. Locked MVP Design Summary (`D1`–`D5`)

- **D1 — Hardware & Topology:** Dedicated **NVIDIA A100 80 GB** baseline (RunPod/cloud) running `vLLM`; `VLM Worker` runs next to **Shared Storage** and **RabbitMQ**, sending small resized Base64 JPEG frames over HTTP/HTTPS to `vLLM`. All endpoints configurable for single-host or multi-GPU scaling later.
- **D2 — Model & Precision:** **`Qwen3.5-27B`** in **BF16/FP16** (`~50.29 GiB` weights), `enable_thinking = True` as initial baseline (configurable via `.env`).
- **D3 — Media Pipeline:** `DEFAULT_MAX_FRAMES = 16`, configurable **`ENABLE_SSIM`** toggle (`Clip -> [optional SSIM deduplication] -> Uniform Sampling`), configurable `MAX_IMAGE_SIDE`, and `max_tokens = None` in Worker requests (`--max-model-len` on `vLLM` driven by `.env`).
- **D4 — Prompts & Output Parsing:**
  - **Prompts:** In-code `BasePromptBuilder` (Template Method holding a fixed `FIXED_SYSTEM_PROMPT` to maximize `vLLM` Automatic Prefix Caching) + `PromptFactory` selecting scalable per-event heads (`FallPromptHead`, `FightPromptHead`, `NormalScenePromptHead`).
  - **Parsers:** `ResponseParserFactory` supporting 3 switchable strategies: `DescriptionOnlyParser` (MVP default), `VerdictTextParser`, and `JsonSchemaParser`.
- **D5 — Operations & Resilience:** `PREFETCH_COUNT = 1`, startup `/health` readiness gate before consuming `vlm.jobs`, `HTTP_TIMEOUT_S = 120–180s`, Quorum Queue retries (`3`) → `vlm.jobs.dlq`, and structured per-event latency/token logging.

---

## 3. Documentation Index

Read the design docs in order:

1. [**01 — System Context, RabbitMQ & JSON Contract**](./docs/01-system-context-and-rabbitmq.md)
   - How Vigilume's 4 services communicate, full RabbitMQ glossary, AMQP push flow, 10-event queue draining, failure flows, and the Input/Output JSON contract.
2. [**02 — `vLLM` Inference Engine Deep-Dive Guide**](./docs/02-vllm-inference-engine-guide.md)
   - Worker vs. `vLLM` responsibilities, why weights load once at startup, Prefill vs. Decode batching dynamics, all 5 `vLLM` engineering lessons, and `vLLM` internal systems patterns.
3. [**03 — Worker Architecture & Software Design Patterns**](./docs/03-architecture-and-design-patterns.md)
   - Layered Component Architecture, 5 System Design concepts, Worker SE patterns (Factory + Adapter, Strategy, Template Method, Pipeline, Error Boundary, Input/Output Validators), validation/retry/DLQ ownership table, comparison with Web API (`Controllers – Routers – Models`), and post-MVP runtime model switching.
4. [**04 — UML Class Diagram, Sequence Diagram & State Machine**](./docs/04-uml-sequence-and-state-machine.md)
   - Complete MVP UML Class Diagram (with execution walkthrough), complete Sequence Diagram, Job Lifecycle State Chart, all 3 terminal outcomes, and the State-Transition Test Matrix (`TC-01`–`TC-08`).
5. [**05 — MVP Decisions, `Qwen3.5-27B` VRAM Math, Deployment & Sync Checklist**](./docs/05-mvp-decisions-vram-and-deployment.md)
   - Detailed `D1`–`D5` record, `Qwen3.5-27B` A100 80 GB VRAM math, hybrid RunPod deployment & boot sequence, `.env` variable reference, and the 7-item Backend Team Sync Checklist.

---

## 4. Planned Implementation Package Layout

When implementation begins, code in this folder will follow the layered UML boundaries with zero circular dependencies:

```text
VLM worker/
├── README.md
├── .env.example              # Template for all Worker & vLLM env settings
├── docs/                     # Complete architecture & design documentation
├── src/
│   └── vlm_worker/
│       ├── main.py           # Entrypoint: loads config, checks /health, starts worker
│       ├── config/           # WorkerConfig.from_env(), ProviderType, ParserMode
│       ├── domain/           # VLMInput, VLMOutput, PromptSpec, ParsedVerdict, exceptions
│       ├── media/            # MediaSampler, VideoClipSampler, SSIMFilter, FramePathLoader, Factory
│       ├── prompts/          # BasePromptBuilder, Fall/Fight/NormalScene Heads, PromptFactory
│       ├── inference/        # InferenceClient, VLLMHttpAdapter, InferenceClientFactory
│       ├── parsers/          # ResponseParser, DescriptionOnly/VerdictText/JsonSchema, Factory
│       ├── app/              # EventProcessor (4-step orchestration pipeline)
│       ├── messaging/        # VLMWorker (AMQP consumer, publisher, ACK/NACK/reject boundary)
│       └── validation/       # InputValidator, OutputValidator, contract exceptions
└── tests/                    # Unit & state-transition tests (TC-01..TC-06)
```

---

## 5. Next Steps Before Implementation

1. **Backend Sync:** Confirm the 7 checklist items in [`docs/05-mvp-decisions-vram-and-deployment.md`](./docs/05-mvp-decisions-vram-and-deployment.md#5-backend-team-sync-checklist) (exact queue names, Quorum Queue `x-delivery-limit: 3`, `/shared/evidence` mount path, `message_id` placement, `status: "error"` handling, DLQ ownership/replay, and instant redelivery / retry delay).
2. **Unit-Tested Skeleton (No GPU Needed):** Build `src/vlm_worker/` matching the UML and verify `TC-01`–`TC-04`, `TC-07`, and `TC-08` using a mocked `InferenceClient`.
3. **Live RunPod A100 Integration:** Launch `vLLM` with `Qwen3.5-27B` BF16, connect `VLM Worker` + RabbitMQ, verify `TC-05`–`TC-06` (retries/DLQ), and log real latencies.
