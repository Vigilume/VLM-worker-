# Vigilume — VLM Worker

This repository (`VLM worker`) is the **Vision-Language Model (VLM) Worker** service for the **Vigilume Intelligent Surveillance Video Analytics** platform.

> [!NOTE]
> **Current Phase: Complete 12-Layer Architecture & UML Design Locked (Ready for Implementation).**  
> Full architecture overview and layer-by-layer UML specifications (Class, Sequence, State Machine diagrams, Data Models, and Test Matrices) are documented in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) and [`docs/layers/`](./docs/layers/).

---

## 1. What This Service Does

The VLM Worker enriches detected surveillance events asynchronously in the background without blocking live operator alerts:

1. **Consumes** event jobs from RabbitMQ (`vlm.jobs`, `prefetch=1`) — or local JSON files during development (`QUEUE_MODE=local_json`).
2. **Validates** incoming UTF-8 JSON bytes into a frozen Pydantic v2 `VLMInput` model (`fight`, `fall`, `normal_scene` with `zone_id`).
3. **Loads & Chunks** recorded clips from Shared Storage using **PyAV (FFmpeg)** into **3-second chunks @ 8 FPS** (`MAX_IMAGE_SIDE=896`, `JPEG_QUALITY=92`, tails `< 0.5s` merged).
4. **Pass 1 — Chunk Descriptions:** Sends sequential multimodal requests per chunk to the separated **`vLLM` GPU Server** (`Qwen3.5-27B` prod / `Qwen3-VL-8B` dev).
5. **CPU Semantic Merging:** Groups consecutive semantically similar chunk descriptions using startup-preloaded **BERTScore F1 on CPU (`>= 0.65`)** so GPU KV-Cache stays 100% protected.
6. **Pass 2 — Group Summarization:** Summarizes multi-chunk groups sequentially via **`vLLM` or `Gemini`** (independently configurable in `.env`; 1-chunk groups pass through by default).
7. **Validates & Publishes** a structured `VLMOutput` (`description`, `segments[]`, `chunks[]`, `metadata` with token & USD cost tracking) to `vlm.results` with publisher confirms before `ACK`ing `vlm.jobs`.

---

## 2. Documentation Index

Start with the complete system overview, then drill into any layer's UML & test spec:

- **[Complete 12-Layer Architecture Overview](./docs/ARCHITECTURE.md)**
- **Central Spine:** [`layer-00-worker-engine.md`](./docs/layers/layer-00-worker-engine.md) — `VLMWorkerEngine`, `WorkerConfig` (`.env`), Unified Error Boundary & Repository Map
- **Layer 1:** [`layer-01-event-queue-receiver.md`](./docs/layers/layer-01-event-queue-receiver.md) · [`layer-01-event-queue-receiver-mock.md`](./docs/layers/layer-01-event-queue-receiver-mock.md) — AMQP Ingress (`aio-pika`), Disposition & Local Dev / Mock
- **Layer 2:** [`layer-02-input-validation.md`](./docs/layers/layer-02-input-validation.md) — Pydantic v2 `VLMInput`, Poison vs. Contract Error Guard
- **Layer 3:** [`layer-03-media-loader.md`](./docs/layers/layer-03-media-loader.md) — `MediaLoader` Interface, Storage Containment & PyAV Metadata Probe
- **Layer 4:** [`layer-04-preprocessing.md`](./docs/layers/layer-04-preprocessing.md) — `3s Chunking → 8 FPS`, Tail-Merge & `896px` Q92 JPEG Encoding
- **Layer 5:** [`layer-05-prompt-builder.md`](./docs/layers/layer-05-prompt-builder.md) — Prefix-Cached Pass 1 Event Heads & Pass 2 `GroupSummaryPromptBuilder`
- **Layer 6:** [`layer-06-inference-client-factory.md`](./docs/layers/layer-06-inference-client-factory.md) — Dual-Provider Factory (`vLLM` + `Gemini`), Thinking Trace & `CostEstimator`
- **Layer 7:** [`layer-07-server-engine.md`](./docs/layers/layer-07-server-engine.md) — Separated `vLLM` GPU Server Launcher (`max-images=32`, Cloud-Portable)
- **Layer 8:** [`layer-08-chunk-description.md`](./docs/layers/layer-08-chunk-description.md) — Pass 1 Sequential Multimodal Chunk Describer
- **Layer 9:** [`layer-09-semantic-merging.md`](./docs/layers/layer-09-semantic-merging.md) — Startup-Preloaded CPU BERTScore Pairwise Merging
- **Layer 10:** [`layer-10-group-summarization.md`](./docs/layers/layer-10-group-summarization.md) — Pass 2 Sequential Group Summarizer (`vLLM` or `Gemini`)
- **Layer 11:** [`layer-11-output-parsing-validation.md`](./docs/layers/layer-11-output-parsing-validation.md) — Structured `VLMOutput` (`segments[]`, `chunks[]`, `metadata`) & Contract Guard
- **Layer 12:** [`layer-12-result-sender.md`](./docs/layers/layer-12-result-sender.md) — `ResultSender` Interface, `ResponseType` & `ResponseSignal` Enums

---

## 3. Repository Layout

```text
VLM worker/
├── README.md
├── .gitignore
├── .env.example                 # Template for all Worker, Provider, BERTScore & vLLM settings
├── scripts/
│   └── start_vllm_server.sh     # Layer 7: Separated GPU vLLM launcher
├── docs/
│   ├── ARCHITECTURE.md          # Master 12-layer architecture overview
│   └── layers/                  # Detailed UML & test specs (layer-00 .. layer-12)
├── src/
│   ├── main.py                  # Entrypoint: loads WorkerConfig, wires Engine & Receiver
│   ├── config/                  # WorkerConfig & frozen sub-configs from .env
│   ├── domain/                  # VLMInput, VLMOutput, SegmentSummary, ChunkSummary, Metadata, exceptions
│   ├── engine/                  # VLMWorkerEngine (central orchestrator & error boundary)
│   ├── messaging/               # Layer 1: QueueReceiverGateway, AioPika, LocalJson, EventQueueReceiver
│   ├── validation/              # Layer 2 (InputValidator) & Layer 11 (OutputValidator)
│   ├── media/                   # Layer 3: MediaLoader & LocalDiskMediaLoader (PyAV)
│   ├── preprocessing/           # Layer 4: VideoChunkPreprocessor (3s @ 8 FPS), ImageSetPreprocessor, FrameEncoder
│   ├── prompts/                 # Layer 5: PromptFactory, Event Heads, GroupSummaryPromptBuilder
│   ├── inference/               # Layer 6: InferenceClientFactory, VLLMHttpAdapter, GeminiAdapter, CostEstimator
│   ├── services/
│   │   ├── describer/           # Layer 8: ChunkDescriptionService (Pass 1)
│   │   └── summarizer/          # Layer 10: GroupSummarizationService (Pass 2)
│   ├── merging/                 # Layer 9: ChunkMerger, SimilarityScorer, BertScoreCpuScorer
│   ├── output/                  # Layer 11: OutputAssembler
│   └── sender/                  # Layer 12: ResultSenderFactory, RabbitMQResultSender, LocalFileResultSender
└── tests/
    ├── mocks/                   # MockQueueGateway, MockInferenceClient, MockSimilarityScorer, MockResultSender
    └── unit/                    # Per-layer & Engine unit tests (L1-TC .. L12-TC, ENG-TC)
```

---

## 4. Development Modes (`.env` Driven)

- **Local Development (No RabbitMQ Needed):** Set `QUEUE_MODE=local_json` and `RESULT_SENDER_MODE=local_file` to process sample clips from a local JSON file and inspect validated outputs in `./outputs/results/`.
- **Production (Backend RabbitMQ Integration):** Set `QUEUE_MODE=rabbitmq` and `RESULT_SENDER_MODE=rabbitmq` — zero changes to `VLMWorkerEngine` or Layers 2–11.
- **Unit Testing (`pytest`):** Inject test doubles from `tests/mocks/` for fast, GPU-free and broker-free verification of every layer.
