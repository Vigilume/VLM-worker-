# Vigilume — VLM Worker

This repository (`VLM worker`) is the **Vision-Language Model (VLM) Worker** service for the **Vigilume Intelligent Surveillance Video Analytics** platform.

> [!NOTE]
> **Current phase: implemented and tested (v1.0.0).** All 12 layers and the central `VLMWorkerEngine` are implemented in [`src/`](./src/)
> following the design in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) and [`docs/layers/`](./docs/layers/).
> The test suite (`tests/`, 228 tests) covers every layer's test matrix (L1-TC … L12-TC, ENG-TC) plus end-to-end runs over real HTTP with real video files.

**Start here:**

| I want to … | Read |
| :--- | :--- |
| run the worker alone on a RunPod GPU, from clips to result JSON | **[`docs/RUNPOD_GUIDE.md`](./docs/RUNPOD_GUIDE.md)** |
| connect the Backend (RabbitMQ, results, deployment as a service) | **[`docs/BACKEND_INTEGRATION.md`](./docs/BACKEND_INTEGRATION.md)** |
| know the exact message fields | [`docs/VLM_CONTRACT.md`](./docs/VLM_CONTRACT.md) |
| understand the design | [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) |

---

## 1. What This Service Does

The VLM Worker enriches detected surveillance events asynchronously in the background without blocking live operator alerts:

1. **Consumes** event jobs from RabbitMQ (`vlm.jobs`, `prefetch=1`) — or local JSON files during development (`QUEUE_MODE=local_json`).
2. **Validates** incoming UTF-8 JSON bytes into a frozen Pydantic v2 `VLMInput` model (`fight`, `fall`, `abandoned_object`, `normal_scene` with `is_fight`, `is_fall`, `is_abandoned_object`, and `zone_id`).
3. **Loads & Chunks** recorded clips from Shared Storage using **PyAV (FFmpeg)** into **3-second chunks @ 8 FPS** (`MAX_IMAGE_SIDE=896`, `JPEG_QUALITY=92`, tails `< 0.5s` merged).
4. **Pass 1 — Chunk Descriptions:** Sends sequential multimodal requests per chunk to the separated **`vLLM` GPU Server** (`Qwen3.5-27B` prod / `Qwen3-VL-8B` dev).
5. **CPU Semantic Merging:** Groups consecutive semantically similar chunk descriptions with matching per-chunk `event_type` using startup-preloaded **BERTScore F1 on CPU (`>= 0.30`, baseline-rescaled)** so GPU KV-Cache stays 100% protected.
6. **Pass 2 — Group Summarization:** Summarizes multi-chunk groups sequentially via **`vLLM` or `Gemini`** (independently configurable in `.env`; 1-chunk groups pass through by default).
7. **Validates & Publishes** a structured `VLMOutput` (`description`, `segments[]`, `chunks[]`, `metadata` with token & USD cost tracking) to `vlm.results` with publisher confirms before `ACK`ing `vlm.jobs`.

```text
jobs.json / vlm.jobs ─► L1 receive ─► L2 validate ─► L3 load ─► L4 3 s chunks @ 8 FPS ─► L5 prompts
                                                                                         │
results/*.json / vlm.results ◄─ L12 send ◄─ L11 validate ◄─ L10 Pass 2 ◄─ L9 merge ◄─ L8 Pass 1 ─► vLLM (GPU, L7)
```

---

## 2. Quick Start (local, no GPU, about 5 minutes)

This runs the **whole pipeline** on your PC with a *fake* vLLM server (canned answers), so you can see the input → output
flow before renting a GPU. Python **3.10+** is required. FFmpeg comes inside the `av` package.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env                   # Windows: copy .env.example .env
python scripts/make_sample_media.py    # synthetic clips + samples/sample_jobs.json (5 jobs)

# terminal 1: fake GPU server
python scripts/run_fake_vllm.py --port 8000
# terminal 2: the worker
python -m src.main --env-file .env
```

Results appear in `outputs/results/<event_id>.json`; the broken sample message goes to `outputs/dlq.jsonl`.
The first run downloads the BERTScore model (`roberta-large`, about 1.4 GB). For a faster, smaller dry run, set
`BERTSCORE_MODEL_TYPE=prajjwal1/bert-tiny`, `BERTSCORE_NUM_LAYERS=2`, `BERTSCORE_RESCALE_WITH_BASELINE=false` in `.env`.

**With a real GPU:** follow [`docs/RUNPOD_GUIDE.md`](./docs/RUNPOD_GUIDE.md): start vLLM with
`bash scripts/start_vllm_server.sh .env`, check it with `python scripts/check_vllm.py`, then run the worker the same way.

---

## 3. Running the Tests

```bash
python -m pytest -q                       # everything (about 1 minute)
python -m pytest -q -m "not integration"  # unit tests only (about 10 seconds)
python -m pytest -q -m bertscore          # real BERTScore on CPU (downloads prajjwal1/bert-tiny, about 17 MB)
```

| Suite | What it proves |
| :--- | :--- |
| `tests/unit/test_l01_receiver.py` … `test_l12_sender.py` | each layer's test matrix from `docs/layers/` (dispositions, pause-before-nack, poison vs contract errors, path containment, 3 s/8 FPS windows, tail merge, prompts, HTTP adapters, merging, output invariants, publishing) |
| `tests/unit/test_engine.py` | `VLMWorkerEngine` error boundary: ok / domain / infra / final-attempt / publish-retry / serialization fallback / split providers and cost |
| `tests/integration/test_e2e_local.py` | real receiver + real HTTP adapter + real MP4/JPEG decoding against a fake OpenAI-compatible server; GPU outage then recovery, GPU down on all attempts, wrong API key |
| `tests/integration/test_bertscore_real.py` | real BERTScore on CPU and the real CLI (`python -m src.main`) as a subprocess |
| `tests/integration/test_vllm_launcher.py` | `scripts/start_vllm_server.sh` builds the right `vllm serve` command from `.env` |

The suite passes on Python 3.10 and 3.13 (Windows). Without `torch`/`bert-score` installed, the real-BERTScore tests are
skipped and everything else still runs.

---

## 4. Documentation Index

- **[RunPod guide — run it alone on a GPU, step by step](./docs/RUNPOD_GUIDE.md)**
- **[Backend integration — RabbitMQ, results, deployment as a process](./docs/BACKEND_INTEGRATION.md)**
- **[Integration contract — input and output fields](./docs/VLM_CONTRACT.md)**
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

## 5. Repository Layout

```text
VLM worker/
├── README.md
├── .env.example                 # every Worker, Provider, BERTScore & vLLM setting, with comments
├── requirements.txt             # runtime dependencies (torch installed separately, CPU build is enough)
├── requirements-dev.txt         # pytest, pytest-asyncio
├── pyproject.toml               # pytest configuration and markers
├── Dockerfile                   # CPU-only worker image (vLLM runs in its own container/host)
├── docker-compose.vllm.yml      # optional containerised vLLM GPU server (Layer 7)
├── scripts/
│   ├── start_vllm_server.sh     # Layer 7: separated GPU vLLM launcher (reads VLLM_* from .env)
│   ├── check_vllm.py            # smoke test: /health + one Pass 1 and one Pass 2 request
│   ├── run_fake_vllm.py         # GPU-free fake vLLM server for dry runs and Backend tests
│   └── make_sample_media.py     # synthetic clips/frames + samples/sample_jobs.json
├── docs/
│   ├── RUNPOD_GUIDE.md          # step-by-step GPU run without the Backend
│   ├── BACKEND_INTEGRATION.md   # RabbitMQ topology, publishing, consuming, deployment
│   ├── VLM_CONTRACT.md          # input/output message contract
│   ├── ARCHITECTURE.md          # master 12-layer architecture overview
│   └── layers/                  # detailed UML & test specs (layer-00 .. layer-12)
├── src/
│   ├── main.py                  # entrypoint: loads WorkerConfig, wires Engine & Receiver, exit codes 0/1/2
│   ├── logging_setup.py         # text or JSON (one object per line) logs
│   ├── config/                  # WorkerConfig & frozen sub-configs from .env
│   ├── domain/                  # enums, exceptions, VLMInput, VLMOutput, internal dataclasses
│   ├── engine/                  # VLMWorkerEngine (central orchestrator & error boundary)
│   ├── messaging/               # Layer 1: gateways (aio-pika, local JSON, in-memory) & EventQueueReceiver
│   ├── validation/              # Layer 2 (InputValidator) & Layer 11 (OutputValidator)
│   ├── media/                   # Layer 3: MediaLoader & LocalDiskMediaLoader (PyAV)
│   ├── preprocessing/           # Layer 4: VideoChunkPreprocessor (3s @ 8 FPS), ImageSetPreprocessor, FrameEncoder
│   ├── prompts/                 # Layer 5: PromptFactory, event heads, GroupSummaryPromptBuilder
│   ├── inference/               # Layer 6: InferenceClientFactory, VLLMHttpAdapter, GeminiAdapter, CostEstimator
│   ├── services/
│   │   ├── describer/           # Layer 8: ChunkDescriptionService (Pass 1)
│   │   └── summarizer/          # Layer 10: GroupSummarizationService (Pass 2)
│   ├── merging/                 # Layer 9: ChunkMerger, SimilarityScorer, BertScoreCpuScorer
│   ├── output/                  # Layer 11: OutputAssembler
│   └── sender/                  # Layer 12: ResultSenderFactory, RabbitMQResultSender, LocalFileResultSender
└── tests/
    ├── conftest.py              # media builders (real MP4/JPEG), config & engine factories
    ├── mocks/                   # MockQueueGateway, MockInferenceClient, MockSimilarityScorer, MockResultSender
    ├── unit/                    # per-layer & Engine tests (L1-TC .. L12-TC, ENG-TC)
    └── integration/             # end-to-end over HTTP, real BERTScore, vLLM launcher
```

---

## 6. Development Modes (`.env` Driven)

- **Local development (no RabbitMQ):** `QUEUE_MODE=local_json` and `RESULT_SENDER_MODE=local_file` process jobs from
  `LOCAL_JOBS_FILE` and write validated results to `./outputs/results/`. Poison messages go to `LOCAL_DLQ_FILE`.
- **Production (Backend RabbitMQ integration):** `QUEUE_MODE=rabbitmq` and `RESULT_SENDER_MODE=rabbitmq`, with no changes to
  `VLMWorkerEngine` or Layers 2–11. See [`docs/BACKEND_INTEGRATION.md`](./docs/BACKEND_INTEGRATION.md).
- **No GPU:** `python scripts/run_fake_vllm.py` stands in for the vLLM server.
- **Unit testing (`pytest`):** test doubles from `tests/mocks/` give fast, GPU-free and broker-free tests of every layer.

Real environment variables always override `.env`. Invalid settings stop the worker at startup (exit code 2) with a list of
every bad variable.

---

## 7. Implementation Notes

Decisions taken where the design documents left room:

- **BERTScore is baseline-rescaled** (`BERTSCORE_RESCALE_WITH_BASELINE=true`). Raw BERTScore F1 is about 0.83 or higher even for
  unrelated sentences, so rescaling spreads same-scene continuations (~0.30–0.50) away from unrelated text (~0.0–0.15), making the
  default `0.30` threshold work cleanly alongside per-chunk `event_type` phase boundaries.
- **Unknown `event_type`** with a valid `event_id` is a contract error: the worker sends a `domain_error` result and echoes
  `event_type="normal_scene"`, because the output enum cannot carry the unknown value.
- **Unexpected internal exceptions** become a `domain_error` result (`Internal worker error: …`) and the job is acked, so a bug
  cannot cause an endless redelivery loop.
- **Result serialization failure** triggers one minimal error result; if even that fails, the job is rejected to the DLQ.
- **Provider HTTP 400/401/403/404** (bad model name, key, or request) are `domain_error` with the provider and status in
  `error`. Retrying the same request would not help. 429/5xx/timeouts are transient and trigger pause, requeue and retry.
- CPU-heavy steps (decoding, JPEG encoding, BERTScore) run in worker threads, so AMQP heartbeats keep flowing during long jobs.
