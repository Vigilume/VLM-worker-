# Central Spine — `VLMWorkerEngine`, `WorkerConfig` & Application Bootstrap

> **Status:** Locked & Documented (Aligned Across All 12 Layers)  
> **Plane:** Control Plane (Central Application Orchestrator & Error Boundary)  
> **Package Targets:** `src/engine/` · `src/config/` · `src/main.py`

---

## 1. Role & Strict Boundary

`VLMWorkerEngine` is the **central orchestrator** that connects **Layers 1 through 12** into one cohesive, testable pipeline without duplicating any layer's internal logic.

- **At Startup (`__init__` / `from_config`):** Reads the single `.env` file into a frozen **`WorkerConfig`**, wires every layer dependency **once** (including preloading CPU BERTScore and creating Vision + Summary `InferenceClient` instances), and exposes `health_check()` for Layer 1's GPU readiness gate.
- **Per Job (`handle(msg: RawMessage)`):** Drives the short-lived `VLMInput` across Layers 2 → 12, tracks end-to-end wall-clock latency and aggregated token/cost telemetry, enforces the **Unified Error Boundary**, delegates outbound delivery to **Layer 12 (`ResultSender`)**, and returns an **`EngineDisposition`** to **Layer 1 (`EventQueueReceiver`)**.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Loading & validating `WorkerConfig` from `.env` once at startup | AMQP socket management or calling `basic_ack`/`basic_nack` (**Layer 1**) |
| Dependency Injection wiring of all layer interfaces (`from_config`) | Schema rules, PyAV decoding, JPEG encoding, or prompt text (**Layers 2–5**) |
| Sequencing per-job execution: Validate → Load → Preprocess → Describe → Merge → Summarize → Validate Output → Send | HTTP payloads, GPU `vLLM` process, or BERTScore math (**Layers 6–7, 9**) |
| Aggregating Pass 1 + Pass 2 tokens, cost, and latency into `ProcessingMetadata` | Serializing or writing `vlm.results` payloads directly (**Layer 12**) |
| Mapping all exceptions & retry counts (`delivery_count`) to `ResponseType` (Layer 12) and `EngineDisposition` (Layer 1) | |

---

## 2. Master `WorkerConfig` Composition (Single `.env` File)

`WorkerConfig.from_env()` parses `.env` once at startup and groups settings into frozen typed sub-configs injected into each layer's `__init__`:

| Sub-Config Attribute | Type | Injected Into | Key `.env` Variables |
| :--- | :--- | :--- | :--- |
| `config.queue` | `QueueConfig` | **Layer 1** (`EventQueueReceiver`) | `QUEUE_MODE`, `RABBITMQ_URL`, `VLM_JOBS_QUEUE`, `LOCAL_JOBS_FILE`, `PREFETCH_COUNT`, `MAX_DELIVERY_ATTEMPTS`, `HEALTH_POLL_INTERVAL_S` |
| `config.storage` | `StorageConfig` | **Layer 3** (`LocalDiskMediaLoader`) | `SHARED_STORAGE_ROOT`, `MAX_FILE_SIZE_MB`, `MIN_CLIP_DURATION_S` |
| `config.preprocessing` | `PreprocessingConfig` | **Layer 4** (`MediaPreprocessorFactory`) | `CHUNK_DURATION_S` (`3.0`), `TARGET_FPS` (`8.0`), `MIN_TAIL_CHUNK_S` (`0.5`), `MAX_IMAGE_SIDE` (`896`), `JPEG_QUALITY` (`92`), `DEFAULT_MAX_FRAMES` (`16`) |
| `config.vision_inference` | `InferenceConfig` | **Layer 6 → Layer 8** (Pass 1 Vision) | `VISION_PROVIDER_TYPE` (`VLLM`), `VISION_MODEL_NAME`, `VLLM_BASE_URL`, `VLLM_API_KEY`, `GEMINI_API_KEY`, `ENABLE_THINKING`, `HTTP_TIMEOUT_S`, `INPUT_PRICE_PER_1M_TOKENS`, `OUTPUT_PRICE_PER_1M_TOKENS` |
| `config.summary_inference` | `InferenceConfig` | **Layer 6 → Layer 10** (Pass 2 Summary) | `SUMMARY_PROVIDER_TYPE` *(inherits Vision if unset)*, `SUMMARY_MODEL_NAME`, `SUMMARY_INPUT_PRICE_PER_1M_TOKENS`, `SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS` |
| `config.merging` | `MergingConfig` | **Layer 9** (`ChunkMerger` + `BertScoreCpuScorer`) | `MERGE_SIMILARITY_THRESHOLD` (`0.65`), `BERTSCORE_LANG` (`en`), `BERTSCORE_MODEL_TYPE`, `BERTSCORE_DEVICE` (`cpu`), `MAX_CHUNKS_PER_GROUP` |
| `config.summarization` | `SummarizationConfig` | **Layer 10** (`GroupSummarizationService`) | `SUMMARIZE_SINGLE_CHUNK_GROUPS` (`false`) |
| `config.sender` | `SenderConfig` | **Layer 12** (`ResultSenderFactory`) | `RESULT_SENDER_MODE`, `VLM_RESULTS_QUEUE`, `LOCAL_RESULTS_DIR`, `PUBLISH_TIMEOUT_S` |

*(Layer 7 `vLLM` Server reads its `VLLM_*` startup flags from the same `.env` via `scripts/start_vllm_server.sh`.)*

---

## 3. Unified Error Boundary & Disposition Mapping

Every outcome inside `VLMWorkerEngine.handle(msg)` maps deterministically to a **Layer 12 `ResponseType`** (if an `event_id` exists) and a **Layer 1 `EngineDisposition`**:

| Scenario / Exception Caught | Source Layer(s) | Sent via Layer 12? | `ResponseType` | Returned `EngineDisposition` (Layer 1 Action) |
| :--- | :--- | :---: | :---: | :--- |
| **Normal Completion** | All Layers 2–11 succeed | **Yes** (`status="ok"`) | `OK` | **`ACK`** *(if `PUBLISHED_ACK`)* · **`NACK_REQUEUE`** *(if `PUBLISH_FAILED_RETRY`)* |
| **`PoisonMessageError`** *(bad JSON or missing `event_id`)* | Layer 2 | **No** *(no `event_id` to correlate)* | — | **`REJECT_DLQ`** → `reject(requeue=False)` straight to `vlm.jobs.dlq` |
| **Permanent Domain / Config Error** (`InputContractError`, `MediaDomainError`, `UnknownEventTypeError`, `InferenceConfigError`, `ChunkDescriptionError`, `GroupSummarizationError`) | Layers 2, 3, 4, 5, 6, 8, 10 | **Yes** (`status="error"`) | `DOMAIN_ERROR` | **`ACK`** *(zero retries; Backend marks event `Failed`)* |
| **Transient `InferenceInfraError`** with **retries left** (`msg.delivery_count < max_delivery_attempts - 1`) | Layers 6, 8, 10 | **No** *(will retry)* | — | **`PAUSE_AND_NACK`** → pause consuming, `NACK(requeue=True)`, wait for `/health`, resume |
| **Transient `InferenceInfraError`** on **final attempt** (`msg.delivery_count >= max_delivery_attempts - 1`) | Layers 6, 8, 10 | **Yes** (`status="error"`) | `INFRA_ERROR` | **`ACK`** *(prevents Backend from hanging forever in `Pending`)* |

---

## 4. Master UML Class Diagram

```mermaid
classDiagram
    class WorkerConfig {
        <<dataclass, frozen>>
        +QueueConfig queue
        +StorageConfig storage
        +PreprocessingConfig preprocessing
        +InferenceConfig vision_inference
        +InferenceConfig summary_inference
        +MergingConfig merging
        +SummarizationConfig summarization
        +SenderConfig sender
        +from_env()$ WorkerConfig
    }

    class VLMWorkerEngine {
        <<Central Orchestrator - src/engine/>>
        -WorkerConfig config
        -InputValidator input_validator
        -MediaLoader media_loader
        -MediaPreprocessorFactory preprocessor_factory
        -InferenceClient vision_client
        -InferenceClient summary_client
        -ChunkDescriptionService chunk_describer
        -ChunkMerger chunk_merger
        -GroupSummarizationService group_summarizer
        -OutputAssembler output_assembler
        -OutputValidator output_validator
        -ResultSender result_sender
        +from_config(config: WorkerConfig, mq_channel: Any?)$ VLMWorkerEngine
        +health_check() async bool
        +handle(msg: RawMessage) async EngineDisposition
        +close() async void
        -run_pipeline(job: VLMInput) async VLMOutput
        -send_and_map_signal(output: VLMOutput, resp_type: ResponseType, corr_id: string?) async EngineDisposition
    }

    class EventQueueReceiver { <<Layer 1>> }
    class InputValidator { <<Layer 2>> }
    class MediaLoader { <<Layer 3 interface>> }
    class MediaPreprocessorFactory { <<Layer 4>> }
    class PromptFactory { <<Layer 5>> }
    class InferenceClientFactory { <<Layer 6>> }
    class ChunkDescriptionService { <<Layer 8>> }
    class ChunkMerger { <<Layer 9>> }
    class GroupSummarizationService { <<Layer 10>> }
    class OutputAssembler { <<Layer 11>> }
    class OutputValidator { <<Layer 11>> }
    class ResultSender { <<Layer 12 interface>> }

    EventQueueReceiver --> VLMWorkerEngine : dispatches RawMessage and polls health_check()
    VLMWorkerEngine --> WorkerConfig : configured once at startup
    VLMWorkerEngine --> InputValidator : 1. validate(msg.body)
    VLMWorkerEngine --> MediaLoader : 2. load(job)
    VLMWorkerEngine --> MediaPreprocessorFactory : 3. preprocess(media, job)
    VLMWorkerEngine ..> InferenceClientFactory : creates vision and summary clients
    VLMWorkerEngine --> ChunkDescriptionService : 4. describe_all(chunks, job)
    ChunkDescriptionService --> PromptFactory : Pass 1 prompt
    VLMWorkerEngine --> ChunkMerger : 5. merge(chunk_descriptions)
    VLMWorkerEngine --> GroupSummarizationService : 6. summarize_all(groups, job)
    GroupSummarizationService --> PromptFactory : Pass 2 prompt
    VLMWorkerEngine --> OutputAssembler : 7. build_success / build_error
    VLMWorkerEngine --> OutputValidator : 8. validate(output)
    VLMWorkerEngine --> ResultSender : 9. send(output, response_type)
```

---

## 5. Master End-to-End UML Sequence Diagram

```mermaid
sequenceDiagram
    participant L1 as Layer 1: EventQueueReceiver
    participant ENG as VLMWorkerEngine
    participant L2 as Layer 2: InputValidator
    participant L3 as Layer 3: MediaLoader
    participant L4 as Layer 4: Preprocessor (3s / 8 FPS)
    participant L8 as Layer 8: ChunkDescriber (via L5-L7)
    participant L9 as Layer 9: ChunkMerger (BERTScore CPU)
    participant L10 as Layer 10: GroupSummarizer (via L5-L7)
    participant L11 as Layer 11: Assembler + OutputValidator
    participant L12 as Layer 12: ResultSender

    L1->>ENG: handle(RawMessage)
    ENG->>L2: validate(msg.body)

    alt PoisonMessageError (bad JSON or missing event_id)
        L2-->>ENG: raise PoisonMessageError
        ENG-->>L1: EngineDisposition.REJECT_DLQ
    else Valid VLMInput
        L2-->>ENG: VLMInput

        ENG->>L3: load(VLMInput)
        L3-->>ENG: LoadedMedia

        ENG->>L4: preprocess(LoadedMedia, VLMInput)
        L4-->>ENG: list[MediaChunk]

        ENG->>L8: describe_all(chunks, VLMInput)
        L8-->>ENG: list[ChunkDescription]

        ENG->>L9: merge(chunk_descriptions)
        L9-->>ENG: list[ChunkGroup]

        ENG->>L10: summarize_all(chunk_groups, VLMInput)
        L10-->>ENG: list[GroupSummary]

        ENG->>L11: build_success + validate(VLMOutput)
        L11-->>ENG: validated VLMOutput(status="ok")

        ENG->>L12: send(validated_output, ResponseType.OK, msg.correlation_id)
        L12-->>ENG: SendReceipt(ResponseSignal.PUBLISHED_ACK)
        ENG-->>L1: EngineDisposition.ACK
    end

    Note over ENG,L12: On DomainError -> L11 builds error VLMOutput -> L12 sends DOMAIN_ERROR -> ACK
    Note over ENG,L1: On InferenceInfraError (retries left) -> PAUSE_AND_NACK (or INFRA_ERROR + ACK on final attempt)
```

---

## 6. Master Job Lifecycle UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> Received : Layer 1 delivers RawMessage

    Received --> ValidatingInput : Engine starts timer
    ValidatingInput --> DeadLettered : PoisonMessageError / REJECT_DLQ
    ValidatingInput --> AssemblingError : InputContractError
    ValidatingInput --> LoadingMedia : VLMInput valid (Layer 2)

    LoadingMedia --> AssemblingError : MediaDomainError
    LoadingMedia --> Preprocessing : LoadedMedia ready (Layer 3)

    Preprocessing --> AssemblingError : MediaDomainError
    Preprocessing --> DescribingChunks : list of MediaChunk ready (Layer 4)

    DescribingChunks --> MergingChunks : Pass 1 ChunkDescriptions ready (Layer 8)
    DescribingChunks --> CheckingRetryBudget : InferenceInfraError
    DescribingChunks --> AssemblingError : ChunkDescriptionError or InferenceConfigError

    MergingChunks --> SummarizingGroups : CPU BERTScore ChunkGroups ready (Layer 9)

    SummarizingGroups --> AssemblingSuccess : Pass 2 GroupSummaries ready (Layer 10)
    SummarizingGroups --> CheckingRetryBudget : InferenceInfraError
    SummarizingGroups --> AssemblingError : GroupSummarizationError or InferenceConfigError

    CheckingRetryBudget --> PausedForRetry : attempts remaining / PAUSE_AND_NACK
    CheckingRetryBudget --> AssemblingInfraError : final attempt exhausted

    AssemblingSuccess --> ValidatingOutput : OutputAssembler builds OK (Layer 11)
    AssemblingError --> ValidatingOutput : OutputAssembler builds DOMAIN_ERROR (Layer 11)
    AssemblingInfraError --> ValidatingOutput : OutputAssembler builds INFRA_ERROR (Layer 11)

    ValidatingOutput --> SendingResult : OutputValidator approves VLMOutput (Layer 11)

    SendingResult --> CompletedAck : PUBLISHED_ACK (Layer 12) / ACK
    SendingResult --> RequeuedPublishFail : PUBLISH_FAILED_RETRY (Layer 12) / NACK_REQUEUE

    CompletedAck --> [*]
    DeadLettered --> [*]
    PausedForRetry --> [*]
    RequeuedPublishFail --> [*]
```

---

## 7. Complete Repository & Package Layout (`VLM worker/`)

Every directory below maps 1-to-1 to the locked `Package Target` across all layer documents:

| Path | Layer / Role | Contents |
| :--- | :--- | :--- |
| `.env.example` | Configuration Template | All Worker, Vision/Summary Provider, BERTScore, Storage, Queue, and `vLLM` variables |
| `scripts/start_vllm_server.sh` | **Layer 7** | Separated GPU `vLLM` launcher script (`--limit-mm-per-prompt 32`, `--enable-prefix-caching`) |
| `src/main.py` | Bootstrap Entrypoint | Loads `WorkerConfig`, builds `VLMWorkerEngine` + Layer 1 Receiver, handles `SIGINT`/`SIGTERM` |
| `src/config/` | Startup Config | `WorkerConfig` and all typed frozen sub-configs (`QueueConfig`, `StorageConfig`, etc.) |
| `src/domain/` | Shared Domain Models | `VLMInput`, `VLMOutput`, `EventType`, `SegmentSummary`, `ChunkSummary`, `ProcessingMetadata`, exceptions |
| `src/engine/` | **Central Spine** | `VLMWorkerEngine` (end-to-end 12-layer orchestrator & error boundary) |
| `src/messaging/` | **Layer 1** | `QueueReceiverGateway`, `AioPikaReceiverGateway`, `LocalJsonQueueGateway`, `EventQueueReceiver` |
| `src/validation/` | **Layers 2 & 11** | `InputValidator` (Layer 2) and `OutputValidator` (Layer 11) |
| `src/media/` | **Layer 3** | `MediaLoader`, `LocalDiskMediaLoader`, `LoadedVideoClip`, `LoadedImageSet` |
| `src/preprocessing/` | **Layer 4** | `MediaPreprocessorFactory`, `VideoChunkPreprocessor` (`3s @ 8 FPS`), `ImageSetPreprocessor`, `FrameEncoder` |
| `src/prompts/` | **Layer 5** | `PromptFactory`, `BaseChunkPromptBuilder`, `Fight`/`Fall`/`NormalScene` heads, `GroupSummaryPromptBuilder` |
| `src/inference/` | **Layer 6** | `InferenceClient`, `InferenceClientFactory` (`create_pair`), `VLLMHttpAdapter`, `GeminiAdapter`, `CostEstimator` |
| `src/services/describer/` | **Layer 8** | `ChunkDescriptionService` (Pass 1 sequential multimodal chunk describer) |
| `src/merging/` | **Layer 9** | `ChunkMerger`, `SimilarityScorer`, `BertScoreCpuScorer` (startup-preloaded CPU BERTScore) |
| `src/services/summarizer/` | **Layer 10** | `GroupSummarizationService` (Pass 2 sequential group summarizer + 1-chunk pass-through) |
| `src/output/` | **Layer 11** | `OutputAssembler` (formats timestamped `description`, `segments[]`, `chunks[]`, `metadata`) |
| `src/sender/` | **Layer 12** | `ResultSender`, `ResultSenderFactory`, `RabbitMQResultSender`, `LocalFileResultSender`, `ResponseType`, `ResponseSignal` |
| `tests/mocks/` | Unit Test Doubles | `MockQueueGateway`, `MockInferenceClient`, `MockSimilarityScorer`, `MockResultSender` |
| `tests/unit/` | Verification Suites | Unit & state-transition tests (`L1-TC` through `L12-TC` + `ENG-TC`) |

---

## 8. Engine Verification Test Matrix

| Test ID | End-to-End Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`ENG-TC-01`** | Happy Path (`9s` video clip → 3 chunks → merged to 2 groups → summarized) | `ResultSender` receives `ResponseType.OK` with 2 `segments[]`, 3 `chunks[]`, aggregated tokens/cost; returns `EngineDisposition.ACK`. |
| **`ENG-TC-02`** | Split Provider Mode (`VISION_PROVIDER_TYPE=VLLM`, `SUMMARY_PROVIDER_TYPE=GEMINI`) | Pass 1 calls Vision client; Pass 2 calls Summary client; `metadata` records both providers/models and combined USD cost. |
| **`ENG-TC-03`** | Poison Message (malformed JSON or missing `event_id`) | `ResultSender` is **not** called; returns `EngineDisposition.REJECT_DLQ`. |
| **`ENG-TC-04`** | Domain Error in Layer 2 or Layer 3 (bad schema or missing `.mp4`) | `ResultSender` sends `ResponseType.DOMAIN_ERROR` (`status="error"`); returns `EngineDisposition.ACK`. |
| **`ENG-TC-05`** | Transient `InferenceInfraError` on attempt 1 (`delivery_count=0`) | `ResultSender` is **not** called; returns `EngineDisposition.PAUSE_AND_NACK`. |
| **`ENG-TC-06`** | Transient `InferenceInfraError` on final attempt (`delivery_count=2`) | `ResultSender` sends `ResponseType.INFRA_ERROR` (`status="error"`); returns `EngineDisposition.ACK`. |
| **`ENG-TC-07`** | Layer 12 returns `ResponseSignal.PUBLISH_FAILED_RETRY` | Engine returns `EngineDisposition.NACK_REQUEUE` so the job is never `ACK`ed before its result is persisted. |
| **`ENG-TC-08`** | Graceful `close()` on shutdown | Closes `vision_client`, `summary_client`, and `result_sender` cleanly without resource leaks. |
