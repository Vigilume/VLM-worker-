# Layer 8 — Chunk Description Service (Pass 1 — Per-Chunk Multimodal VLM)

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Pass 1 VLM Orchestration)  
> **Package Target:** `src/services/describer/`

---

## 1. Role & Strict Boundary

Layer 8 executes **Pass 1** of the two-pass VLM pipeline. It takes the ordered `list[MediaChunk]` produced by **Layer 4** (e.g., 36 chunks from a 108-second clip), builds the Pass 1 `PromptSpec` once via **Layer 5**, sends **one multimodal request per chunk sequentially** through **Layer 6 → Layer 7**, and returns an ordered `list[ChunkDescription]` for **Layer 9 (Semantic Chunk Merging)**.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Building the Pass 1 `PromptSpec` once per job via `PromptFactory` (Layer 5) | Video decoding, 3s chunking, or JPEG encoding (**Layer 4**) |
| Sending 1 multimodal request per `MediaChunk` **strictly sequentially** via `InferenceClient.generate_vision()` | HTTP formatting, Base64 encoding, or token cost math (**Layer 6**) |
| Preserving exact chronological order and `[start_s, end_s]` timestamps on every `ChunkDescription` | Loading model weights or managing GPU VRAM (**Layer 7**) |
| Assigning `VLMInput.event_type` onto each `ChunkDescription` (ready for Layer 9's `same_type` check) | BERTScore semantic similarity or grouping (**Layer 9**) |
| Failing fast on transient errors (`InferenceInfraError`) or empty responses so no timeline is silently truncated | Group summarization or `VLMOutput` validation (**Layers 10–11**) |

---

## 2. Locked Design Decisions

1. **Strictly Sequential Execution (1 Chunk at a Time):**
   - Processes chunks strictly in chronological order (`chunk_index = 0, 1, 2, …`), awaiting each `generate_vision()` call before starting the next.
   - Guarantees predictable GPU VRAM usage (1 active vision prefill at a time), clean linear logs, and exact chronological ordering.
2. **Build Pass 1 `PromptSpec` Once per Job:**
   - Because `event_type` and `zone_id` do not change across chunks of a single event, Layer 8 calls `PromptFactory.get_chunk_builder(job.event_type).build(job)` once and reuses that `PromptSpec` for all chunks—maximizing `vLLM` Automatic Prefix Cache hits on chunks `1..N`.
3. **Fail-Fast Error Policy (Zero Silent Gaps):**
   - If any chunk raises **`InferenceInfraError`** (GPU timeout, 503, connection drop), Layer 8 stops immediately and propagates the error upward so Layer 1 pauses and retries the job.
   - If any chunk returns empty/whitespace-only text, Layer 8 raises **`ChunkDescriptionError`** (domain/output failure) rather than silently skipping a 3-second window.
4. **Uniform `event_type` Inheritance (Future-Ready for Per-Chunk Classification):**
   - For MVP, every `ChunkDescription` inherits `VLMInput.event_type`. This keeps Pass 1 prompts pure natural-language description (zero format tax) while keeping `event_type` on every `ChunkDescription` so Layer 9's `same_type AND F1 >= 0.65` rule works seamlessly now and supports per-chunk event labels later with zero Layer 9 changes.

---

## 3. Output Model (`ChunkDescription` — Passed to Layer 9)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `chunk_index` | `int` | Yes | Zero-based chronological index matching `MediaChunk.chunk_index`. |
| `start_s` | `float \| None` | No | Chunk start timestamp in seconds (`0.0`, `3.0`, …); `None` for untimed `frame_paths`. |
| `end_s` | `float \| None` | No | Chunk end timestamp in seconds (`3.0`, `6.0`, …); `None` for untimed `frame_paths`. |
| `event_type` | `EventType` | Yes | Event category inherited from `VLMInput.event_type` (used by Layer 9 merge guard). |
| `description` | `string` | Yes | Cleaned natural-language description of this chunk (non-empty). |
| `thinking_text` | `string \| None` | No | Optional reasoning trace from `InferenceResponse` when `enable_thinking=true`. |
| `prompt_tokens` | `int` | Yes | Input tokens (visual + text) consumed by this chunk. |
| `completion_tokens` | `int` | Yes | Output tokens generated for this chunk. |
| `latency_ms` | `float` | Yes | Wall-clock inference time for this chunk in milliseconds. |
| `estimated_cost_usd` | `float` | Yes | Calculated token cost in USD for this chunk from Layer 6. |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class ChunkDescription {
        <<dataclass, frozen>>
        +int chunk_index
        +float? start_s
        +float? end_s
        +EventType event_type
        +string description
        +string? thinking_text
        +int prompt_tokens
        +int completion_tokens
        +float latency_ms
        +float estimated_cost_usd
    }

    class ChunkDescriptionService {
        <<Layer 8 Service>>
        -PromptFactory prompt_factory
        -InferenceClient inference_client
        +describe_all(chunks: list~MediaChunk~, job: VLMInput) async list~ChunkDescription~
        -describe_single_chunk(chunk: MediaChunk, prompt: PromptSpec, job: VLMInput) async ChunkDescription
        -clean_description(raw_text: string) string
    }

    class ChunkDescriptionError {
        <<exception, domain>>
        +string event_id
        +int chunk_index
        +string reason
    }

    class PromptFactory {
        <<Layer 5>>
        +get_chunk_builder(event_type: EventType) BaseChunkPromptBuilder
    }

    class InferenceClient {
        <<Layer 6 interface>>
        +generate_vision(frames_jpeg: list~bytes~, prompt: PromptSpec) async InferenceResponse
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -ChunkDescriptionService chunk_describer
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> ChunkDescriptionService : Pass 1 calls describe_all(chunks, job)
    ChunkDescriptionService --> PromptFactory : builds Pass 1 PromptSpec once
    ChunkDescriptionService --> InferenceClient : calls generate_vision() per chunk
    ChunkDescriptionService ..> ChunkDescription : returns list~ChunkDescription~
    ChunkDescriptionService ..> ChunkDescriptionError : raises on empty/invalid text
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant L8 as ChunkDescriptionService (Layer 8)
    participant PF as PromptFactory (Layer 5)
    participant IC as InferenceClient (Layer 6 -> 7)

    ENG->>L8: describe_all(chunks, vlm_input)
    L8->>PF: get_chunk_builder(vlm_input.event_type)
    PF-->>L8: EventPromptHead
    L8->>L8: build PromptSpec once for this job

    loop Strictly sequential for each chunk (0 .. N-1)
        L8->>IC: generate_vision(chunk.frames_jpeg, prompt_spec)

        alt Transient error (timeout / 503 / connection drop)
            IC-->>L8: raise InferenceInfraError
            L8-->>ENG: propagate InferenceInfraError (fail-fast)
            Note over ENG: Layer 1 pauses and retries job
        else InferenceResponse received
            IC-->>L8: InferenceResponse(raw_text, thinking_text, tokens, cost)
            L8->>L8: clean_description(raw_text)

            alt Cleaned description is empty
                L8-->>ENG: raise ChunkDescriptionError (fail-fast)
            else Non-empty description
                L8->>L8: append ChunkDescription(index, start_s, end_s, event_type, description, metrics)
            end
        end
    end

    L8-->>ENG: list[ChunkDescription] (ordered 0 .. N-1)
    Note over ENG: Proceeds to Layer 9 (Semantic Chunk Merging on CPU)
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> BuildingPrompt : describe_all(chunks, job) called

    BuildingPrompt --> DescribingChunk : Pass 1 PromptSpec ready (reused for all chunks)
    BuildingPrompt --> DomainFailed : empty chunks list or unknown event_type

    DescribingChunk --> CleaningOutput : InferenceResponse received from Layer 6
    DescribingChunk --> InfraFailed : InferenceInfraError (fail-fast)

    CleaningOutput --> DescribingChunk : chunk saved and next chunk remains
    CleaningOutput --> Completed : final chunk saved (all N descriptions ready)
    CleaningOutput --> DomainFailed : empty description text (fail-fast)

    Completed --> [*] : return list of ChunkDescription to Layer 9
    InfraFailed --> [*] : propagate InferenceInfraError
    DomainFailed --> [*] : raise ChunkDescriptionError
```

---

## 7. Layer 8 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L8-TC-01`** | 36 chunks from a 108s `fight` clip | Calls `PromptFactory` **once**, calls `generate_vision()` **36 times sequentially**, returns 36 ordered `ChunkDescription`s with matching `[start_s, end_s]` and `event_type=FIGHT`. |
| **`L8-TC-02`** | Single untimed `MediaChunk` (`normal_scene` `frame_paths`) | Calls `generate_vision()` once; returns 1 `ChunkDescription` with `start_s=None`, `end_s=None`. |
| **`L8-TC-03`** | Chunk 17 of 36 raises `InferenceInfraError` | Stops immediately (chunks 18–36 are NOT called) and propagates `InferenceInfraError`. |
| **`L8-TC-04`** | Chunk 5 returns empty/whitespace `raw_text` | Stops immediately and raises `ChunkDescriptionError(event_id, chunk_index=5)`. |
| **`L8-TC-05`** | Metrics preservation (`enable_thinking=true`) | Each `ChunkDescription` accurately preserves `thinking_text`, `prompt_tokens`, `completion_tokens`, `latency_ms`, and `estimated_cost_usd`. |
