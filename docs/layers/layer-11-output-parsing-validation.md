# Layer 11 — Output Parsing & Validation

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Output Assembly & Contract Guard — Pure CPU, Zero I/O)  
> **Package Target:** `src/output/` & `src/validation/`

---

## 1. Role & Strict Boundary

Layer 11 is the **final preparation and safety gate** before any result leaves the VLM Worker. It takes the ordered `list[GroupSummary]` from **Layer 10** (or a domain error from Layers 2–10), formats the merged timestamped timeline, aggregates Pass 1 + Pass 2 telemetry/cost logs into a structured `VLMOutput` Pydantic v2 model, and validates every contract invariant before handing the serialized result to **Layer 12 (VLM Result Sender)**.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Formatting `list[GroupSummary]` into timestamped lines (`[0s - 6s] ...`) for `description` | Generating chunk descriptions or group summaries (**Layers 8, 10**) |
| Populating structured `segments[]` (merged groups), `chunks[]` (per-chunk descriptions), and `metadata` (logs, tokens, latency, cost) | Computing BERTScore similarity (**Layer 9**) |
| Building both `status: "ok"` and `status: "error"` `VLMOutput` Pydantic v2 models | Publishing to RabbitMQ `vlm.results` or calling `ACK`/`NACK` (**Layer 12 / Layer 1**) |
| Enforcing all output contract invariants via `OutputValidator` | Direct SQL Server or Vector DB writes (owned by Backend) |
| Replacing any internal contract violation with a safe `status: "error"` fallback + loud `ERROR` log | |

---

## 2. Locked Design Decisions

1. **Dual Representation for Maximum Downstream Utility (`description` + `segments[]`):**
   - `description` holds a clean, human-readable, timestamped string (`[0.0s - 6.0s] ...\n[6.0s - 12.0s] ...`) ready for immediate **LLM + RAG** indexing and operator dashboards.
   - `segments[]` holds the structured array of merged groups (`start_s`, `end_s`, `chunk_count`, `summary_text`, `event_type`) for structured UI timelines and analytics.
   - For untimed `normal_scene` `frame_paths` (`start_s=None`, `end_s=None`), `description` omits the `[0s - 6s]` prefix cleanly.
2. **Structured Log & Audit Telemetry (`metadata: ProcessingMetadata`):**
   - Aggregates Pass 1 (Layer 8) + Pass 2 (Layer 10) token counts, total latency, total USD cost, models/providers used, chunk/group counts, and UTC completion timestamp directly into a structured `metadata` object.
3. **Strict Pydantic v2 Contract Guard (`OutputValidator`):**
   - Verifies:
     - `event_id` and `event_type` match the original `VLMInput`.
     - If `status == "ok"`: `description` is non-empty, `segments` is non-empty, and `error` is `null`.
     - If `status == "error"`: `description` is `null`, `segments` is `[]`, `is_fight`, `is_fall`, and `is_abandoned_object` are `false`, and `error` is non-empty.
     - `model_version` is non-empty; all numeric telemetry fields are `>= 0`.
4. **Safe Fallback on Internal Contract Bug:**
   - If `OutputValidator` detects a violation (a Worker bug), Layer 11 logs loudly at `ERROR` level and replaces the payload with a safe, validated `VLMOutput(status="error", error="Internal output contract violation: ...")` so **Layer 12 never publishes invalid JSON** to RabbitMQ.

---

## 3. Complete Structured Output Schema

### A. `VLMOutput` — Top-Level Event Result (Pydantic v2, Frozen)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `event_id` | `string` | Yes | Unique event identifier echoed from `VLMInput.event_id` for SQL correlation. |
| `event_type` | `EventType` (`string` enum) | Yes | Event category echoed from input: `"fight"`, `"fall"`, `"abandoned_object"`, or `"normal_scene"`. |
| `zone_id` | `string \| null` | No | Camera zone identifier echoed from `VLMInput.zone_id` (e.g., `"zone-lobby-01"`). |
| `is_fight` | `bool` | Yes | Final fight flag (`input.is_fight` in description mode; always `false` when `status="error"`). |
| `is_fall` | `bool` | Yes | Final fall flag (`input.is_fall` in description mode; always `false` when `status="error"`). |
| `is_abandoned_object` | `bool` | Yes | Final abandoned-object flag (`input.is_abandoned_object` in description mode; always `false` when `status="error"`). |
| `status` | `OutputStatus` (`"ok" \| "error"`) | Yes | Terminal processing status of the VLM job. |
| `description` | `string \| null` | Conditional | Merged timestamped timeline string (e.g., `"[0.0s - 6.0s] ...\n[6.0s - 12.0s] ..."`). Required when `"ok"`, `null` when `"error"`. |
| `segments` | `list[SegmentSummary]` | Yes | Ordered structured list of merged & summarized activity segments. Non-empty when `"ok"`, empty `[]` when `"error"`. |
| `chunks` | `list[ChunkSummary]` | Yes | Ordered structured list of individual 3-second chunk descriptions from Layer 8 (linked to their `group_index`). Non-empty when `"ok"`, empty `[]` when `"error"`. |
| `model_version` | `string` | Yes | Composite model + prompt version identifier (e.g., `"qwen3.5-27b+gemini-2.5-flash:v1"`). |
| `error` | `string \| null` | Conditional | Error message explaining permanent failure. `null` when `"ok"`, non-empty string when `"error"`. |
| `metadata` | `ProcessingMetadata` | Yes | Structured execution, model, chunking, token, latency, and cost telemetry for logging & auditability. |

### B. `SegmentSummary` — Per-Group Timeline Entry (Inside `VLMOutput.segments[]`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `group_index` | `int` | Yes | Zero-based chronological index of the semantic group (`0, 1, 2, …`). |
| `event_type` | `EventType` | Yes | Event category for this segment. |
| `start_s` | `float \| null` | No | Start timestamp in seconds (e.g., `0.0`); `null` for untimed `frame_paths`. |
| `end_s` | `float \| null` | No | End timestamp in seconds (e.g., `6.0`); `null` for untimed `frame_paths`. |
| `chunk_count` | `int` | Yes | Number of 3-second chunks merged into this segment (`>= 1`). |
| `summary_text` | `string` | Yes | Concise natural-language summary describing what happened in this segment. |
| `was_summarized_by_llm` | `bool` | Yes | `true` if rewritten by Pass 2 LLM; `false` if passed through from a 1-chunk group. |

### C. `ChunkSummary` — Per-Chunk Raw Description Entry (Inside `VLMOutput.chunks[]`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `chunk_index` | `int` | Yes | Zero-based chronological index of the 3-second chunk (`0, 1, 2, …`). |
| `group_index` | `int` | Yes | Index of the `SegmentSummary` group in `segments[]` that this chunk was merged into. |
| `event_type` | `EventType` | Yes | Event category for this chunk. |
| `start_s` | `float \| null` | No | Chunk start timestamp in seconds (e.g., `0.0`, `3.0`); `null` for untimed `frame_paths`. |
| `end_s` | `float \| null` | No | Chunk end timestamp in seconds (e.g., `3.0`, `6.0`); `null` for untimed `frame_paths`. |
| `description` | `string` | Yes | Cleaned Pass 1 description generated by Layer 8 for this individual chunk. |

### D. `ProcessingMetadata` — Structured Log & Telemetry Info (Inside `VLMOutput.metadata`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `vision_provider` | `string` | Yes | Provider used in Pass 1 / Layer 8 (e.g., `"VLLM"`, `"GEMINI"`). |
| `vision_model` | `string` | Yes | Model name used in Pass 1 / Layer 8 (e.g., `"Qwen/Qwen3.5-27B"`). |
| `summary_provider` | `string` | Yes | Provider used in Pass 2 / Layer 10 (e.g., `"VLLM"` or `"GEMINI"`). |
| `summary_model` | `string` | Yes | Model name used in Pass 2 / Layer 10 (e.g., `"gemini-2.5-flash"`). |
| `prompt_version` | `string` | Yes | Prompt version tag from Layer 5 (e.g., `"v1"`). |
| `clip_duration_s` | `float \| null` | No | Total duration of the input clip in seconds (`null` for untimed `frame_paths` or pre-load errors). |
| `total_chunks` | `int` | Yes | Total 3s chunks produced by Layer 4 (`0` if failed before Layer 4). |
| `merged_groups` | `int` | Yes | Total semantic groups produced by Layer 9 (`0` if failed before Layer 9). |
| `merge_threshold` | `float` | Yes | BERTScore F1 threshold used in Layer 9 (e.g., `0.65`). |
| `total_prompt_tokens` | `int` | Yes | Combined input tokens across Pass 1 + Pass 2 (`>= 0`). |
| `total_completion_tokens` | `int` | Yes | Combined output tokens across Pass 1 + Pass 2 (`>= 0`). |
| `total_latency_ms` | `float` | Yes | End-to-end processing wall-clock time for this event in milliseconds (`>= 0`). |
| `total_estimated_cost_usd` | `float` | Yes | Combined Pass 1 + Pass 2 USD cost from `CostEstimator` (`>= 0.0`). |
| `processed_at_utc` | `string` (ISO-8601) | Yes | UTC timestamp when Layer 11 finalized the output (e.g., `"2026-12-17T01:45:00Z"`). |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class OutputStatus {
        <<enumeration>>
        OK = "ok"
        ERROR = "error"
    }

    class SegmentSummary {
        <<Pydantic BaseModel, frozen>>
        +int group_index
        +EventType event_type
        +float? start_s
        +float? end_s
        +int chunk_count
        +string summary_text
        +bool was_summarized_by_llm
    }

    class ChunkSummary {
        <<Pydantic BaseModel, frozen>>
        +int chunk_index
        +int group_index
        +EventType event_type
        +float? start_s
        +float? end_s
        +string description
    }

    class ProcessingMetadata {
        <<Pydantic BaseModel, frozen>>
        +string vision_provider
        +string vision_model
        +string summary_provider
        +string summary_model
        +string prompt_version
        +float? clip_duration_s
        +int total_chunks
        +int merged_groups
        +float merge_threshold
        +int total_prompt_tokens
        +int total_completion_tokens
        +float total_latency_ms
        +float total_estimated_cost_usd
        +string processed_at_utc
    }

    class VLMOutput {
        <<Pydantic BaseModel, frozen>>
        +string event_id
        +EventType event_type
        +string? zone_id
        +bool is_fight
        +bool is_fall
        +bool is_abandoned_object
        +OutputStatus status
        +string? description
        +list~SegmentSummary~ segments
        +list~ChunkSummary~ chunks
        +string model_version
        +string? error
        +ProcessingMetadata metadata
    }

    class OutputAssembler {
        <<Layer 11 Builder>>
        +build_success(job: VLMInput, summaries: list~GroupSummary~, meta: ProcessingMetadata) VLMOutput
        +build_error(job_or_id, error_reason: string, meta: ProcessingMetadata) VLMOutput
        -format_timestamped_description(segments: list~SegmentSummary~) string
        -format_time_range(start_s: float?, end_s: float?) string
    }

    class OutputValidator {
        <<Layer 11 Contract Guard>>
        +validate(output: VLMOutput, expected_event_id: string, expected_event_type: EventType?) VLMOutput
        -check_status_invariants(output: VLMOutput) void
        -build_safe_fallback_error(output: VLMOutput, reason: string) VLMOutput
    }

    class OutputContractError {
        <<exception, internal>>
        +string event_id
        +string reason
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -OutputAssembler output_assembler
        -OutputValidator output_validator
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> OutputAssembler : builds VLMOutput (ok or error)
    VLMWorkerEngine --> OutputValidator : validates before Layer 12
    OutputAssembler ..> VLMOutput : creates
    OutputValidator ..> VLMOutput : validates or replaces with safe error
    OutputValidator ..> OutputContractError : logs internally on violation
    VLMOutput --> OutputStatus
    VLMOutput *-- SegmentSummary : contains 0..*
    VLMOutput *-- ChunkSummary : contains 0..*
    VLMOutput *-- ProcessingMetadata : contains 1
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant ASM as OutputAssembler (Layer 11)
    participant VAL as OutputValidator (Layer 11)
    participant L12 as Layer 12 (VLM Result Sender)

    alt Happy Path (GroupSummaries ready from Layer 10)
        ENG->>ASM: build_success(vlm_input, group_summaries, metadata)
        ASM->>ASM: map GroupSummary list to SegmentSummary list
        ASM->>ASM: format timestamped description lines ([0.0s - 6.0s] ...)
        ASM-->>ENG: VLMOutput(status="ok", description, segments, metadata)
    else Domain Error Path (from Layers 2-10)
        ENG->>ASM: build_error(event_id, event_type, zone_id, error_reason, metadata)
        ASM-->>ENG: VLMOutput(status="error", description=null, segments=[], error)
    end

    ENG->>VAL: validate(vlm_output, expected_event_id, expected_event_type)

    alt All contract invariants satisfied
        VAL-->>ENG: validated VLMOutput
    else Internal contract violation detected (Worker bug)
        VAL->>VAL: log ERROR loudly with violation details
        VAL->>VAL: replace with safe VLMOutput(status="error", error="Internal contract violation...")
        VAL-->>ENG: safe fallback VLMOutput(status="error")
    end

    ENG->>L12: send(validated_vlm_output)
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> AssemblingOutput : summaries or domain error received

    AssemblingOutput --> FormattingTimeline : success path (list of GroupSummary)
    AssemblingOutput --> BuildingErrorPayload : domain error path

    FormattingTimeline --> ValidatingContract : VLMOutput(status=ok) built
    BuildingErrorPayload --> ValidatingContract : VLMOutput(status=error) built

    ValidatingContract --> Validated : all Pydantic and status invariants pass
    ValidatingContract --> FallbackError : internal contract violation detected

    FallbackError --> Validated : logged loudly and replaced with safe error VLMOutput
    Validated --> [*] : hand off to Layer 12 (VLM Result Sender)
```

---

## 7. Layer 11 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L11-TC-01`** | 3 timed `GroupSummary` items (`[0–6s]`, `[6–12s]`, `[12–15s]`) from 5 chunks | Builds `VLMOutput(status="ok")` with 3-line timestamped `description`, 3 `segments[]`, 5 `chunks[]` (each linked via `group_index`), and aggregated `metadata`. |
| **`L11-TC-02`** | 1 untimed `GroupSummary` (`normal_scene` `frame_paths`, `start_s=None`) | Builds `VLMOutput(status="ok")` with clean plain-text `description` (no `[None - None]` prefix) and 1 `SegmentSummary`. |
| **`L11-TC-03`** | Domain error (e.g., missing clip from Layer 3) | Builds `VLMOutput(status="error", is_fight=False, is_fall=False, description=None, segments=[], error="...")`. |
| **`L11-TC-04`** | Contract bug: `status="ok"` with empty `description` or empty `segments` | `OutputValidator` logs `ERROR` and replaces payload with safe `VLMOutput(status="error")`. |
| **`L11-TC-05`** | Contract bug: `event_id` mismatch between `VLMInput` and `VLMOutput` | `OutputValidator` catches mismatch, logs `ERROR`, and emits safe fallback error with original `event_id`. |
| **`L11-TC-06`** | Metadata aggregation check (Pass 1 + Pass 2) | `total_prompt_tokens`, `total_completion_tokens`, and `total_estimated_cost_usd` equal exact sum of Layer 8 + Layer 10 metrics. |
| **`L11-TC-07`** | JSON serialization check | `VLMOutput.model_dump_json()` produces valid UTF-8 JSON with ISO-8601 `processed_at_utc` and zero `NaN`/non-JSON values. |
