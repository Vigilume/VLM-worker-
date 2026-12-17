# Layer 10 — Group Summarization Service (Pass 2 — Per-Group Text Summarization)

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Pass 2 Text-Only LLM Orchestration)  
> **Package Target:** `src/services/summarizer/`

---

## 1. Role & Strict Boundary

Layer 10 executes **Pass 2** of the two-pass pipeline. It takes the semantically merged `list[ChunkGroup]` produced by **Layer 9**, builds a text-only summarization prompt per group via **Layer 5**, and dispatches requests **strictly sequentially** through its configured **Layer 6 `InferenceClient`** (which can be the **same** `vLLM` server as Layer 8 **or** a different provider such as **Gemini**, controlled purely via `.env`).

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Iterating over merged `list[ChunkGroup]` strictly sequentially | Computing BERTScore similarity or grouping chunks (**Layer 9**) |
| Passing through 1-chunk groups directly when `SUMMARIZE_SINGLE_CHUNK_GROUPS=false` | Building summarization prompt templates (**Layer 5**) |
| Calling `PromptFactory.get_summary_builder().build(group, zone_id)` for multi-chunk groups | HTTP / SDK details or token cost formulas (**Layer 6**) |
| Calling `summary_client.generate_text(prompt_spec)` (supports `vLLM`, `Gemini`, or any Layer 6 provider via `.env`) | Loading model weights on GPU (**Layer 7**) |
| Returning ordered `list[GroupSummary]` with exact merged `[start_s, end_s]` spans and token/cost metrics | Final `VLMOutput` formatting, validation, or RabbitMQ publishing (**Layers 11–12**) |

---

## 2. Locked Design Decisions

1. **Independent Provider Selection via `.env` (Same or Different from Layer 8):**
   - Layer 10 receives its own `summary_client: InferenceClient` created by **Layer 6 (`InferenceClientFactory`)** from `WorkerConfig.summary_inference` (`.env`):
     - If `SUMMARY_PROVIDER_TYPE` is unset or identical to Layer 8 (`VISION_PROVIDER_TYPE` + `MODEL_NAME`), the Engine **reuses the same `InferenceClient` instance** (e.g., both on `vLLM`).
     - If different (e.g., Layer 8 = `VLLM` on GPU, Layer 10 = `GEMINI` for fast text summarization), `InferenceClientFactory` instantiates a separate `GeminiAdapter` with its own model name and token prices (`SUMMARY_INPUT_PRICE_PER_1M_TOKENS`, `SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS`).
2. **1-Chunk Group Pass-Through (`SUMMARIZE_SINGLE_CHUNK_GROUPS = false`):**
   - If a `ChunkGroup` contains only **1 chunk** (`chunk_count == 1`), no merging happened—its description is already concise. Layer 10 copies that description directly into `GroupSummary` (`was_summarized_by_llm = False`, `0` extra tokens/cost).
   - Setting `SUMMARIZE_SINGLE_CHUNK_GROUPS=true` in `.env` forces every group (including 1-chunk groups) through the summarization LLM for uniform rewriting style.
3. **Strictly Sequential Execution (1 Group at a Time):**
   - Summarizes groups strictly in chronological order (`group_index = 0, 1, 2, …`). Text-only calls have zero vision tokens and complete rapidly while keeping execution simple and deterministic.
4. **Fail-Fast Policy:**
   - Propagates `InferenceInfraError` immediately (so Layer 1 pauses and retries the job) and raises `GroupSummarizationError` on empty LLM output—never silently dropping a group from the timeline.

---

## 3. Data Models

### A. `SummarizationConfig` (sub-section of `WorkerConfig` from `.env`)

| Field | Type | Default (`.env`) | Description |
| :--- | :--- | :---: | :--- |
| `summary_provider_type` | `ProviderType \| null` | `null` *(inherits Layer 8)* | Provider for Pass 2 (`VLLM` or `GEMINI`; `SUMMARY_PROVIDER_TYPE`). |
| `summary_model_name` | `string \| null` | `null` *(inherits Layer 8)* | Model name for Pass 2 (e.g., `gemini-2.5-flash` or same `vLLM` model; `SUMMARY_MODEL_NAME`). |
| `summary_input_price_per_1m_tokens` | `float` | `0.0` | Input token price in USD/1M for Pass 2 cost logging (`SUMMARY_INPUT_PRICE_PER_1M_TOKENS`). |
| `summary_output_price_per_1m_tokens` | `float` | `0.0` | Output token price in USD/1M for Pass 2 cost logging (`SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS`). |
| `summarize_single_chunk_groups` | `bool` | `false` | If `false`, 1-chunk groups pass through without an LLM call (`SUMMARIZE_SINGLE_CHUNK_GROUPS`). |

### B. `GroupSummary` (Output DTO Passed to Layer 11)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `group_index` | `int` | Yes | Zero-based chronological index matching `ChunkGroup.group_index`. |
| `event_type` | `EventType` | Yes | Shared event category for this group. |
| `start_s` | `float \| None` | No | Merged group start timestamp in seconds (e.g., `0.0`); `None` for untimed `frame_paths`. |
| `end_s` | `float \| None` | No | Merged group end timestamp in seconds (e.g., `6.0`); `None` for untimed `frame_paths`. |
| `chunk_count` | `int` | Yes | Number of original 3s chunks condensed into this group. |
| `summary_text` | `string` | Yes | Concise natural-language summary of the group (non-empty). |
| `was_summarized_by_llm` | `bool` | Yes | `True` if generated by Pass 2 LLM; `False` if passed through from a 1-chunk group. |
| `thinking_text` | `string \| None` | No | Optional reasoning trace when `enable_thinking=true`. |
| `prompt_tokens` | `int` | Yes | Input tokens used by Pass 2 (`0` if passed through). |
| `completion_tokens` | `int` | Yes | Output tokens used by Pass 2 (`0` if passed through). |
| `latency_ms` | `float` | Yes | Pass 2 wall-clock latency in ms (`0.0` if passed through). |
| `estimated_cost_usd` | `float` | Yes | Pass 2 calculated cost in USD (`0.0` if passed through). |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class SummarizationConfig {
        <<dataclass, frozen>>
        +ProviderType? summary_provider_type
        +string? summary_model_name
        +float summary_input_price_per_1m_tokens
        +float summary_output_price_per_1m_tokens
        +bool summarize_single_chunk_groups
    }

    class GroupSummary {
        <<dataclass, frozen>>
        +int group_index
        +EventType event_type
        +float? start_s
        +float? end_s
        +int chunk_count
        +string summary_text
        +bool was_summarized_by_llm
        +string? thinking_text
        +int prompt_tokens
        +int completion_tokens
        +float latency_ms
        +float estimated_cost_usd
    }

    class GroupSummarizationService {
        <<Layer 10 Service>>
        -SummarizationConfig config
        -PromptFactory prompt_factory
        -InferenceClient summary_client
        +summarize_all(groups: list~ChunkGroup~, job: VLMInput) async list~GroupSummary~
        -summarize_single_group(group: ChunkGroup, job: VLMInput) async GroupSummary
        -pass_through_group(group: ChunkGroup) GroupSummary
    }

    class GroupSummarizationError {
        <<exception, domain>>
        +string event_id
        +int group_index
        +string reason
    }

    class PromptFactory {
        <<Layer 5>>
        +get_summary_builder() GroupSummaryPromptBuilder
    }

    class InferenceClient {
        <<Layer 6 interface - VLLM or Gemini>>
        +generate_text(prompt: PromptSpec) async InferenceResponse
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -GroupSummarizationService group_summarizer
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> GroupSummarizationService : Pass 2 calls summarize_all(groups, job)
    GroupSummarizationService --> SummarizationConfig : configured at startup
    GroupSummarizationService --> PromptFactory : gets GroupSummaryPromptBuilder
    GroupSummarizationService --> InferenceClient : calls generate_text() per multi-chunk group
    GroupSummarizationService ..> GroupSummary : returns list~GroupSummary~
    GroupSummarizationService ..> GroupSummarizationError : raises on empty output
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant L10 as GroupSummarizationService (Layer 10)
    participant PF as PromptFactory (Layer 5)
    participant IC as Summary InferenceClient (vLLM or Gemini)

    ENG->>L10: summarize_all(chunk_groups, vlm_input)
    L10->>PF: get_summary_builder()
    PF-->>L10: GroupSummaryPromptBuilder

    loop Strictly sequential for each ChunkGroup (0 .. M-1)
        alt group.chunk_count == 1 AND summarize_single_chunk_groups == false
            L10->>L10: pass_through_group(group) (0 LLM tokens, 0ms)
        else Multi-chunk group (or forced summarization)
            L10->>L10: build PromptSpec(GROUP_SUMMARY, group, zone_id)
            L10->>IC: generate_text(prompt_spec)

            alt Transient error (timeout / 503 / 429)
                IC-->>L10: raise InferenceInfraError
                L10-->>ENG: propagate InferenceInfraError (fail-fast)
            else InferenceResponse received
                IC-->>L10: InferenceResponse(raw_text, tokens, cost)
                alt Cleaned summary_text is empty
                    L10-->>ENG: raise GroupSummarizationError (fail-fast)
                else Valid summary
                    L10->>L10: append GroupSummary(index, start_s, end_s, summary_text, metrics)
                end
            end
        end
    end

    L10-->>ENG: list[GroupSummary] (ordered 0 .. M-1)
    Note over ENG: Proceeds to Layer 11 (Output Parsing and Validation)
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> IteratingGroups : summarize_all(groups, job) called

    IteratingGroups --> PassingThrough : single chunk and pass-through enabled
    IteratingGroups --> BuildingSummaryPrompt : multi-chunk group or forced summarization
    IteratingGroups --> DomainFailed : empty groups list

    PassingThrough --> IteratingGroups : next group remains
    PassingThrough --> Completed : final group processed

    BuildingSummaryPrompt --> SummarizingGroup : PromptSpec ready
    SummarizingGroup --> ValidatingText : InferenceResponse received from vLLM or Gemini
    SummarizingGroup --> InfraFailed : InferenceInfraError (fail-fast)

    ValidatingText --> IteratingGroups : non-empty summary saved and next group remains
    ValidatingText --> Completed : final group summary saved
    ValidatingText --> DomainFailed : empty summary text (fail-fast)

    Completed --> [*] : return list of GroupSummary to Layer 11
    InfraFailed --> [*] : propagate InferenceInfraError
    DomainFailed --> [*] : raise GroupSummarizationError
```

---

## 7. Layer 10 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L10-TC-01`** | 3 groups (`[2 chunks]`, `[2 chunks]`, `[1 chunk]`) with `SUMMARIZE_SINGLE_CHUNK_GROUPS=false` | Calls `generate_text()` **2 times** (Groups 0 & 1); Group 2 passes through with `was_summarized_by_llm=False` and `0` cost. |
| **`L10-TC-02`** | Same 3 groups with `SUMMARIZE_SINGLE_CHUNK_GROUPS=true` | Calls `generate_text()` **3 times**; all 3 have `was_summarized_by_llm=True`. |
| **`L10-TC-03`** | Split providers (`VISION_PROVIDER_TYPE=VLLM`, `SUMMARY_PROVIDER_TYPE=GEMINI`) | Layer 8 calls `VLLMHttpAdapter`; Layer 10 calls `GeminiAdapter` with its own `.env` token pricing. |
| **`L10-TC-04`** | Shared provider (`SUMMARY_PROVIDER_TYPE` unset) | Layer 10 reuses the exact same `InferenceClient` instance as Layer 8. |
| **`L10-TC-05`** | Group 1 raises `InferenceInfraError` | Fails fast immediately (Group 2 is NOT called) and propagates `InferenceInfraError`. |
| **`L10-TC-06`** | Provider returns empty/whitespace text for Group 0 | Raises `GroupSummarizationError(event_id, group_index=0)`. |
