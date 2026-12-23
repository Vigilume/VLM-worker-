# Layer 5 — Prompt Builder

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Pure CPU Prompt Construction — Zero Disk/Network I/O)  
> **Package Target:** `src/prompts/`

---

## 1. Role & Strict Boundary

Layer 5 constructs structured, cache-friendly prompts (`PromptSpec`) for **both VLM passes** in the 12-layer architecture:
- **Pass 1 (Layer 8 — Chunk Description):** Multimodal prompt tailored to `event_type` and `zone_id` for describing each 3-second video chunk (or untimed image set).
- **Pass 2 (Layer 10 — Group Summarization):** Text-only prompt that condenses a semantically merged `ChunkGroup` (from Layer 9) into one concise activity summary.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Holding fixed system prompts (`FIXED_VISION_SYSTEM_PROMPT`, `FIXED_SUMMARY_SYSTEM_PROMPT`) for `vLLM` Automatic Prefix Caching | Encoding JPEG frames or formatting OpenAI JSON messages (**Layer 6**) |
| Dispatching Pass 1 event heads (`Fight`, `Fall`, `AbandonedObject`, `NormalScene`) via `PromptFactory` | Sending HTTP requests to `vLLM` (**Layers 6–8, 10**) |
| Building Pass 2 group summarization prompts via `GroupSummaryPromptBuilder` | Computing BERTScore similarity or grouping chunks (**Layer 9**) |
| Grounding prompts with `zone_id` and tracking `PROMPT_VERSION` | Attaching or formatting final `[0s–3s]` / `[0s–6s]` timeline timestamps (**Layers 8–11**) |
| Aligning optional output-format instructions with `WorkerConfig.parser_mode` | Parsing raw VLM output text (**Layers 8, 11**) |

---

## 2. Locked Design Decisions

1. **In-Code Python Classes + `PROMPT_VERSION`:**
   - All prompts live in versioned Python classes (`BaseChunkPromptBuilder` + Event Heads + `GroupSummaryPromptBuilder`) with a `PROMPT_VERSION` constant tracked in `VLMOutput.model_version` for full auditability and clean Git diffs.
2. **Independent Per-Chunk Prompts in Pass 1 (Zero Rolling Context):**
   - Each 3-second chunk is prompted independently without feeding previous chunk text back into the VLM.
   - **Key Performance Win:** Because `event_type` and `zone_id` are identical across all chunks of a single event, **Layer 8** can build the Pass 1 `PromptSpec` **once per job** and reuse it across all 36 chunks—unlocking concurrent `vLLM` Continuous Batching and 100% KV Prefix Cache hits.
3. **Deterministic Timestamps (Never VLM-Generated):**
   - Pass 1 prompts instruct the VLM to describe the 3-second segment factually and concisely without printing timestamps. Exact `[start_s–end_s]` ranges are tracked deterministically in code by Layers 4, 8, 9, and 10.
4. **Universal `GroupSummaryPromptBuilder` for Pass 2:**
   - One clean summarization builder parameterized by `event_type`, `zone_id`, merged time span (`[start_s–end_s]`), and the ordered chunk descriptions inside the group—producing consistent, concise summaries across all event types.
5. **Prefix-Cache-First Layout (Template Method):**
   - Both builders always place their immutable `FIXED_*_SYSTEM_PROMPT` first, before any dynamic fields (`zone_id`, chunk descriptions), so `vLLM` reuses cached KV blocks on every call.

---

## 3. Data Model (`PromptSpec`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `prompt_kind` | `PromptKind` (`Enum`) | Yes | Identifies whether the prompt is for `CHUNK_DESCRIPTION` (Pass 1) or `GROUP_SUMMARY` (Pass 2). |
| `system_prompt` | `string` | Yes | Immutable system instruction placed first to maximize `vLLM` Automatic Prefix Caching. |
| `user_prompt` | `string` | Yes | Event-specific or group-specific user instruction grounded with `zone_id` (and merged descriptions for Pass 2). |
| `prompt_version` | `string` | Yes | Version tag (e.g., `"v1"`) propagated to `VLMOutput.model_version` for traceability. |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class PromptKind {
        <<enumeration>>
        CHUNK_DESCRIPTION
        GROUP_SUMMARY
    }

    class PromptSpec {
        <<dataclass, frozen>>
        +PromptKind prompt_kind
        +string system_prompt
        +string user_prompt
        +string prompt_version
    }

    class PromptFactory {
        <<Factory / Registry>>
        -dict~EventType, BaseChunkPromptBuilder~ chunk_registry
        -GroupSummaryPromptBuilder summary_builder
        +register_chunk_head(event_type: EventType, builder: BaseChunkPromptBuilder) void
        +get_chunk_builder(event_type: EventType) BaseChunkPromptBuilder
        +get_summary_builder() GroupSummaryPromptBuilder
    }

    class BaseChunkPromptBuilder {
        <<abstract Template Method>>
        #string FIXED_VISION_SYSTEM_PROMPT
        #string PROMPT_VERSION
        +build(job: VLMInput) PromptSpec
        #build_user_head(zone_id: string?)* string
    }

    class FightPromptHead {
        <<Concrete Head>>
        #build_user_head(zone_id: string?) string
    }

    class FallPromptHead {
        <<Concrete Head>>
        #build_user_head(zone_id: string?) string
    }

    class AbandonedObjectPromptHead {
        <<Concrete Head>>
        #build_user_head(zone_id: string?) string
    }

    class NormalScenePromptHead {
        <<Concrete Head>>
        #build_user_head(zone_id: string?) string
    }

    class GroupSummaryPromptBuilder {
        <<Pass 2 Builder>>
        #string FIXED_SUMMARY_SYSTEM_PROMPT
        #string PROMPT_VERSION
        +build(group: ChunkGroup, zone_id: string?) PromptSpec
        -format_group_descriptions(group: ChunkGroup) string
    }

    class UnknownEventTypeError {
        <<exception>>
        +string event_type
    }

    PromptFactory o-- BaseChunkPromptBuilder : dispatches by EventType
    PromptFactory o-- GroupSummaryPromptBuilder : provides for Pass 2
    BaseChunkPromptBuilder <|-- FightPromptHead
    BaseChunkPromptBuilder <|-- FallPromptHead
    BaseChunkPromptBuilder <|-- AbandonedObjectPromptHead
    BaseChunkPromptBuilder <|-- NormalScenePromptHead
    BaseChunkPromptBuilder ..> PromptSpec : produces (CHUNK_DESCRIPTION)
    GroupSummaryPromptBuilder ..> PromptSpec : produces (GROUP_SUMMARY)
    PromptSpec --> PromptKind
    PromptFactory ..> UnknownEventTypeError : raises if unregistered
```

---

## 5. UML Sequence Diagram (Both Passes)

```mermaid
sequenceDiagram
    participant L8 as Layer 8 (Chunk Description)
    participant L10 as Layer 10 (Group Summarization)
    participant PF as PromptFactory (Layer 5)
    participant HEAD as BaseChunkPromptBuilder Head
    participant SUM as GroupSummaryPromptBuilder

    Note over L8,HEAD: Pass 1 - Multimodal Chunk Description (built once per job, reused across all chunks)
    L8->>PF: get_chunk_builder(vlm_input.event_type)
    PF-->>L8: FightPromptHead (or Fall / NormalScene)
    L8->>HEAD: build(vlm_input)
    HEAD->>HEAD: combine FIXED_VISION_SYSTEM_PROMPT + build_user_head(zone_id)
    HEAD-->>L8: PromptSpec(CHUNK_DESCRIPTION, system, user, prompt_version)

    Note over L10,SUM: Pass 2 - Text-Only Group Summarization (built once per merged ChunkGroup)
    L10->>PF: get_summary_builder()
    PF-->>L10: GroupSummaryPromptBuilder
    loop For each merged ChunkGroup from Layer 9
        L10->>SUM: build(chunk_group, vlm_input.zone_id)
        SUM->>SUM: format group descriptions + FIXED_SUMMARY_SYSTEM_PROMPT
        SUM-->>L10: PromptSpec(GROUP_SUMMARY, system, user, prompt_version)
    end
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> Idle

    Idle --> ResolvingChunkHead : Pass 1 request (event_type)
    ResolvingChunkHead --> BuildingChunkPrompt : registered head found
    ResolvingChunkHead --> Failed : unregistered event_type
    BuildingChunkPrompt --> PromptReady : system prefix + event head + zone_id assembled

    Idle --> FormattingGroupText : Pass 2 request (ChunkGroup)
    FormattingGroupText --> BuildingSummaryPrompt : ordered chunk descriptions formatted
    FormattingGroupText --> Failed : empty ChunkGroup
    BuildingSummaryPrompt --> PromptReady : summary system prefix + group context assembled

    PromptReady --> [*] : return frozen PromptSpec
    Failed --> [*] : raise domain error
```

---

## 7. Layer 5 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L5-TC-01`** | Pass 1 build for `fight` with `zone_id="zone-lobby-01"` | Returns `PromptSpec(CHUNK_DESCRIPTION)` with `FIXED_VISION_SYSTEM_PROMPT`, fight head, and `zone-lobby-01` grounded. |
| **`L5-TC-02`** | Pass 1 build for `fall` and `normal_scene` with `zone_id=None` | Returns valid `PromptSpec` gracefully omitting zone reference (no `"None"` literal in prompt text). |
| **`L5-TC-03`** | Prefix cache invariant across all 3 event heads | `system_prompt` string is byte-for-byte identical across `Fight`, `Fall`, and `NormalScene` heads. |
| **`L5-TC-04`** | Unregistered `event_type` requested from `PromptFactory` | Raises `UnknownEventTypeError`. |
| **`L5-TC-05`** | Pass 2 build for a 3-chunk `ChunkGroup` (`[0s–9s]`) | Returns `PromptSpec(GROUP_SUMMARY)` containing `FIXED_SUMMARY_SYSTEM_PROMPT`, `event_type`, `zone_id`, and all 3 chunk descriptions in order. |
| **`L5-TC-06`** | Pass 2 build with empty `ChunkGroup` | Raises validation/domain error instead of sending an empty prompt to `vLLM`. |
