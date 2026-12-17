# Layer 9 — Semantic Chunk Merging (BERTScore on CPU)

> **Status:** Locked & Documented  
> **Plane:** Control Plane (CPU Semantic Post-Processing — Zero GPU Usage)  
> **Package Target:** `src/merging/` *(test doubles live in `tests/mocks/`)*

---

## 1. Role & Strict Boundary

Layer 9 reduces fragmentation across the per-chunk descriptions produced by **Layer 8** (e.g., 36 individual 3-second descriptions) by grouping consecutive semantically similar chunks into continuous activity groups (`list[ChunkGroup]`) before **Layer 10 (Group Summarization)**.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Pre-check & early return when `len(chunks) <= 1` (skips BERTScore) | Generating per-chunk descriptions (**Layer 8**) |
| Preloading `BERTScorer` **once at Worker startup on CPU** (`device="cpu"`) | Touching GPU VRAM or `vLLM` KV-Cache (**Layer 7**) |
| Computing **batch pairwise BERTScore F1** across consecutive chunk pairs `(i, i+1)` | Sending summarization requests to `vLLM` (**Layer 10**) |
| Merging consecutive chunks when `same event_type AND F1 >= 0.65` (with optional `MAX_CHUNKS_PER_GROUP` cap) | Final `VLMOutput` contract validation or publishing (**Layers 11–12**) |
| Computing group time boundaries (`start_s = first.start_s`, `end_s = last.end_s`) and recording pairwise F1 telemetry | |

---

## 2. Locked Design Decisions

1. **CPU-Only Execution & Startup Preloading:**
   - `BertScoreCpuScorer` initializes `BERTScorer` **once at Worker startup on `device="cpu"`** so GPU memory and `vLLM` KV-Cache remain 100% dedicated to VLM inference, while avoiding a 5–10 s model reload per event.
2. **Swappable `SimilarityScorer` Interface (Mocks in `tests/mocks/`):**
   - `ChunkMerger` depends only on the `SimilarityScorer` interface.
   - Production uses **`BertScoreCpuScorer`** (`src/merging/`). Unit tests use **`MockSimilarityScorer`** located in **`tests/mocks/`** (keeping production `src/` free of test doubles).
3. **Exact Merge Rule (`same_type AND F1 >= threshold`):**
   - **Pre-check:** `0` chunks → `[]`; `1` chunk → `[ChunkGroup([chunk_0])]` immediately (zero BERTScore compute).
   - **Batch Scoring:** All `N - 1` consecutive pairs `(chunk[0]↔chunk[1], chunk[1]↔chunk[2], …)` are scored in a single CPU batch call.
   - **Iterative Merge:** Consecutive chunks merge into the active group iff:
     1. `chunk[i].event_type == chunk[i+1].event_type`, **AND**
     2. `f1_score[i] >= MERGE_SIMILARITY_THRESHOLD` (default `0.65` in `.env`), **AND**
     3. `MAX_CHUNKS_PER_GROUP` is `None` (default: unlimited) or `len(current_group) < max_chunks_per_group`.
   - Otherwise, close the active group and start a new group at `chunk[i+1]`.
4. **`.env` Configurability:**
   - Threshold (`0.65`), language (`en`), BERTScore backbone model, and optional `MAX_CHUNKS_PER_GROUP` all live in `WorkerConfig.merging` (`.env`).

---

## 3. Data Models

### A. `MergingConfig` (sub-section of `WorkerConfig` from `.env`)

| Field | Type | Default (`.env`) | Description |
| :--- | :--- | :---: | :--- |
| `similarity_threshold` | `float` | `0.65` | Minimum BERTScore F1 required to merge consecutive chunks (`MERGE_SIMILARITY_THRESHOLD`). |
| `bertscore_lang` | `string` | `"en"` | Language code passed to BERTScore (`BERTSCORE_LANG`). |
| `bertscore_model_type` | `string \| null` | `null` | Optional Hugging Face backbone override (defaults to BERTScore's English default). |
| `device` | `string` | `"cpu"` | Always `"cpu"` by default to protect GPU VRAM for `vLLM` (`BERTSCORE_DEVICE`). |
| `max_chunks_per_group` | `int \| null` | `null` | Optional upper cap on chunks per group (`MAX_CHUNKS_PER_GROUP`, `null` = unlimited). |

### B. `ChunkGroup` (Output DTO Passed to Layer 10)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `group_index` | `int` | Yes | Zero-based chronological group index (`0, 1, 2, …`). |
| `event_type` | `EventType` | Yes | Shared event category for all chunks in this group. |
| `start_s` | `float \| None` | No | Start timestamp of the first chunk in the group (`chunks[0].start_s`). |
| `end_s` | `float \| None` | No | End timestamp of the last chunk in the group (`chunks[-1].end_s`). |
| `chunks` | `list[ChunkDescription]` | Yes | Ordered list of `ChunkDescription`s merged into this group (`>= 1`). |
| `chunk_count` | `int` | Yes | Number of chunks in this group (`len(chunks)`). |
| `pairwise_f1_scores` | `list[float]` | Yes | Internal pairwise F1 scores between merged chunks (for observability & threshold tuning). |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class MergingConfig {
        <<dataclass, frozen>>
        +float similarity_threshold
        +string bertscore_lang
        +string? bertscore_model_type
        +string device
        +int? max_chunks_per_group
    }

    class ChunkGroup {
        <<dataclass, frozen>>
        +int group_index
        +EventType event_type
        +float? start_s
        +float? end_s
        +list~ChunkDescription~ chunks
        +int chunk_count
        +list~float~ pairwise_f1_scores
    }

    class SimilarityScorer {
        <<interface>>
        +score_consecutive_pairs(candidates: list~string~, references: list~string~) list~float~
    }

    class BertScoreCpuScorer {
        <<Concrete CPU Scorer - src/merging/>>
        -MergingConfig config
        -BERTScorer scorer
        +score_consecutive_pairs(candidates: list~string~, references: list~string~) list~float~
    }

    class MockSimilarityScorer {
        <<Test Double - tests/mocks/>>
        -list~float~ scripted_scores
        +score_consecutive_pairs(candidates: list~string~, references: list~string~) list~float~
    }

    class ChunkMerger {
        <<Layer 9 Service>>
        -MergingConfig config
        -SimilarityScorer scorer
        +merge(chunks: list~ChunkDescription~) list~ChunkGroup~
        -should_merge(prev: ChunkDescription, curr: ChunkDescription, f1: float, group_len: int) bool
        -build_group(index: int, group_chunks: list~ChunkDescription~, scores: list~float~) ChunkGroup
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -ChunkMerger chunk_merger
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> ChunkMerger : calls merge(chunk_descriptions)
    ChunkMerger --> MergingConfig : configured at startup
    ChunkMerger --> SimilarityScorer : computes batch pairwise F1
    SimilarityScorer <|.. BertScoreCpuScorer
    SimilarityScorer <|.. MockSimilarityScorer
    BertScoreCpuScorer --> MergingConfig : preloads on CPU at startup
    ChunkMerger ..> ChunkGroup : outputs list~ChunkGroup~
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant L9 as ChunkMerger (Layer 9)
    participant BS as BertScoreCpuScorer (CPU)

    ENG->>L9: merge(chunk_descriptions)

    alt len(chunks) <= 1 (Early Return)
        L9-->>ENG: [] or [ChunkGroup(chunks)] (skips BERTScore)
    else len(chunks) >= 2
        L9->>L9: build consecutive pairs (chunks[0..N-2], chunks[1..N-1])
        L9->>BS: score_consecutive_pairs(candidates, references)
        Note over BS: Single batch BERTScore F1 on CPU (protects GPU KV-Cache)
        BS-->>L9: list[float] (N-1 F1 scores)

        loop For each pair i and i+1
            L9->>L9: check same event_type AND F1 >= 0.65 AND under optional cap
            alt Condition satisfied
                L9->>L9: append chunks[i+1] to current group
            else Condition failed (type mismatch or semantic shift)
                L9->>L9: finalize current ChunkGroup and start new group
            end
        end

        L9-->>ENG: list[ChunkGroup] (continuous semantic groups)
        Note over ENG: Proceeds to Layer 10 (Group Summarization)
    end
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> PreChecking : merge(chunks) called

    PreChecking --> GroupsReady : len <= 1 (early return without BERTScore)
    PreChecking --> ScoringBatchCPU : len >= 2

    ScoringBatchCPU --> GroupingPairs : N-1 pairwise F1 scores returned

    GroupingPairs --> GroupingPairs : same_type AND F1 >= 0.65 (append to group)
    GroupingPairs --> GroupingPairs : mismatch OR F1 < 0.65 OR cap reached (split new group)
    GroupingPairs --> GroupsReady : all chunks assigned to ChunkGroups

    GroupsReady --> [*] : return list of ChunkGroup to Layer 10
```

---

## 7. Layer 9 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L9-TC-01`** | `0` chunks or `1` chunk input | Early return (`[]` or 1 `ChunkGroup`); `SimilarityScorer` is **not** called. |
| **`L9-TC-02`** | 5 chunks matching the reference example (pairs: `0.86`, type diff, `0.81`, `0.47`) | Outputs **3 `ChunkGroup`s**: `[0, 1]`, `[2, 3]`, `[4]`, with exact `[start_s, end_s]` spans. |
| **`L9-TC-03`** | Boundary check: `F1 == 0.65` with same `event_type` | Merges (`>= 0.65` inclusive). |
| **`L9-TC-04`** | Boundary check: `F1 == 0.649` with same `event_type` | Splits into a new group. |
| **`L9-TC-05`** | High similarity (`F1 == 0.95`) but different `event_type` | Splits into a new group (type match is mandatory). |
| **`L9-TC-06`** | `MAX_CHUNKS_PER_GROUP = 2` with 4 high-similarity chunks (`0.90` each) | Outputs 2 groups of 2 chunks (`[0, 1]`, `[2, 3]`). |
| **`L9-TC-07`** | `BertScoreCpuScorer` device verification | Runs strictly on `device="cpu"` with zero CUDA allocation. |
