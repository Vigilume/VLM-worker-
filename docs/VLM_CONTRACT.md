# Vigilume — VLM Worker Integration Contract 


---

## 1. Input Contract — FROM Backend (`vlm.jobs` → `VLMInput`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `event_id` | `string` | Yes | Unique surveillance event ID (non-empty). Echoed in output for SQL correlation. Missing/empty triggers immediate reject to `vlm.jobs.dlq`. |
| `event_type` | `string` enum | Yes | Detected event category: `"fight"`, `"fall"`, `"abandoned_object"`, or `"normal_scene"`. |
| `is_fight` | `bool` | Yes | Upstream Perception flag indicating fight detection (strict boolean). |
| `is_fall` | `bool` | Yes | Upstream Perception flag indicating fall detection (strict boolean). |
| `is_abandoned_object` | `bool` | Yes | Upstream Perception flag indicating abandoned-object detection (strict boolean). |
| `clip_path` | `string \| null` | Conditional | Video clip path under Shared Storage (`.mp4`, `.avi`, `.mkv`, `.mov`, no `..`). Required for `"fight"`, `"fall"`, and `"abandoned_object"`; optional for `"normal_scene"` if `frame_paths` is provided. |
| `frame_paths` | `list[string]` | Conditional | Pre-extracted image paths (`.jpg`, `.jpeg`, `.png`, no `..`). Optional for `"normal_scene"` (required only if `clip_path` is `null`). |
| `zone_id` | `string \| null` | No | Optional camera zone identifier (e.g., `"zone-lobby-01"`) used to ground the VLM prompt and echoed in output. |
| `max_frames` | `int \| null` | No | Optional upper frame cap (`> 0`) for `frame_paths`; falls back to Worker `.env` config when `null`. |

### Input Cross-Field Rules
- At most **one** of `is_fight`, `is_fall`, and `is_abandoned_object` may be `true` in a single job.
- `"fight"`, `"fall"`, and `"abandoned_object"` **must** provide a non-empty `clip_path`.
- `"normal_scene"` **must** provide **either** a non-empty `clip_path` **or** a non-empty `frame_paths` list.
- All file paths must stay inside the configured `SHARED_STORAGE_ROOT` (no `..` traversal or external symlinks).

---

## 2. Output Contract — TO Backend (`vlm.results` → `VLMOutput`)

### A. Top-Level Payload (`VLMOutput`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `event_id` | `string` | Yes | Matches input `event_id` for idempotent SQL update. |
| `event_type` | `string` enum | Yes | Echoed from input: `"fight"`, `"fall"`, `"abandoned_object"`, or `"normal_scene"`. |
| `zone_id` | `string \| null` | No | Echoed from input `zone_id`. |
| `is_fight` | `bool` | Yes | Final fight flag (echoed from input; `false` whenever `status == "error"`). |
| `is_fall` | `bool` | Yes | Final fall flag (echoed from input; `false` whenever `status == "error"`). |
| `is_abandoned_object` | `bool` | Yes | Final abandoned-object flag (echoed from input; `false` whenever `status == "error"`). |
| `status` | `string` enum | Yes | Execution status: `"ok"` or `"error"`. |
| `response_type` | `string` enum | Yes | Explicit response classification: `"ok"`, `"domain_error"`, or `"infra_error"`. |
| `description` | `string \| null` | Conditional | Merged timestamped timeline string (e.g., `"[0.0s - 6.0s] ...\n[6.0s - 12.0s] ..."`). Non-empty when `"ok"`, `null` when `"error"`. |
| `segments` | `list[SegmentSummary]` | Yes | Ordered list of semantically merged & summarized activity groups. Non-empty when `"ok"`, `[]` when `"error"`. |
| `chunks` | `list[ChunkSummary]` | Yes | Ordered list of individual 3-second chunk descriptions (linked to `group_index`). Non-empty when `"ok"`, `[]` when `"error"`. |
| `model_version` | `string` | Yes | Composite model + prompt version tag (e.g., `"qwen3.5-27b+gemini-2.5-flash:v1"`). |
| `error` | `string \| null` | Conditional | Failure reason. `null` when `"ok"`, non-empty string when `"error"`. |
| `metadata` | `ProcessingMetadata` | Yes | Structured audit, model, chunking, token, latency, and USD cost telemetry. |

### B. `SegmentSummary` (Items Inside `segments[]`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `group_index` | `int` | Yes | Zero-based chronological index of the merged semantic group (`0, 1, 2, …`). |
| `event_type` | `string` enum | Yes | Event category for this segment. |
| `start_s` | `float \| null` | No | Segment start timestamp in seconds (`0.0`, `6.0`, …); `null` for untimed `frame_paths`. |
| `end_s` | `float \| null` | No | Segment end timestamp in seconds (`6.0`, `12.0`, …); `null` for untimed `frame_paths`. |
| `chunk_count` | `int` | Yes | Number of 3-second chunks merged into this segment (`>= 1`). |
| `summary_text` | `string` | Yes | Concise natural-language summary describing what occurred in this segment. |
| `was_summarized_by_llm` | `bool` | Yes | `true` if rewritten by Pass 2 LLM; `false` if passed through from a 1-chunk group. |

### C. `ChunkSummary` (Items Inside `chunks[]`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `chunk_index` | `int` | Yes | Zero-based chronological index of the 3-second chunk (`0, 1, 2, …`). |
| `group_index` | `int` | Yes | Index of the `SegmentSummary` group in `segments[]` that this chunk belongs to. |
| `event_type` | `string` enum | Yes | Event category for this chunk. |
| `start_s` | `float \| null` | No | Chunk start timestamp in seconds (`0.0`, `3.0`, …); `null` for untimed `frame_paths`. |
| `end_s` | `float \| null` | No | Chunk end timestamp in seconds (`3.0`, `6.0`, …); `null` for untimed `frame_paths`. |
| `description` | `string` | Yes | Cleaned Pass 1 description for this individual 3-second chunk. |

### D. `ProcessingMetadata` (Inside `metadata`)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `vision_provider` | `string` | Yes | Pass 1 provider (e.g., `"VLLM"`, `"GEMINI"`). |
| `vision_model` | `string` | Yes | Pass 1 model ID (e.g., `"Qwen/Qwen3.5-27B"`). |
| `summary_provider` | `string` | Yes | Pass 2 provider (e.g., `"VLLM"` or `"GEMINI"`). |
| `summary_model` | `string` | Yes | Pass 2 model ID (e.g., `"gemini-2.5-flash"`). |
| `prompt_version` | `string` | Yes | Prompt version tag (e.g., `"v1"`). |
| `clip_duration_s` | `float \| null` | No | Total video clip duration in seconds (`null` for untimed images or pre-load errors). |
| `total_chunks` | `int` | Yes | Total 3s chunks produced (`0` on pre-chunk errors). |
| `merged_groups` | `int` | Yes | Total semantic groups produced (`0` on pre-merge errors). |
| `merge_threshold` | `float` | Yes | BERTScore F1 threshold used for semantic merging (default `0.65`). |
| `total_prompt_tokens` | `int` | Yes | Combined Pass 1 + Pass 2 input tokens (`>= 0`). |
| `total_completion_tokens` | `int` | Yes | Combined Pass 1 + Pass 2 output tokens (`>= 0`). |
| `total_latency_ms` | `float` | Yes | End-to-end processing time in milliseconds (`>= 0`). |
| `total_estimated_cost_usd` | `float` | Yes | Combined Pass 1 + Pass 2 USD cost (`>= 0.0`). |
| `processed_at_utc` | `string` | Yes | ISO-8601 UTC completion timestamp (e.g., `"2026-12-17T19:50:00Z"`). |

---

## 3. Error, Retry & Idempotency Rules

| Outcome | What Backend Receives on `vlm.results` | Action on `vlm.jobs` | Backend Expected Behavior |
| :--- | :--- | :--- | :--- |
| **Success** | `status: "ok"`, `response_type: "ok"`, `description`, `segments[]`, `chunks[]`, `metadata` | `ACK` | Update SQL event `VLM status = Completed` (idempotent by `event_id`) and enqueue `indexing.jobs`. |
| **Domain Error** *(bad schema with `event_id`, missing/corrupt clip)* | `status: "error"`, `response_type: "domain_error"`, `description: null`, `segments: []`, `chunks: []`, `error: "..."` | `ACK` *(no retries)* | Mark SQL event `VLM status = Failed` and log `error`. |
| **Transient Infra Error (Attempts 1–2)** *(GPU down/timeout)* | Nothing yet *(Worker pauses consuming, waits for `/health`, retries)* | `NACK(requeue=True)` | Event remains `Pending` while retried. |
| **Transient Infra Error (Final Attempt)** | `status: "error"`, `response_type: "infra_error"`, `error: "..."` | `ACK` | Mark SQL event `VLM status = Failed` (event never hangs in `Pending`). |
| **Poison Message** *(broken JSON / missing `event_id`)* | Nothing *(no `event_id` to correlate)* | `reject(requeue=False)` → `vlm.jobs.dlq` | Inspect/alert on `vlm.jobs.dlq`. |


---

## 4. Sample JSON Payloads

### A. Sample Input (`vlm.jobs`)

```json
{
  "event_id": "evt-20261217-1042",
  "event_type": "fight",
  "is_fight": true,
  "is_fall": false,
  "is_abandoned_object": false,
  "clip_path": "/shared/evidence/zone-lobby-01/evt-1042.mp4",
  "frame_paths": [],
  "zone_id": "zone-lobby-01",
  "max_frames": null
}
```

### B. Sample Success Output (`vlm.results`)

```json
{
  "event_id": "evt-20261217-1042",
  "event_type": "fight",
  "zone_id": "zone-lobby-01",
  "is_fight": true,
  "is_fall": false,
  "is_abandoned_object": false,
  "status": "ok",
  "response_type": "ok",
  "description": "[0.0s - 6.0s] Two individuals argue and shove each other near the main lobby entrance.\n[6.0s - 9.0s] A third person steps between them and separates both individuals.",
  "segments": [
    {
      "group_index": 0,
      "event_type": "fight",
      "start_s": 0.0,
      "end_s": 6.0,
      "chunk_count": 2,
      "summary_text": "Two individuals argue and shove each other near the main lobby entrance.",
      "was_summarized_by_llm": true
    },
    {
      "group_index": 1,
      "event_type": "fight",
      "start_s": 6.0,
      "end_s": 9.0,
      "chunk_count": 1,
      "summary_text": "A third person steps between them and separates both individuals.",
      "was_summarized_by_llm": false
    }
  ],
  "chunks": [
    {
      "chunk_index": 0,
      "group_index": 0,
      "event_type": "fight",
      "start_s": 0.0,
      "end_s": 3.0,
      "description": "Two people confront each other aggressively near the lobby doors."
    },
    {
      "chunk_index": 1,
      "group_index": 0,
      "event_type": "fight",
      "start_s": 3.0,
      "end_s": 6.0,
      "description": "One person shoves the other during a heated altercation by the entrance."
    },
    {
      "chunk_index": 2,
      "group_index": 1,
      "event_type": "fight",
      "start_s": 6.0,
      "end_s": 9.0,
      "description": "A third person steps between them and separates both individuals."
    }
  ],
  "model_version": "qwen3.5-27b+gemini-2.5-flash:v1",
  "error": null,
  "metadata": {
    "vision_provider": "VLLM",
    "vision_model": "Qwen/Qwen3.5-27B",
    "summary_provider": "GEMINI",
    "summary_model": "gemini-2.5-flash",
    "prompt_version": "v1",
    "clip_duration_s": 9.0,
    "total_chunks": 3,
    "merged_groups": 2,
    "merge_threshold": 0.65,
    "total_prompt_tokens": 34200,
    "total_completion_tokens": 680,
    "total_latency_ms": 8420.5,
    "total_estimated_cost_usd": 0.00042,
    "processed_at_utc": "2026-12-17T19:50:00Z"
  }
}
```

### C. Sample Error Output (`vlm.results`)

```json
{
  "event_id": "evt-20261217-1043",
  "event_type": "fall",
  "zone_id": "zone-corridor-02",
  "is_fight": false,
  "is_fall": false,
  "is_abandoned_object": false,
  "status": "error",
  "response_type": "domain_error",
  "description": null,
  "segments": [],
  "chunks": [],
  "model_version": "qwen3.5-27b+gemini-2.5-flash:v1",
  "error": "Clip file not found: /shared/evidence/zone-corridor-02/evt-1043.mp4",
  "metadata": {
    "vision_provider": "VLLM",
    "vision_model": "Qwen/Qwen3.5-27B",
    "summary_provider": "GEMINI",
    "summary_model": "gemini-2.5-flash",
    "prompt_version": "v1",
    "clip_duration_s": null,
    "total_chunks": 0,
    "merged_groups": 0,
    "merge_threshold": 0.65,
    "total_prompt_tokens": 0,
    "total_completion_tokens": 0,
    "total_latency_ms": 14.2,
    "total_estimated_cost_usd": 0.0,
    "processed_at_utc": "2026-12-17T19:50:05Z"
  }
}
```
