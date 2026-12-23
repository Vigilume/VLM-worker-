# Layer 2 — Input Validation

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Contract Guard — Pure CPU, Zero Disk/Network I/O)  
> **Package Target:** `src/validation/` & `src/domain/`

---

## 1. Role & Strict Boundary

Layer 2 is the **first gate inside the VLM Worker Engine**. Because RabbitMQ treats message bodies as opaque bytes, Layer 2 converts raw JSON bytes into a strongly typed, validated **Pydantic v2 Event Model (`VLMInput`)** before any disk I/O or GPU work happens.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Decoding raw UTF-8 JSON bytes & checking JSON syntax | Reading RabbitMQ headers or calling `ACK`/`NACK`/`reject` (**Layer 1**) |
| Extracting & verifying `event_id` first (Poison vs. Domain error split) | Checking if the file actually exists on disk or is readable (**Layer 3**) |
| Validating all fields & types via **Pydantic v2** into an attribute-only `VLMInput` model | Chunking, FPS sampling, or frame resizing (**Layer 4**) |
| Cross-field media & flag rules (`fight`/`fall`/`abandoned_object` → `clip_path`; `normal_scene` → `clip_path` or `frame_paths`; at most one flag `true`) | Chunk duration (`3s`) and FPS (`8`) settings (owned by Worker `.env` config) |
| Path syntax & security guards (non-empty, no `..` traversal, allowed media extensions) | |
| Raising `PoisonMessageError` or `InputContractError` with clear field-level reasons | |

---

## 2. Locked Design Decisions

1. **Event Types & Media Presence (No Separate `recording` Type):**
   - Supported `event_type` values are **`fight`**, **`fall`**, **`abandoned_object`**, and **`normal_scene`**. Recording videos live on disk/storage and are referenced by `clip_path`.
   - At most **one** of `is_fight`, `is_fall`, and `is_abandoned_object` may be `true` in a single job.
   - Every valid event must provide its required media source:
     - `fight` / `fall` / `abandoned_object` → non-empty `clip_path` (video extension: `.mp4`, `.avi`, `.mkv`, `.mov`).
     - `normal_scene` → **either** non-empty `clip_path` (video) **or** non-empty `frame_paths` (images: `.jpg`, `.jpeg`, `.png`) — both modes are valid as long as at least one is provided.
2. **Attribute-Only Pydantic v2 Event Model (`VLMInput`):**
   - `VLMInput` is a frozen **Pydantic v2 `BaseModel`** containing only typed data attributes (no business logic or I/O methods). Incoming JSON keys (such as `clip_path`, `frame_paths`, `event_id`) map directly to typed model attributes.
3. **Chunking & FPS Stay in Worker Config:**
   - `3s` chunking and `8 FPS` are governed exclusively by `WorkerConfig` (`.env`), keeping the Backend input JSON contract clean and stable.
4. **Syntax & Security Only (Zero Disk I/O):**
   - Layer 2 checks path format (non-empty string, no `..` traversal, allowed file extensions) without touching the filesystem. File existence and corruption checks belong strictly to **Layer 3**.
5. **Two-Step Error Classification:**
   - **Step 1 (Poison Gate):** Invalid UTF-8, invalid JSON, non-object JSON, or missing/empty `event_id` → raises **`PoisonMessageError`** (cannot correlate an error result → Layer 1 rejects to `vlm.jobs.dlq`).
   - **Step 2 (Contract Gate):** `event_id` is valid, but Pydantic field types, enums, cross-field rules, or path syntax fail → raises **`InputContractError(event_id, reason)`** (Engine publishes `status: "error"` + Layer 1 `ACK`s).

---

## 3. `VLMInput` Event Model Schema

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `event_id` | `string` | Yes | Unique identifier for the surveillance event; echoed in `VLMOutput` for correlation. Checked first (missing/empty triggers `PoisonMessageError`). |
| `event_type` | `EventType` (`string` enum) | Yes | Category of the detected event: `"fight"`, `"fall"`, `"abandoned_object"`, or `"normal_scene"`. |
| `is_fight` | `bool` | Yes | Upstream Perception flag indicating whether a fight was detected (strict boolean). |
| `is_fall` | `bool` | Yes | Upstream Perception flag indicating whether a fall was detected (strict boolean). |
| `is_abandoned_object` | `bool` | Yes | Upstream Perception flag indicating whether an abandoned object was detected (strict boolean). |
| `clip_path` | `string \| null` | Conditional | Path to the recorded video clip (`.mp4`, `.avi`, `.mkv`, `.mov`). Required for `fight`/`fall`/`abandoned_object`; optional for `normal_scene` if `frame_paths` is provided. Must not contain `..`. |
| `frame_paths` | `list[string]` | Conditional | List of pre-extracted image paths (`.jpg`, `.jpeg`, `.png`). Optional for `normal_scene` (required only if `clip_path` is null). Each path must be non-empty with no `..`. |
| `zone_id` | `string \| null` | No | Optional camera zone identifier (e.g., `"zone-lobby-01"`) used to ground the VLM prompt and output context. |
| `max_frames` | `int \| null` | No | Optional upper limit on sampled frames (`> 0`); falls back to Worker config when omitted. |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class EventType {
        <<enumeration>>
        FIGHT = "fight"
        FALL = "fall"
        ABANDONED_OBJECT = "abandoned_object"
        NORMAL_SCENE = "normal_scene"
    }

    class VLMInput {
        <<Pydantic BaseModel, frozen>>
        +string event_id
        +EventType event_type
        +bool is_fight
        +bool is_fall
        +bool is_abandoned_object
        +string? clip_path
        +list~string~ frame_paths
        +string? zone_id
        +int? max_frames
    }

    class InputValidator {
        <<Layer 2 Guard>>
        -set~string~ allowed_video_exts
        -set~string~ allowed_image_exts
        +validate(raw_json: bytes) VLMInput
        -parse_raw_json(raw_json: bytes) dict
        -extract_event_id(data: dict) string
        -validate_model(data: dict) VLMInput
        -validate_path_safety(path: string, allowed_exts: set) void
    }

    class PoisonMessageError {
        <<exception>>
        +string reason
    }

    class InputContractError {
        <<exception>>
        +string event_id
        +string reason
        +list~string~ field_errors
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -InputValidator input_validator
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> InputValidator : Step 1 calls validate(msg.body)
    InputValidator ..> VLMInput : returns validated model
    VLMInput --> EventType
    InputValidator ..> PoisonMessageError : raises (bad JSON / no event_id)
    InputValidator ..> InputContractError : raises (event_id known, schema invalid)
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant VAL as InputValidator (Layer 2)
    participant MOD as VLMInput (Pydantic v2)

    ENG->>VAL: validate(raw_json: bytes)
    VAL->>VAL: 1. Decode UTF-8 & parse JSON object

    alt Invalid UTF-8, broken JSON, or not a JSON object
        VAL-->>ENG: raise PoisonMessageError("Invalid JSON")
        Note over ENG: Returns EngineDisposition.REJECT_DLQ -> Layer 1 rejects to DLQ
    else Valid JSON object
        VAL->>VAL: 2. Check event_id is non-empty string

        alt Missing or empty event_id
            VAL-->>ENG: raise PoisonMessageError("Missing event_id")
            Note over ENG: Cannot correlate error result -> Layer 1 rejects to DLQ
        else event_id present
            VAL->>MOD: 3. model_validate(data, strict=True)
            Note over MOD: Checks field types, EventType enum, clip/frame cross-rules, path syntax & extensions

            alt Pydantic ValidationError
                MOD-->>VAL: ValidationError (field details)
                VAL-->>ENG: raise InputContractError(event_id, reason, field_errors)
                Note over ENG: Builds VLMOutput(status="error") -> Layer 1 publishes & ACKs
            else All rules pass
                MOD-->>VAL: VLMInput (frozen attribute-only model)
                VAL-->>ENG: VLMInput
                Note over ENG: Proceeds to Layer 3 (Clip & Media Loader)
            end
        end
    end
```

---

## 6. Validation Decision Flow

```mermaid
flowchart TD
    IN["raw_json: bytes (from Layer 1)"] --> J{"Valid UTF-8 JSON object?"}
    J -->|"No"| P["PoisonMessageError -> DLQ"]
    J -->|"Yes"| ID{"Non-empty string event_id?"}
    ID -->|"No"| P
    ID -->|"Yes"| PY{"Pydantic v2 strict schema valid?"}
    PY -->|"No"| C["InputContractError(event_id) -> status='error' + ACK"]
    PY -->|"Yes"| XF{"Media route matches event_type?"}
    XF -->|"No (e.g. fight without clip_path)"| C
    XF -->|"Yes"| PATH{"Safe paths (no '..') & allowed extensions?"}
    PATH -->|"No"| C
    PATH -->|"Yes"| OK["Validated VLMInput -> Layer 3"]
```

---

## 7. Layer 2 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L2-TC-01`** | Valid `fight` or `fall` JSON with `clip_path` (`*.mp4`) | Returns frozen `VLMInput` with all typed attributes populated. |
| **`L2-TC-02`** | Valid `normal_scene` JSON with `frame_paths` (`*.jpg`) **or** `clip_path` (`*.mp4`) | Returns frozen `VLMInput` with the provided media field populated. |
| **`L2-TC-03`** | Malformed JSON or empty bytes | Raises `PoisonMessageError` (→ `reject(requeue=False)` to DLQ). |
| **`L2-TC-04`** | Valid JSON but missing or blank `event_id` | Raises `PoisonMessageError` (→ `reject(requeue=False)` to DLQ). |
| **`L2-TC-05`** | Valid `event_id`, unknown `event_type` (e.g. `"loitering"`) | Raises `InputContractError(event_id)` (→ `status="error"` + `ACK`). |
| **`L2-TC-06`** | `fight` with `clip_path = null`, or `normal_scene` with both `clip_path = null` and `frame_paths = []` | Raises `InputContractError(event_id)` (→ `status="error"` + `ACK`). |
| **`L2-TC-07`** | Path traversal (`../etc/passwd`) or unsupported extension (`.exe`, `.txt`) | Raises `InputContractError(event_id)` (→ `status="error"` + `ACK`). |
| **`L2-TC-08`** | Wrong field types (e.g. `is_fight: "yes"` or `max_frames: 0`) | Raises `InputContractError(event_id)` (→ `status="error"` + `ACK`). |
