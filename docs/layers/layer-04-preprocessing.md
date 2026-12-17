# Layer 4 — Preprocessing & Clip Routing (`3s Chunking → 8 FPS`)

> **Status:** Locked & Documented  
> **Plane:** Control Plane (CPU Media Pipeline)  
> **Package Target:** `src/preprocessing/`

---

## 1. Role & Strict Boundary

Layer 4 takes the verified `LoadedMedia` descriptor from **Layer 3**, routes it to the matching preprocessing strategy (`VIDEO` vs. `IMAGES`), and produces a **uniform `list[MediaChunk]`** containing resized **JPEG bytes** ready for **Layers 5–6**.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Routing `LoadedVideoClip` vs. `LoadedImageSet` via Strategy + Factory | Checking file existence or path security (**Layer 3**) |
| Computing exact 3-second chunk time windows (`[0s–3s]`, `[3s–6s]`, …) with `< 0.5s` tail merge | Building VLM system/user prompts (**Layer 5**) |
| Decoding & sampling video frames at **8 FPS** using **PyAV (FFmpeg)** PTS timestamps | Base64 encoding or HTTP calls to `vLLM` (**Layer 6**) |
| Resizing frames (preserving aspect ratio to `MAX_IMAGE_SIDE`) & encoding to **JPEG bytes** | Chunk descriptions, BERTScore merging, or summarization (**Layers 8–10**) |
| Wrapping `LoadedImageSet` into a single `MediaChunk` (`start_s=None`, `end_s=None`) | RabbitMQ messaging or `ACK`/`NACK` (**Layer 1**) |

---

## 2. Locked Design Decisions

1. **Pure `3s Chunking → 8 FPS` (No SSIM in MVP):**
   - Every video clip is split into fixed **3.0-second** windows and sampled at **8 FPS** (`~24 frames` per chunk).
   - If a source video's `native_fps` is lower than `8 FPS`, Layer 4 takes the available native frames without duplicating them.
   - All tuning parameters live in `WorkerConfig.preprocessing` (loaded from `.env`): `CHUNK_DURATION_S=3.0`, `TARGET_FPS=8`, `MIN_TAIL_CHUNK_S=0.5`, `MAX_IMAGE_SIDE=896`, `JPEG_QUALITY=92`.
2. **Tail-Chunk Merge Rule (`MIN_TAIL_CHUNK_S = 0.5s`):**
   - Remainder `>= 0.5s` (e.g., `7.2s` clip → `[0.0–3.0s]`, `[3.0–6.0s]`, `[6.0–7.2s]`): emitted as its own chunk sampled at `8 FPS`.
   - Remainder `< 0.5s` (e.g., `6.3s` clip → `[0.0–3.0s]`, `[3.0–6.3s]`): merged into the previous chunk so we never waste a GPU call on a tiny sliver (up to `~28 frames` max in that merged chunk).
   - *Note for Layer 7 (`vLLM`):* `--limit-mm-per-prompt` must be set to at least **`32`** images to safely cover 24–28 frames per chunk.
3. **Uniform `list[MediaChunk]` Output:**
   - Both video clips (1..N timestamped chunks) and `normal_scene` image sets (1 untimed chunk with `start_s=None`, `end_s=None`) output the **exact same `list[MediaChunk]` type**, eliminating downstream branching in the Engine and **Layer 8 (Chunk Description)**.
4. **Resized JPEG Bytes Format:**
   - Frames are resized on CPU (longest side `<= MAX_IMAGE_SIDE`, aspect ratio preserved) and encoded as **JPEG `bytes`**. This keeps RAM low and stays provider-agnostic (`VLLMHttpAdapter` wraps them in Base64 Data URIs; future `GeminiAdapter` can send raw JPEG bytes directly).

---

## 3. Data Models

### A. `PreprocessingConfig` (sub-section of `WorkerConfig` from `.env`)

| Field | Type | Default (`.env`) | Description |
| :--- | :--- | :---: | :--- |
| `chunk_duration_s` | `float` | `3.0` | Length of each video chunk in seconds (`CHUNK_DURATION_S`). |
| `target_fps` | `float` | `8.0` | Target sampling rate per second inside each chunk (`TARGET_FPS`). |
| `min_tail_chunk_s` | `float` | `0.5` | Minimum remainder length to emit a separate tail chunk (`MIN_TAIL_CHUNK_S`). |
| `max_image_side` | `int` | `896` | Longest-side resize cap in pixels, preserving aspect ratio (`MAX_IMAGE_SIDE`). |
| `jpeg_quality` | `int` | `92` | JPEG compression quality (`1–95`) for encoded frame bytes (`JPEG_QUALITY`). |
| `default_max_frames` | `int` | `16` | Fallback cap for `LoadedImageSet` when `VLMInput.max_frames` is `null`. |

### B. `MediaChunk` (Output DTO Passed to Layer 8)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `chunk_index` | `int` | Yes | Zero-based chronological index (`0, 1, 2, …`). |
| `start_s` | `float \| None` | No | Chunk start timestamp in seconds (e.g., `0.0`, `3.0`); `None` for untimed `frame_paths`. |
| `end_s` | `float \| None` | No | Chunk end timestamp in seconds (e.g., `3.0`, `6.0`); `None` for untimed `frame_paths`. |
| `frames_jpeg` | `list[bytes]` | Yes | Ordered list of resized JPEG-encoded frame bytes (`>= 1` frame). |
| `frame_count` | `int` | Yes | Number of frames in this chunk (convenience attribute matching `len(frames_jpeg)`). |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class PreprocessingConfig {
        <<dataclass, frozen>>
        +float chunk_duration_s
        +float target_fps
        +float min_tail_chunk_s
        +int max_image_side
        +int jpeg_quality
        +int default_max_frames
    }

    class TimeWindow {
        <<value object, frozen>>
        +int chunk_index
        +float start_s
        +float end_s
    }

    class MediaChunk {
        <<dataclass, frozen>>
        +int chunk_index
        +float? start_s
        +float? end_s
        +list~bytes~ frames_jpeg
        +int frame_count
    }

    class MediaPreprocessorFactory {
        <<Factory / Router>>
        -PreprocessingConfig config
        +get_preprocessor(media: LoadedMedia) MediaPreprocessor
    }

    class MediaPreprocessor {
        <<interface Strategy>>
        +preprocess(media: LoadedMedia, job: VLMInput) list~MediaChunk~
    }

    class VideoChunkPreprocessor {
        <<Concrete Strategy>>
        -PreprocessingConfig config
        -FrameEncoder frame_encoder
        +preprocess(media: LoadedVideoClip, job: VLMInput) list~MediaChunk~
        -build_time_windows(duration_s: float) list~TimeWindow~
        -sample_window_pyav(path: Path, window: TimeWindow) list~Image~
    }

    class ImageSetPreprocessor {
        <<Concrete Strategy>>
        -PreprocessingConfig config
        -FrameEncoder frame_encoder
        +preprocess(media: LoadedImageSet, job: VLMInput) list~MediaChunk~
        -uniform_cap(paths: list~Path~, limit: int) list~Path~
    }

    class FrameEncoder {
        <<Helper>>
        -int max_image_side
        -int jpeg_quality
        +resize_and_encode(image: Image) bytes
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -MediaPreprocessorFactory preprocessor_factory
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> MediaPreprocessorFactory : Step 3 routes LoadedMedia
    MediaPreprocessorFactory --> PreprocessingConfig : configured at startup
    MediaPreprocessorFactory ..> MediaPreprocessor : returns strategy
    MediaPreprocessor <|.. VideoChunkPreprocessor
    MediaPreprocessor <|.. ImageSetPreprocessor
    VideoChunkPreprocessor --> FrameEncoder : resizes & JPEG-encodes
    ImageSetPreprocessor --> FrameEncoder : resizes & JPEG-encodes
    VideoChunkPreprocessor ..> TimeWindow : plans 3s windows
    MediaPreprocessor ..> MediaChunk : outputs list~MediaChunk~
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant FAC as MediaPreprocessorFactory (Layer 4)
    participant VID as VideoChunkPreprocessor
    participant IMG as ImageSetPreprocessor
    participant ENC as FrameEncoder
    participant AV as PyAV (FFmpeg)

    ENG->>FAC: get_preprocessor(loaded_media)

    alt loaded_media.media_kind == VIDEO
        FAC-->>ENG: VideoChunkPreprocessor
        ENG->>VID: preprocess(loaded_video_clip, vlm_input)
        VID->>VID: build_time_windows(duration_s)
        Note over VID: e.g. 7.2s splits into 0-3s, 3-6s, 6-7.2s (tail under 0.5s merges into previous)

        loop For each TimeWindow
            VID->>AV: decode frames at 8 FPS within [start_s, end_s]
            AV-->>VID: raw RGB frames (up to ~24 frames)
            VID->>ENC: resize_and_encode(frames)
            ENC-->>VID: list[bytes] (resized JPEG bytes)
            VID->>VID: build MediaChunk(index, start_s, end_s, frames_jpeg)
        end

        alt Zero decodable frames produced
            VID-->>ENG: raise MediaDomainError("No decodable frames")
        else Chunks ready
            VID-->>ENG: list[MediaChunk]
            Note over ENG: Proceeds to Layer 5 (Prompt Builder)
        end

    else loaded_media.media_kind == IMAGES
        FAC-->>ENG: ImageSetPreprocessor
        ENG->>IMG: preprocess(loaded_image_set, vlm_input)
        IMG->>IMG: uniform_cap(resolved_paths, max_frames or default_max_frames)
        IMG->>ENC: resize_and_encode(images)
        ENC-->>IMG: list[bytes]
        IMG-->>ENG: [MediaChunk(chunk_index=0, start_s=None, end_s=None, frames_jpeg)]
        Note over ENG: Same list[MediaChunk] type proceeds to Layer 5
    end
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> RoutingMedia : LoadedMedia received from Layer 3

    RoutingMedia --> PlanningWindows : media_kind == VIDEO
    RoutingMedia --> CappingImages : media_kind == IMAGES

    PlanningWindows --> DecodingChunk : 3s windows built (tail under 0.5s merged)

    DecodingChunk --> EncodingChunkFrames : 8 FPS frames decoded via PyAV
    DecodingChunk --> Failed : PyAV decode error

    EncodingChunkFrames --> DecodingChunk : next TimeWindow remaining
    EncodingChunkFrames --> ValidatingOutput : all windows encoded

    ValidatingOutput --> ChunksReady : at least 1 valid MediaChunk
    ValidatingOutput --> Failed : zero decodable frames

    CappingImages --> EncodingImageSet : frame_paths capped to max_frames
    EncodingImageSet --> ChunksReady : single untimed MediaChunk built
    EncodingImageSet --> Failed : image decode error

    ChunksReady --> [*] : return list of MediaChunk to Layer 5
    Failed --> [*] : raise MediaDomainError
```

---

## 7. Chunking & Tail-Merge Examples

| Clip Duration | Resulting `TimeWindow`s (`3.0s`, `min_tail = 0.5s`) | Frames @ `8 FPS` (Approx.) |
| :--- | :--- | :--- |
| **`9.0s`** | `[0.0–3.0s]`, `[3.0–6.0s]`, `[6.0–9.0s]` | `24`, `24`, `24` |
| **`7.2s`** | `[0.0–3.0s]`, `[3.0–6.0s]`, `[6.0–7.2s]` | `24`, `24`, `10` |
| **`6.3s`** *(tail `0.3s < 0.5s`)* | `[0.0–3.0s]`, `[3.0–6.3s]` *(tail merged)* | `24`, `26` |
| **`1.8s`** *(short clip `< 3.0s`)* | `[0.0–1.8s]` | `14` |
| **`normal_scene` (`frame_paths`)** | 1 untimed chunk (`start_s=None`, `end_s=None`) | `<= max_frames` |

---

## 8. Layer 4 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L4-TC-01`** | `9.0s` video @ `30 FPS` | Outputs 3 `MediaChunk`s (`[0–3s]`, `[3–6s]`, `[6–9s]`), ~24 resized JPEG frames each. |
| **`L4-TC-02`** | `7.2s` video (tail `1.2s >= 0.5s`) | Outputs 3 `MediaChunk`s (`[0–3s]`, `[3–6s]`, `[6–7.2s]`). |
| **`L4-TC-03`** | `6.3s` video (tail `0.3s < 0.5s`) | Outputs 2 `MediaChunk`s (`[0–3s]`, `[3–6.3s]`), tail merged into chunk 1. |
| **`L4-TC-04`** | `2.0s` short clip (`< 3.0s`) | Outputs 1 `MediaChunk` (`[0–2.0s]`, ~16 frames). |
| **`L4-TC-05`** | Low-FPS source video (`4 FPS`, `6.0s`) | Outputs 2 chunks with native ~12 frames each (no duplicated frames). |
| **`L4-TC-06`** | `LoadedImageSet` (6 `.jpg` frames, `1920×1080`) | Outputs 1 untimed `MediaChunk` (`start_s=None`, `end_s=None`) with 6 JPEG frames resized to `<= 896px`. |
| **`L4-TC-07`** | Aspect ratio check (`1920×1080`, `MAX_IMAGE_SIDE=896`) | Resized JPEG decodes to `896×504` (aspect ratio preserved). |
