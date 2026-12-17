# Layer 3 — Clip & Media Loader (Disk / Shared Storage)

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Storage I/O Boundary)  
> **Package Target:** `src/media/`

---

## 1. Role & Strict Boundary

Layer 3 resolves media paths from `VLMInput` against **Shared File Storage / Local Disk**, verifies path containment and file integrity, and probes video/image metadata so **Layer 4** can run chunking and frame sampling safely without worrying about missing or corrupt files.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Resolving `clip_path` / `frame_paths` under `SHARED_STORAGE_ROOT` | JSON parsing or schema validation (**Layer 2**) |
| Enforcing filesystem containment (blocking symlink / root escapes) | Splitting videos into 3-second chunks or 8 FPS sampling (**Layer 4**) |
| Verifying file existence, read permissions, and non-zero file size | Resizing frames or Base64 JPEG encoding (**Layer 4**) |
| Probing video containers via **PyAV (FFmpeg)** for metadata (`duration_s`, `native_fps`, resolution, stream integrity) | Calling `vLLM` or building prompts (**Layers 5–7**) |
| Verifying image readability for `frame_paths` | Calling RabbitMQ `ACK`/`NACK` (**Layer 1**) |
| Raising `MediaDomainError` on any missing, unauthorized, or corrupt media | |

---

## 2. Locked Design Decisions

1. **Swappable `MediaLoader` Interface:**
   - The **VLM Worker Engine** depends only on the `MediaLoader` interface.
   - MVP uses **`LocalDiskMediaLoader`** (configured once at startup with `config.storage` — a sub-section of `WorkerConfig` loaded from `.env`: `SHARED_STORAGE_ROOT`, `MAX_FILE_SIZE_MB`, `MIN_CLIP_DURATION_S`). Future backends (`S3MediaLoader`, `HttpMediaLoader`) plug in with zero changes to Layer 4 or the Engine.
2. **Metadata & Integrity Check Only (No Eager Full-Video Decode):**
   - For video clips, Layer 3 opens the container with **PyAV**, validates that a decodable video stream exists (`duration_s > 0`), extracts metadata, and closes the handle immediately—returning a lightweight **`LoadedVideoClip`** descriptor.
   - Layer 4 then seeks and decodes **only** the frames needed for **3-second chunking @ 8 FPS**, keeping RAM usage flat even on long recording clips.
3. **PyAV (FFmpeg) Video Backend:**
   - Chosen over OpenCV for accurate PTS (Presentation Timestamp) handling on variable-FPS CCTV / RTSP recordings, ensuring exact `[0s–3s]`, `[3s–6s]`, … chunk boundaries in Layer 4.
4. **Media Route Precedence (for `normal_scene`):**
   - If `VLMInput.clip_path` is present, Layer 3 loads it as a **`LoadedVideoClip`**; otherwise it loads `VLMInput.frame_paths` as a **`LoadedImageSet`**.
5. **Permanent Domain Error Mapping:**
   - Missing file, path outside `SHARED_STORAGE_ROOT`, unreadable file, 0-byte file, missing video stream, or corrupt image → raises **`MediaDomainError`** (permanent error → Engine emits `status: "error"` + Layer 1 `ACK`s, zero retries).

---

## 3. Output Models (Passed to Layer 4)

### A. `LoadedVideoClip` (when `clip_path` is used)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `media_kind` | `MediaKind` (`VIDEO`) | Yes | Discriminator indicating this is a video clip descriptor. |
| `resolved_path` | `Path` | Yes | Canonical, verified absolute path inside `SHARED_STORAGE_ROOT`. |
| `duration_s` | `float` | Yes | Total clip duration in seconds (`> 0`), probed via PyAV. |
| `native_fps` | `float` | Yes | Average/nominal frame rate of the source video stream. |
| `total_frames` | `int` | Yes | Total frame count (estimated from `duration_s * native_fps` if container omits it). |
| `width` | `int` | Yes | Native video frame width in pixels. |
| `height` | `int` | Yes | Native video frame height in pixels. |

### B. `LoadedImageSet` (when `frame_paths` is used)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `media_kind` | `MediaKind` (`IMAGES`) | Yes | Discriminator indicating this is a set of pre-extracted image frames. |
| `resolved_paths` | `list[Path]` | Yes | Ordered list of verified, readable image paths inside `SHARED_STORAGE_ROOT`. |
| `count` | `int` | Yes | Number of verified images (`>= 1`). |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class StorageConfig {
        <<dataclass, frozen>>
        +Path shared_storage_root
        +int max_file_size_mb
        +float min_clip_duration_s
    }

    class MediaKind {
        <<enumeration>>
        VIDEO
        IMAGES
    }

    class LoadedMedia {
        <<abstract / union DTO>>
        +MediaKind media_kind
    }

    class LoadedVideoClip {
        <<dataclass, frozen>>
        +MediaKind media_kind = VIDEO
        +Path resolved_path
        +float duration_s
        +float native_fps
        +int total_frames
        +int width
        +int height
    }

    class LoadedImageSet {
        <<dataclass, frozen>>
        +MediaKind media_kind = IMAGES
        +list~Path~ resolved_paths
        +int count
    }

    class MediaLoader {
        <<interface>>
        +load(job: VLMInput) LoadedMedia
    }

    class LocalDiskMediaLoader {
        <<Concrete Implementation>>
        -StorageConfig config
        +load(job: VLMInput) LoadedMedia
        -resolve_safe_path(raw_path: string) Path
        -verify_file_readable(path: Path) void
        -probe_video_pyav(path: Path) LoadedVideoClip
        -verify_images(paths: list~Path~) LoadedImageSet
    }

    class S3MediaLoader {
        <<future implementation>>
        +load(job: VLMInput) LoadedMedia
    }

    class MediaDomainError {
        <<exception>>
        +string event_id
        +string reason
        +string? failed_path
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -MediaLoader media_loader
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> MediaLoader : Step 2 calls load(vlm_input)
    MediaLoader <|.. LocalDiskMediaLoader
    MediaLoader <|.. S3MediaLoader
    LocalDiskMediaLoader --> StorageConfig : configured at startup
    MediaLoader ..> LoadedMedia : returns
    LoadedMedia <|-- LoadedVideoClip
    LoadedMedia <|-- LoadedImageSet
    LoadedVideoClip --> MediaKind
    LoadedImageSet --> MediaKind
    LocalDiskMediaLoader ..> MediaDomainError : raises on missing/corrupt/unsafe media
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant LDR as LocalDiskMediaLoader (Layer 3)
    participant FS as Shared Storage / Disk
    participant AV as PyAV (FFmpeg)

    ENG->>LDR: load(vlm_input)

    alt vlm_input.clip_path is set (Video Route)
        LDR->>LDR: resolve_safe_path(clip_path) against SHARED_STORAGE_ROOT
        alt Path escapes root or missing / unreadable / 0 bytes
            LDR-->>ENG: raise MediaDomainError
            Note over ENG: Permanent error -> status="error" + ACK
        else File exists & readable
            LDR->>FS: open container
            LDR->>AV: probe video stream (duration, fps, width, height)
            alt Corrupt container, no video stream, or duration <= 0
                AV-->>LDR: FFmpeg / InvalidData error
                LDR-->>ENG: raise MediaDomainError("Corrupt video clip")
            else Valid video metadata
                AV-->>LDR: metadata
                LDR-->>ENG: LoadedVideoClip(resolved_path, duration_s, native_fps, ...)
                Note over ENG: Proceeds to Layer 4 (3s Chunking & 8 FPS)
            end
        end

    else vlm_input.frame_paths is set (Image Route)
        loop For each path in frame_paths
            LDR->>LDR: resolve_safe_path(path) & verify_file_readable(path)
            LDR->>FS: verify image header (Pillow verify)
        end
        alt Any image missing, outside root, or corrupt
            LDR-->>ENG: raise MediaDomainError
        else All images valid
            LDR-->>ENG: LoadedImageSet(resolved_paths, count)
            Note over ENG: Proceeds to Layer 4 (Image Preprocessing)
        end
    end
```

---

## 6. Layer 3 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L3-TC-01`** | Valid `.mp4` clip inside `SHARED_STORAGE_ROOT` | Returns `LoadedVideoClip` with accurate `duration_s`, `native_fps`, `width`, `height`. |
| **`L3-TC-02`** | Valid `normal_scene` `frame_paths` (`.jpg`) inside root | Returns `LoadedImageSet` with all verified `resolved_paths` and `count`. |
| **`L3-TC-03`** | Missing file on disk | Raises `MediaDomainError("File not found")` → `status="error"` + `ACK`. |
| **`L3-TC-04`** | Symlink or path resolving outside `SHARED_STORAGE_ROOT` | Raises `MediaDomainError("Path outside storage root")` → `status="error"` + `ACK`. |
| **`L3-TC-05`** | 0-byte or truncated/corrupt `.mp4` file | PyAV probe fails → raises `MediaDomainError("Corrupt video clip")`. |
| **`L3-TC-06`** | Audio-only `.mp4` (no video stream) | Raises `MediaDomainError("No video stream found")`. |
| **`L3-TC-07`** | `frame_paths` where 1 of 4 images is corrupt | Raises `MediaDomainError` naming the corrupt image path. |
