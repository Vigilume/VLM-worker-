# Layer 1 — Event Queue Receiver (AMQP Ingress & Disposition)

> **Status:** Refactored & Aligned with 12-Layer Architecture  
> **Plane:** Control Plane (Inbound Messaging Boundary)  
> **Package Target:** `src/messaging/` *(test doubles live in `tests/mocks/`)*

---

## 1. Role & Strict Boundary

Layer 1 is the **inbound AMQP Receiver** for `vlm.jobs`. With outbound result publishing cleanly separated into **Layer 12 (`VLM Result Sender`)**, Layer 1 focuses strictly on **receiving jobs, enforcing backpressure (`prefetch=1`), executing `ACK`/`NACK`/`reject`, pausing on GPU outages, and graceful shutdown**.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Persistent async AMQP connection (`aio-pika` `connect_robust`) & heartbeats | Publishing `VLMOutput` to `vlm.results` (**Layer 12**) |
| Passive verification of `vlm.jobs` at startup (`passive=True`) | JSON decoding or Pydantic schema validation (**Layer 2**) |
| Backpressure via `basic_qos(prefetch_count=1)` | Reading `.mp4`/`.jpg` files or 3s chunking (**Layers 3–4**) |
| Extracting `body` (`bytes`), `delivery_tag`, `x-delivery-count`, and `message_id` into `RawMessage` | Prompts, VLM calls, BERTScore merging, or summarization (**Layers 5–10**) |
| Executing `ACK`, `NACK(requeue=True)`, or `reject(requeue=False)` based on Engine's `EngineDisposition` | Output assembly or contract validation (**Layer 11**) |
| Pausing consumption on GPU outage & resuming once `/health` returns `200 OK` | Declaring RabbitMQ Quorum Queues / DLX topology (owned by Backend / Infra) |
| Graceful shutdown (`SIGINT` / `SIGTERM`): stop taking new jobs, finish in-flight job, `ACK`, close | |

---

## 2. Locked Design Decisions

1. **Clean Split Between Layer 1 (Receive + Disposition) and Layer 12 (Publish):**
   - Layer 1 **never** builds or publishes `vlm.results` payloads.
   - Instead, `VLMWorkerEngine.handle(msg)` runs Layers 2 → 12 (including Layer 12's `ResultSender.send()` with publisher confirms) and returns an **`EngineDisposition`** (`ACK`, `PAUSE_AND_NACK`, `NACK_REQUEUE`, or `REJECT_DLQ`).
   - Layer 1 can optionally expose its open AMQP channel (`get_channel()`) so Layer 12's `RabbitMQResultSender` reuses the same persistent TCP connection.
2. **Async AMQP Client (`aio-pika` + `asyncio`):**
   - Keeps AMQP heartbeats alive automatically during long multi-chunk VLM jobs without manual background threads.
3. **Resilient Outage & Retry Handling:**
   - **Success / Domain Error / Final-Attempt Infra Error:** Layer 12 has already published and confirmed the result (`ResponseSignal.PUBLISHED_ACK`) → Engine returns `EngineDisposition.ACK` → Layer 1 calls `ack(delivery_tag)`.
   - **Transient GPU Error (Retries Remaining):** Engine returns `EngineDisposition.PAUSE_AND_NACK` → Layer 1 calls **`pause_consuming()` BEFORE `nack(requeue=True)`**, polls GPU `/health` until `200 OK`, then calls `resume_consuming()`.
   - **Transient Publish Failure (Layer 12 returned `ResponseSignal.PUBLISH_FAILED_RETRY`):** Engine returns `EngineDisposition.NACK_REQUEUE` → Layer 1 does **not** `ACK`, allowing safe redelivery.
   - **Poison Message (Layer 2 `PoisonMessageError`):** Engine returns `EngineDisposition.REJECT_DLQ` → Layer 1 calls `reject(delivery_tag)` (`requeue=False` → `vlm.jobs.dlq`).
4. **Passive Topology Verification (`passive=True`) & Clean Backend Handoff:**
   - Verifies `vlm.jobs` exists at startup (fails fast if missing).
   - Production uses **`AioPikaReceiverGateway`** (`src/messaging/`, Backend team integrates); local dev uses **`LocalJsonQueueGateway`** (`src/messaging/`); unit tests use **`MockQueueGateway`** (`tests/mocks/`).

---

## 3. Data Models & Enums

### A. `QueueConfig` (sub-section of `WorkerConfig` from `.env`)

| Field | Type | Default (`.env`) | Description |
| :--- | :--- | :---: | :--- |
| `queue_mode` | `QueueMode` (`Enum`) | `RABBITMQ` | `RABBITMQ` or `LOCAL_JSON` (`QUEUE_MODE`). |
| `rabbitmq_url` | `string` | `amqp://guest:guest@localhost:5672/` | AMQP connection URL (`RABBITMQ_URL`). |
| `jobs_queue` | `string` | `vlm.jobs` | Inbound job queue name (`VLM_JOBS_QUEUE`). |
| `local_jobs_file` | `Path \| null` | `null` | Sample jobs JSON file path when `QUEUE_MODE=local_json` (`LOCAL_JOBS_FILE`). |
| `prefetch_count` | `int` | `1` | Backpressure limit (`PREFETCH_COUNT=1`). |
| `max_delivery_attempts` | `int` | `3` | Matches Quorum Queue `x-delivery-limit` (`MAX_DELIVERY_ATTEMPTS`). |
| `health_poll_interval_s` | `float` | `5.0` | Seconds between GPU `/health` polls while paused (`HEALTH_POLL_INTERVAL_S`). |

### B. `RawMessage` (Passed from Layer 1 → Engine → Layer 2)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `body` | `bytes` | Yes | Raw UTF-8 JSON bytes delivered by RabbitMQ (or local JSON loader). |
| `delivery_tag` | `int` | Yes | Broker delivery identifier used for `ack`/`nack`/`reject`. |
| `delivery_count` | `int` | Yes | Extracted from `x-delivery-count` header (`0` on 1st attempt, `1` on 2nd, `2` on 3rd). |
| `message_id` | `string \| null` | No | Optional AMQP `properties.message_id` for tracing. |
| `correlation_id` | `string \| null` | No | Optional AMQP `properties.correlation_id` forwarded to Layer 12. |
| `headers` | `dict` | Yes | Raw AMQP message headers dictionary. |

### C. `EngineDisposition` (`Enum` — Returned by Engine to Layer 1)

| Member | Cause | Layer 1 AMQP Action |
| :--- | :--- | :--- |
| `ACK` | Layer 12 confirmed publish (`ResponseSignal.PUBLISHED_ACK`) | `ack(delivery_tag)` |
| `PAUSE_AND_NACK` | Transient GPU/vLLM error with retries remaining | `pause_consuming()` → `nack(delivery_tag, requeue=True)` → poll `/health` → `resume_consuming()` |
| `NACK_REQUEUE` | Transient broker publish failure (`ResponseSignal.PUBLISH_FAILED_RETRY`) | `nack(delivery_tag, requeue=True)` |
| `REJECT_DLQ` | Poison message (unparseable JSON or missing `event_id`) | `reject(delivery_tag)` (`requeue=False` → `vlm.jobs.dlq`) |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class QueueMode {
        <<enumeration>>
        RABBITMQ
        LOCAL_JSON
    }

    class EngineDisposition {
        <<enumeration>>
        ACK
        PAUSE_AND_NACK
        NACK_REQUEUE
        REJECT_DLQ
    }

    class QueueConfig {
        <<dataclass, frozen>>
        +QueueMode queue_mode
        +string rabbitmq_url
        +string jobs_queue
        +Path? local_jobs_file
        +int prefetch_count
        +int max_delivery_attempts
        +float health_poll_interval_s
    }

    class RawMessage {
        <<dataclass, frozen>>
        +bytes body
        +int delivery_tag
        +int delivery_count
        +string? message_id
        +string? correlation_id
        +dict headers
    }

    class QueueReceiverGateway {
        <<interface>>
        +connect() async void
        +verify_jobs_queue() async void
        +start_consuming(callback: MessageCallback) async void
        +pause_consuming() async void
        +resume_consuming() async void
        +ack(delivery_tag: int) async void
        +nack(delivery_tag: int, requeue: bool) async void
        +reject(delivery_tag: int) async void
        +get_channel() Any?
        +close() async void
    }

    class AioPikaReceiverGateway {
        <<Backend / Prod - src/messaging/>>
        -QueueConfig config
        -AbstractRobustConnection connection
        -AbstractChannel channel
        -string? consumer_tag
        -dict~int, AbstractIncomingMessage~ inflight
        +connect() async void
        +verify_jobs_queue() async void
        +start_consuming(callback: MessageCallback) async void
        +pause_consuming() async void
        +resume_consuming() async void
        +ack(delivery_tag: int) async void
        +nack(delivery_tag: int, requeue: bool) async void
        +reject(delivery_tag: int) async void
        +get_channel() AbstractChannel
        +close() async void
    }

    class LocalJsonQueueGateway {
        <<Local Dev - src/messaging/>>
        -QueueConfig config
        -deque~RawMessage~ inbox
    }

    class MockQueueGateway {
        <<Test Double - tests/mocks/>>
        +deque~RawMessage~ inbox
        +list~int~ acked_tags
        +list~int~ nacked_tags
        +list~RawMessage~ dlq
    }

    class EventQueueReceiver {
        <<Layer 1 Facade>>
        -QueueConfig config
        -QueueReceiverGateway gateway
        -JobHandler engine_handler
        -HealthCheckFn health_check
        -asyncio.Event shutdown_event
        +run() async void
        +request_shutdown() void
        -on_raw_message(msg: RawMessage) async void
        -apply_disposition(msg: RawMessage, disposition: EngineDisposition) async void
        -wait_until_gpu_healthy() async void
    }

    EventQueueReceiver --> QueueConfig : configured at startup
    EventQueueReceiver --> QueueReceiverGateway : uses interface
    EventQueueReceiver ..> RawMessage : dispatches to Engine
    EventQueueReceiver ..> EngineDisposition : acts on
    QueueReceiverGateway <|.. AioPikaReceiverGateway
    QueueReceiverGateway <|.. LocalJsonQueueGateway
    QueueReceiverGateway <|.. MockQueueGateway
    QueueConfig --> QueueMode
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant RMQ as RabbitMQ (vlm.jobs)
    participant GW as AioPikaReceiverGateway
    participant RCV as EventQueueReceiver (Layer 1)
    participant ENG as VLMWorkerEngine (Layers 2-12)
    participant GPU as GPU Server (/health)

    Note over RCV,GPU: Startup Phase
    RCV->>GPU: poll health_check() until 200 OK
    RCV->>GW: connect() + basic_qos(prefetch_count=1)
    RCV->>GW: verify_jobs_queue() (passive=True)
    RCV->>GW: start_consuming(on_raw_message)

    Note over RMQ,ENG: Per-Job Dispatch
    RMQ->>GW: deliver(body, delivery_tag, x-delivery-count)
    GW->>RCV: on_raw_message(RawMessage)
    RCV->>ENG: handle(RawMessage)
    Note over ENG: Runs Layers 2-11 and Layer 12 (ResultSender.send)

    alt EngineDisposition.ACK (Layer 12 confirmed publish)
        ENG-->>RCV: ACK
        RCV->>GW: ack(delivery_tag)
        GW->>RMQ: basic_ack(delivery_tag)

    else EngineDisposition.REJECT_DLQ (Poison message from Layer 2)
        ENG-->>RCV: REJECT_DLQ
        RCV->>GW: reject(delivery_tag)
        GW->>RMQ: basic_reject(delivery_tag, requeue=False)

    else EngineDisposition.PAUSE_AND_NACK (Transient GPU error, retries left)
        ENG-->>RCV: PAUSE_AND_NACK
        RCV->>GW: pause_consuming()
        GW->>RMQ: basic_cancel(consumer_tag)
        RCV->>GW: nack(delivery_tag, requeue=True)
        GW->>RMQ: basic_nack(delivery_tag, requeue=True)
        loop Wait for GPU recovery
            RCV->>GPU: health_check()
            GPU-->>RCV: 200 OK
        end
        RCV->>GW: resume_consuming()
        GW->>RMQ: basic_consume(vlm.jobs)

    else EngineDisposition.NACK_REQUEUE (Layer 12 publish failed transiently)
        ENG-->>RCV: NACK_REQUEUE
        RCV->>GW: nack(delivery_tag, requeue=True)
        GW->>RMQ: basic_nack(delivery_tag, requeue=True)
    end
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> Starting

    Starting --> WaitingForGPU : config loaded
    WaitingForGPU --> Connecting : GPU /health == 200 OK

    Connecting --> VerifyingQueue : AMQP connected (prefetch=1)
    Connecting --> Stopped : fatal auth or config error

    VerifyingQueue --> Consuming : vlm.jobs verified (passive=True)
    VerifyingQueue --> Stopped : missing queue (fail-fast)

    Consuming --> ProcessingMessage : message delivered
    ProcessingMessage --> Consuming : ACK, REJECT_DLQ, or NACK_REQUEUE
    ProcessingMessage --> PausedForHealth : PAUSE_AND_NACK (pause before NACK)

    PausedForHealth --> Consuming : GPU /health == 200 OK / resume_consuming()
    PausedForHealth --> Draining : SIGINT / SIGTERM

    Consuming --> Draining : SIGINT / SIGTERM
    ProcessingMessage --> Draining : SIGINT / SIGTERM (after in-flight job finishes)

    Draining --> Stopped : channel and connection closed cleanly
    Stopped --> [*]
```

---

## 7. Layer 1 Verification Test Matrix

| Test ID | Scenario | Expected Behavior |
| :--- | :--- | :--- |
| **`L1-TC-01`** | Startup with missing `vlm.jobs` (`passive=True`) | `verify_jobs_queue()` raises startup error; Worker exits cleanly without consuming. |
| **`L1-TC-02`** | Engine returns `EngineDisposition.ACK` (after Layer 12 confirmed publish) | Layer 1 calls `ack(delivery_tag)`. |
| **`L1-TC-03`** | Engine returns `EngineDisposition.REJECT_DLQ` | Layer 1 calls `reject(delivery_tag)` (`requeue=False` → DLQ). |
| **`L1-TC-04`** | Engine returns `EngineDisposition.PAUSE_AND_NACK` | Layer 1 calls `pause_consuming()` **before** `nack(requeue=True)`, polls `/health`, then calls `resume_consuming()`. |
| **`L1-TC-05`** | Engine returns `EngineDisposition.NACK_REQUEUE` (Layer 12 publish failure) | Layer 1 calls `nack(requeue=True)` without `ACK`ing. |
| **`L1-TC-06`** | `SIGTERM` received mid-job | Pauses consuming immediately, finishes current in-flight job, applies disposition, then closes AMQP connection. |
