# Layer 12 — VLM Result Sender

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Outbound Messaging / Delivery Boundary)  
> **Package Target:** `src/sender/` *(test doubles like `MockResultSender` live in `tests/mocks/`)*

---

## 1. Role & Strict Boundary

Layer 12 is the **dedicated outbound delivery layer** that serializes the validated `VLMOutput` from **Layer 11**, tags it with its **`ResponseType`** enum, delivers the JSON payload through a swappable **`ResultSender`** backend (RabbitMQ `vlm.results` in production or local JSON files during development), and returns a **`ResponseSignal`** so the Engine / Layer 1 knows whether it is safe to `ACK` the original job.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Serializing validated `VLMOutput` into UTF-8 JSON bytes | Assembling or validating `VLMOutput` invariants (**Layer 11**) |
| Classifying every outgoing JSON with `ResponseType` (`OK`, `DOMAIN_ERROR`, `INFRA_ERROR`) | Consuming `vlm.jobs` or executing `ACK`/`NACK`/`reject` (**Layer 1**) |
| Delivering results behind the swappable `ResultSender` interface (`RabbitMQResultSender`, `LocalFileResultSender`) | Running video chunking, VLM inference, or BERTScore merging (**Layers 4–10**) |
| Setting AMQP `delivery_mode=PERSISTENT`, `content_type="application/json"`, `correlation_id`, and awaiting publisher confirms | Direct SQL Server or Vector DB writes (owned by Backend) |
| Returning `SendReceipt(signal: ResponseSignal)` to guarantee **Publish-Before-ACK** | |

---

## 2. Locked Design Decisions

1. **Explicit Response Enums (`ResponseType` & `ResponseSignal`):**
   - **`ResponseType(Enum)`** classifies the JSON payload being sent:
     - `OK` — successful VLM analysis (`status="ok"`).
     - `DOMAIN_ERROR` — permanent data/media/schema error with known `event_id` (`status="error"`).
     - `INFRA_ERROR` — terminal infrastructure failure after retries exhausted (`status="error"`).
   - **`ResponseSignal(Enum)`** reports the delivery outcome back to the Engine / Layer 1:
     - `PUBLISHED_ACK` — payload persisted & confirmed; safe for Layer 1 to `ACK` `vlm.jobs`.
     - `PUBLISH_FAILED_RETRY` — broker/transport failure during publish; Layer 1 must **not** `ACK` (triggers safe redelivery).
     - `SERIALIZATION_FAILED` — unexpected JSON encoding failure; logged loudly without publishing corrupt bytes.
2. **Swappable `ResultSender` Interface (Clean Backend Handoff):**
   - Production: **`RabbitMQResultSender`** (`src/sender/`, owned/integrated with Backend team's RabbitMQ topology, persistent delivery + publisher confirms).
   - Local Dev: **`LocalFileResultSender`** (`src/sender/`, writes formatted JSON results to a local output directory/file when running without RabbitMQ).
   - Unit Tests: **`MockResultSender`** (`tests/mocks/`, captures payloads in memory).
   - Switched purely via `.env` (`RESULT_SENDER_MODE=rabbitmq` or `local_file`).
3. **Publish-Before-ACK Guarantee:**
   - Layer 12 must receive broker publisher confirmation (or local file flush) and return `ResponseSignal.PUBLISHED_ACK` **before** Layer 1 calls `basic_ack(delivery_tag)` on `vlm.jobs`—ensuring zero result loss on worker or broker crash.

---

## 3. Data Models & Enums

### A. `ResponseType` (`Enum`)

| Member | Value | Meaning |
| :--- | :---: | :--- |
| `OK` | `"ok"` | Valid completed enrichment with `description`, `segments[]`, `chunks[]`, and `metadata`. |
| `DOMAIN_ERROR` | `"domain_error"` | Permanent error (bad schema with `event_id`, missing/corrupt clip, empty output). |
| `INFRA_ERROR` | `"infra_error"` | Terminal GPU/inference unavailability after all retry attempts were exhausted. |

### B. `ResponseSignal` (`Enum`)

| Member | Value | Engine / Layer 1 Action |
| :--- | :---: | :--- |
| `PUBLISHED_ACK` | `"published_ack"` | Publish confirmed → Layer 1 executes `basic_ack(delivery_tag)`. |
| `PUBLISH_FAILED_RETRY` | `"publish_failed_retry"` | Transient broker publish error → do **not** `ACK`; `NACK(requeue=True)`. |
| `SERIALIZATION_FAILED` | `"serialization_failed"` | Internal serialization failure → log `ERROR` loudly; never emit corrupt bytes. |

### C. `SendReceipt` (Returned to Engine / Layer 1)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `event_id` | `string` | Yes | Event identifier of the dispatched result. |
| `response_type` | `ResponseType` | Yes | Classified JSON response type (`OK`, `DOMAIN_ERROR`, `INFRA_ERROR`). |
| `signal` | `ResponseSignal` | Yes | Delivery signal (`PUBLISHED_ACK`, `PUBLISH_FAILED_RETRY`, `SERIALIZATION_FAILED`). |
| `payload_bytes` | `int` | Yes | Size of the serialized UTF-8 JSON payload in bytes. |
| `destination` | `string` | Yes | Target queue name (e.g., `"vlm.results"`) or local file path. |
| `error_detail` | `string \| null` | No | Populated only if `signal != PUBLISHED_ACK`. |

### D. `SenderConfig` (sub-section of `WorkerConfig` from `.env`)

| Field | Type | Default (`.env`) | Description |
| :--- | :--- | :---: | :--- |
| `sender_mode` | `SenderMode` (`Enum`) | `RABBITMQ` | `RABBITMQ` or `LOCAL_FILE` (`RESULT_SENDER_MODE`). |
| `results_queue` | `string` | `vlm.results` | Target RabbitMQ queue name (`VLM_RESULTS_QUEUE`). |
| `local_output_dir` | `Path` | `./outputs/results` | Directory where `LocalFileResultSender` writes JSON files (`LOCAL_RESULTS_DIR`). |
| `publish_timeout_s` | `int` | `15` | Max seconds to wait for RabbitMQ publisher confirm (`PUBLISH_TIMEOUT_S`). |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class ResponseType {
        <<enumeration>>
        OK = "ok"
        DOMAIN_ERROR = "domain_error"
        INFRA_ERROR = "infra_error"
    }

    class ResponseSignal {
        <<enumeration>>
        PUBLISHED_ACK = "published_ack"
        PUBLISH_FAILED_RETRY = "publish_failed_retry"
        SERIALIZATION_FAILED = "serialization_failed"
    }

    class SenderMode {
        <<enumeration>>
        RABBITMQ
        LOCAL_FILE
    }

    class SenderConfig {
        <<dataclass, frozen>>
        +SenderMode sender_mode
        +string results_queue
        +Path local_output_dir
        +int publish_timeout_s
    }

    class SendReceipt {
        <<dataclass, frozen>>
        +string event_id
        +ResponseType response_type
        +ResponseSignal signal
        +int payload_bytes
        +string destination
        +string? error_detail
    }

    class ResultSenderFactory {
        <<Factory>>
        +create(config: SenderConfig, mq_channel: Any?) ResultSender
    }

    class ResultSender {
        <<interface>>
        +send(output: VLMOutput, response_type: ResponseType, correlation_id: string?) async SendReceipt
        +close() async void
    }

    class RabbitMQResultSender {
        <<Backend / Prod - src/sender/>>
        -SenderConfig config
        -AbstractChannel channel
        +send(output: VLMOutput, response_type: ResponseType, correlation_id: string?) async SendReceipt
        +close() async void
        -serialize_json(output: VLMOutput, response_type: ResponseType) bytes
    }

    class LocalFileResultSender {
        <<Local Dev - src/sender/>>
        -SenderConfig config
        +send(output: VLMOutput, response_type: ResponseType, correlation_id: string?) async SendReceipt
        +close() async void
    }

    class MockResultSender {
        <<Test Double - tests/mocks/>>
        +list~SendReceipt~ receipts
        +list~bytes~ sent_payloads
        +send(output: VLMOutput, response_type: ResponseType, correlation_id: string?) async SendReceipt
        +close() async void
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        -ResultSender result_sender
        +handle(msg: RawMessage) async EngineDisposition
    }

    VLMWorkerEngine --> ResultSender : calls send(validated_output, response_type)
    ResultSenderFactory ..> SenderConfig : reads at startup
    ResultSenderFactory ..> SenderMode : switches on
    ResultSenderFactory ..> RabbitMQResultSender : creates
    ResultSenderFactory ..> LocalFileResultSender : creates
    ResultSender <|.. RabbitMQResultSender
    ResultSender <|.. LocalFileResultSender
    ResultSender <|.. MockResultSender
    ResultSender ..> SendReceipt : returns
    SendReceipt --> ResponseType
    SendReceipt --> ResponseSignal
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant ENG as VLMWorkerEngine
    participant L12 as RabbitMQResultSender (Layer 12)
    participant RMQ as RabbitMQ (vlm.results)
    participant L1 as Layer 1 (EventQueueReceiver)

    ENG->>L12: send(validated_vlm_output, ResponseType.OK, correlation_id)
    L12->>L12: serialize VLMOutput + ResponseType to UTF-8 JSON bytes

    alt Serialization error
        L12-->>ENG: SendReceipt(signal=ResponseSignal.SERIALIZATION_FAILED)
        Note over ENG: Logged loudly - nothing corrupt published
    else JSON bytes ready
        L12->>RMQ: basic_publish(vlm.results, persistent=True, content_type=application/json)
        RMQ-->>L12: publisher confirm (or timeout/error)

        alt Publish confirmed
            L12-->>ENG: SendReceipt(signal=ResponseSignal.PUBLISHED_ACK, payload_bytes)
            ENG-->>L1: ACK original vlm.jobs delivery_tag
        else Broker publish failed / timed out
            L12-->>ENG: SendReceipt(signal=ResponseSignal.PUBLISH_FAILED_RETRY)
            ENG-->>L1: NACK(requeue=True) - do NOT ACK until result is safely published
        end
    end
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> Serializing : send(vlm_output, response_type) called

    Serializing --> Publishing : UTF-8 JSON bytes ready
    Serializing --> SerializationFailed : unexpected encoding error

    Publishing --> AwaitingConfirm : persistent message written to broker or local file
    AwaitingConfirm --> Confirmed : broker publisher confirm or file flush succeeded
    AwaitingConfirm --> PublishFailed : broker timeout or connection drop

    Confirmed --> [*] : return SendReceipt(ResponseSignal.PUBLISHED_ACK)
    PublishFailed --> [*] : return SendReceipt(ResponseSignal.PUBLISH_FAILED_RETRY)
    SerializationFailed --> [*] : return SendReceipt(ResponseSignal.SERIALIZATION_FAILED)
```

---

## 7. Layer 12 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L12-TC-01`** | `VLMOutput(status="ok")` sent via `RabbitMQResultSender` | Publishes persistent UTF-8 JSON with `ResponseType.OK` & `correlation_id`; awaits confirm; returns `ResponseSignal.PUBLISHED_ACK`. |
| **`L12-TC-02`** | `VLMOutput(status="error")` from domain failure | Publishes with `ResponseType.DOMAIN_ERROR`; returns `ResponseSignal.PUBLISHED_ACK`. |
| **`L12-TC-03`** | Terminal `VLMOutput(status="error")` after retries exhausted | Publishes with `ResponseType.INFRA_ERROR`; returns `ResponseSignal.PUBLISHED_ACK`. |
| **`L12-TC-04`** | RabbitMQ broker disconnects during `basic_publish` | Returns `ResponseSignal.PUBLISH_FAILED_RETRY`; Layer 1 does **not** `ACK` the job. |
| **`L12-TC-05`** | `RESULT_SENDER_MODE=local_file` (`LocalFileResultSender`) | Writes formatted `<event_id>.json` into `LOCAL_RESULTS_DIR` and returns `ResponseSignal.PUBLISHED_ACK`. |
| **`L12-TC-06`** | `MockResultSender` (in `tests/mocks/`) used in Engine unit test | Captures `SendReceipt` and raw JSON bytes with zero I/O. |
