# Layer 1 (Local Dev & Mock) — Local JSON Receiver & Test Double

> **Status:** Refactored & Aligned with 12-Layer Architecture  
> **Purpose:** Lets you run and test the full **12-layer VLM Worker Engine** locally **without RabbitMQ** while the Backend team owns the production `AioPikaReceiverGateway` & `RabbitMQResultSender`.  
> **Package Targets:** `src/messaging/local_json_gateway.py` *(local dev)* · `tests/mocks/mock_queue_gateway.py` *(unit tests)*

---

## 1. Clean Separation: Local Dev Runner vs. Unit Test Mock

Following our clean `src/` vs. `tests/mocks/` convention and the split between **Layer 1 (Receive)** and **Layer 12 (Send)**:

| Component | Location | Paired With (Layer 12) | Used For |
| :--- | :--- | :--- | :--- |
| **`AioPikaReceiverGateway`** | `src/messaging/` | `RabbitMQResultSender` (`src/sender/`) | **Production** (`QUEUE_MODE=rabbitmq`, `RESULT_SENDER_MODE=rabbitmq`) — Backend team integrates. |
| **`LocalJsonQueueGateway`** | `src/messaging/` | `LocalFileResultSender` (`src/sender/`) | **Local Development** (`QUEUE_MODE=local_json`, `RESULT_SENDER_MODE=local_file`) — reads jobs from a local `.json` file and writes validated results to `./outputs/results/`. |
| **`MockQueueGateway`** | `tests/mocks/` | `MockResultSender` (`tests/mocks/`) | **Automated Unit Tests** — in-memory inbox, retry simulation (`delivery_count`), and assertion helpers (`acked_tags`, `nacked_tags`, `dlq`). |

---

## 2. How They Plug Into the Exact Same Engine

```mermaid
classDiagram
    class EventQueueReceiver {
        <<Layer 1 Facade>>
        -QueueReceiverGateway gateway
        -VLMWorkerEngine engine
        +run() async void
    }

    class QueueReceiverGateway {
        <<interface - src/messaging/>>
        +connect() async void
        +verify_jobs_queue() async void
        +start_consuming(callback) async void
        +pause_consuming() async void
        +resume_consuming() async void
        +ack(delivery_tag) async void
        +nack(delivery_tag, requeue) async void
        +reject(delivery_tag) async void
        +close() async void
    }

    class AioPikaReceiverGateway {
        <<Prod - src/messaging/>>
        Real RabbitMQ vlm.jobs
    }

    class LocalJsonQueueGateway {
        <<Local Dev - src/messaging/>>
        Reads LOCAL_JOBS_FILE (.json)
    }

    class MockQueueGateway {
        <<Unit Tests - tests/mocks/>>
        +push_job(job: dict or bytes) int
        +get_acked_tags() list~int~
        +get_nacked_tags() list~int~
        +get_dlq() list~RawMessage~
    }

    class VLMWorkerEngine {
        <<Orchestrator>>
        Runs Layers 2-11 then Layer 12 ResultSender
        +handle(msg: RawMessage) async EngineDisposition
    }

    EventQueueReceiver --> QueueReceiverGateway : depends only on interface
    EventQueueReceiver --> VLMWorkerEngine : dispatches RawMessage
    QueueReceiverGateway <|.. AioPikaReceiverGateway : QUEUE_MODE=rabbitmq
    QueueReceiverGateway <|.. LocalJsonQueueGateway : QUEUE_MODE=local_json
    QueueReceiverGateway <|.. MockQueueGateway : injected in pytest
```

---

## 3. Local Dev & Test Flow (Zero RabbitMQ Needed)

```mermaid
sequenceDiagram
    participant Main as main.py (or pytest)
    participant GW as LocalJsonQueueGateway / MockQueueGateway
    participant RCV as EventQueueReceiver (Layer 1)
    participant ENG as VLMWorkerEngine (Layers 2-11)
    participant L12 as LocalFileResultSender / MockResultSender (Layer 12)

    Main->>GW: load sample_jobs.json (or push_job in tests)
    Main->>RCV: run()
    RCV->>GW: start_consuming(on_raw_message)

    loop For each job in inbox (simulates prefetch=1)
        GW->>RCV: on_raw_message(RawMessage)
        RCV->>ENG: handle(RawMessage)
        ENG->>L12: send(validated_vlm_output, ResponseType)
        L12-->>ENG: SendReceipt(ResponseSignal.PUBLISHED_ACK)
        ENG-->>RCV: EngineDisposition.ACK
        RCV->>GW: ack(delivery_tag)
    end

    Note over Main,L12: Inspect ./outputs/results/<event_id>.json or Mock assertions
```

---

## 4. `MockQueueGateway` Helper Functions (`tests/mocks/`)

| Helper Method | Purpose |
| :--- | :--- |
| `push_job(job, message_id=None)` | Enqueues a `dict` (valid/invalid schema) or raw `bytes`/`str` (poison message test) into the in-memory inbox and returns its `delivery_tag`. |
| `push_jobs_from_json_file(path)` | Loads a JSON array of sample jobs from disk for batch test runs. |
| `ack(delivery_tag)` | Records `delivery_tag` in `acked_tags` and removes it from `inflight`. |
| `nack(delivery_tag, requeue=True)` | Simulates RabbitMQ Quorum Queue retry: increments `delivery_count` (`x-delivery-count`), assigns a new `delivery_tag`, and requeues at the front of `inbox`. |
| `reject(delivery_tag)` | Moves the message directly into `dlq` (simulating `vlm.jobs.dlq`). |
| `get_acked_tags()` / `get_nacked_tags()` / `get_dlq()` | Inspection helpers for unit test assertions. |

---

## 5. Switching Between Local Dev and Production via `.env`

| Mode | `QUEUE_MODE` | `RESULT_SENDER_MODE` | Effect |
| :--- | :---: | :---: | :--- |
| **Local Dev (No RabbitMQ)** | `local_json` | `local_file` | Reads jobs from `LOCAL_JOBS_FILE`, runs full Engine (Layers 2–11), writes validated JSON outputs to `LOCAL_RESULTS_DIR`. |
| **Production (Backend RabbitMQ)** | `rabbitmq` | `rabbitmq` | Consumes `vlm.jobs` via `AioPikaReceiverGateway` and publishes confirmed results to `vlm.results` via `RabbitMQResultSender`. |
| **Automated Unit Tests (`pytest`)** | *(injected)* | *(injected)* | Injects `MockQueueGateway`, `MockInferenceClient`, `MockSimilarityScorer`, and `MockResultSender` directly from `tests/mocks/`. |
