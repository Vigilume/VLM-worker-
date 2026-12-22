# Backend Integration — running the VLM Worker as a process of the platform

This document is for the **Backend team**. It explains how the Backend talks to the VLM Worker, which RabbitMQ
objects it must create, how to publish jobs and consume results, and how to deploy and operate the worker as a
long-running process (systemd, Docker, Kubernetes).

The message fields are defined in [`VLM_CONTRACT.md`](./VLM_CONTRACT.md); the internals in
[`ARCHITECTURE.md`](./ARCHITECTURE.md). To run the worker alone on a GPU (no Backend), see
[`RUNPOD_GUIDE.md`](./RUNPOD_GUIDE.md).

---

## 1. The picture

```text
 ┌────────────── Backend (ASP.NET / any language) ───────────────┐
 │ 1. save clip to shared storage  ──►  /shared/evidence/...     │
 │ 2. INSERT event (status=PENDING)                              │
 │ 3. publish job  ───────────────────────────┐                  │
 │                                            ▼                  │
 │                                   RabbitMQ  vlm.jobs (quorum) │──dead-letter──► vlm.jobs.dlq
 │                                            │                  │
 │ 6. consume result ◄── vlm.results ◄────────┼──────────┐       │
 │ 7. UPSERT by event_id, ack                 │          │       │
 └────────────────────────────────────────────┼──────────┼───────┘
                                              ▼          │
                  ┌──────── VLM Worker process (CPU) ────┴───────────────────┐
                  │ 4. consume (prefetch=1) → validate → read clip (read-only) │
                  │    → 3 s chunks → Pass 1 / merge / Pass 2 → validate       │
                  │ 5. publish result (confirmed) → THEN ack the job           │
                  └───────────────┬──────────────────────────────────────────┘
                                  │ HTTP (OpenAI API)
                  ┌───────────────▼──────────────┐
                  │ vLLM server (GPU, Layer 7)   │   optional: Gemini for Pass 2
                  └──────────────────────────────┘
```

Who does what:

| Responsibility | Backend | VLM Worker |
| :--- | :---: | :---: |
| Declare queues, exchange, dead-letter queue | ✅ | ❌ only *checks* they exist (passive declare) |
| Store clips/frames in shared storage | ✅ (write) | ✅ (read-only) |
| Publish jobs to `vlm.jobs` | ✅ | |
| Validate jobs, run the VLM pipeline | | ✅ |
| Publish exactly one result per handled job to `vlm.results` | | ✅ |
| Save results, show them in the UI, decide about re-runs | ✅ | |
| Run and restart the worker process and the vLLM server | ✅ (ops) | |

---

## 2. RabbitMQ topology (the Backend creates it)

The worker **never creates** queues. At startup it checks `vlm.jobs` and `vlm.results` with a *passive* declare;
if either is missing it logs `worker failed to start` and exits with **code 2**.

| Object | Type | Arguments | Purpose |
| :--- | :--- | :--- | :--- |
| `vlm.dlx` | exchange, `direct`, durable | — | dead-letter exchange |
| `vlm.jobs.dlq` | queue, durable, quorum | — | poison jobs (invalid JSON, missing `event_id`) and jobs that hit the delivery limit |
| `vlm.jobs` | queue, durable, **quorum** | `x-delivery-limit=3`, `x-dead-letter-exchange=vlm.dlx`, `x-dead-letter-routing-key=vlm.jobs.dlq` | jobs **to** the worker |
| `vlm.results` | queue, durable, quorum | — | results **from** the worker |
| binding | `vlm.dlx` → `vlm.jobs.dlq` | routing key `vlm.jobs.dlq` | |

Why these settings:

- **Quorum queue**: replicated, and sets the `x-delivery-count` header on redeliveries. The worker uses that
  header to know its last attempt (see §6).
- **`x-delivery-limit=3`** = the worker's `MAX_DELIVERY_ATTEMPTS=3`. The worker already gives up by itself on the
  3rd attempt (it sends an `infra_error` result and acks). The broker limit is a safety net, for example if the
  worker process crashes every time on the same job.
- **Dead-letter exchange**: when the worker *rejects* a poison message, RabbitMQ moves it to `vlm.jobs.dlq`
  instead of dropping it. **Monitor this queue** (§9).

Results are published to the **default exchange** with routing key `vlm.results` (the queue name).

### Create it with `rabbitmqadmin`

```bash
rabbitmqadmin declare exchange name=vlm.dlx type=direct durable=true
rabbitmqadmin declare queue name=vlm.jobs.dlq durable=true arguments='{"x-queue-type":"quorum"}'
rabbitmqadmin declare binding source=vlm.dlx destination=vlm.jobs.dlq routing_key=vlm.jobs.dlq
rabbitmqadmin declare queue name=vlm.jobs durable=true \
  arguments='{"x-queue-type":"quorum","x-delivery-limit":3,"x-dead-letter-exchange":"vlm.dlx","x-dead-letter-routing-key":"vlm.jobs.dlq"}'
rabbitmqadmin declare queue name=vlm.results durable=true arguments='{"x-queue-type":"quorum"}'
```

### Or in C# at Backend startup (RabbitMQ.Client 7.x)

```csharp
using RabbitMQ.Client;

public static async Task DeclareVlmTopologyAsync(IChannel ch)
{
    await ch.ExchangeDeclareAsync("vlm.dlx", ExchangeType.Direct, durable: true);

    var quorum = new Dictionary<string, object?> { ["x-queue-type"] = "quorum" };
    await ch.QueueDeclareAsync("vlm.jobs.dlq", durable: true, exclusive: false, autoDelete: false, arguments: quorum);
    await ch.QueueBindAsync("vlm.jobs.dlq", "vlm.dlx", "vlm.jobs.dlq");

    await ch.QueueDeclareAsync("vlm.jobs", durable: true, exclusive: false, autoDelete: false,
        arguments: new Dictionary<string, object?>
        {
            ["x-queue-type"] = "quorum",
            ["x-delivery-limit"] = 3,
            ["x-dead-letter-exchange"] = "vlm.dlx",
            ["x-dead-letter-routing-key"] = "vlm.jobs.dlq",
        });

    await ch.QueueDeclareAsync("vlm.results", durable: true, exclusive: false, autoDelete: false, arguments: quorum);
}
```

> Queue arguments cannot be changed after a queue exists. If an old `vlm.jobs` was created with different
> arguments, delete it (when empty) and declare it again, or the declare call fails with `PRECONDITION_FAILED`.

### RabbitMQ user for the worker

Give the worker its own user with only what it needs:

```bash
rabbitmqctl add_user vlm-worker '<strong-password>'
rabbitmqctl set_permissions -p / vlm-worker '^vlm\.(jobs|results)$' '^amq\.default$' '^vlm\.jobs$'
#                                            configure               write              read
```

---

## 3. Shared storage

- The worker reads media from **`SHARED_STORAGE_ROOT`** (for example `/shared/evidence`). Mount the same storage
  into the worker **read-only** (NFS, SMB, a Docker volume, a Kubernetes PVC ...).
- `clip_path` / `frame_paths` in a job are **relative to that root**, for example
  `zone-lobby-01/2026/12/17/evt-1043.mp4`. Absolute paths are accepted only if they are inside the root.
  `..` and symlinks that leave the root are refused (`domain_error`).
- **Write the file completely before publishing the job.** Write to a temporary name and rename it
  (`evt-1043.mp4.tmp` → `evt-1043.mp4`); a half-written file gives `Corrupt video clip` or a wrong duration.
- Formats: video `.mp4 .avi .mkv .mov` (any codec FFmpeg can decode; H.264 recommended), images
  `.jpg .jpeg .png`. Maximum file size `MAX_FILE_SIZE_MB` (default 2048).
- Keep files until the result has arrived. The worker never deletes or changes media.

---

## 4. Publishing a job

### Message body (UTF-8 JSON)

```json
{
  "event_id": "evt-1043",
  "event_type": "fight",
  "is_fight": true,
  "is_fall": false,
  "is_abandoned_object": false,
  "clip_path": "zone-lobby-01/2026/12/17/evt-1043.mp4",
  "frame_paths": [],
  "zone_id": "zone-lobby-01",
  "max_frames": null
}
```

Validation is **strict**: booleans must be JSON `true`/`false` (at most one of `is_fight`, `is_fall`,
`is_abandoned_object` can be `true`), `event_type` must be one of
`fight | fall | abandoned_object | normal_scene`, fight/fall/abandoned_object need a `clip_path`, and `normal_scene` needs a `clip_path` **or**
`frame_paths`. Extra fields are ignored. Full rules: [`VLM_CONTRACT.md`](./VLM_CONTRACT.md) §1.

### Message properties

| Property | Value | Why |
| :--- | :--- | :--- |
| exchange / routing key | `""` (default) / `vlm.jobs` | |
| `delivery_mode` | `2` (persistent) | survives a broker restart |
| `content_type` | `application/json` | |
| `message_id` | the `event_id` | easier tracing |
| `correlation_id` | anything you want back, e.g. the `event_id` or a request id | the worker copies it into the result message |
| publisher confirms | **on** | only mark the event *queued* after the broker confirms |

### C# example

```csharp
using System.Text.Json;
using RabbitMQ.Client;

public sealed record VlmJob(
    string EventId, string EventType, bool IsFight, bool IsFall, bool IsAbandonedObject,
    string? ClipPath, IReadOnlyList<string>? FramePaths, string? ZoneId, int? MaxFrames);

static readonly JsonSerializerOptions SnakeCase = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

public static async Task PublishJobAsync(IChannel ch, VlmJob job)
{
    byte[] body = JsonSerializer.SerializeToUtf8Bytes(job, SnakeCase);
    var props = new BasicProperties
    {
        Persistent = true,
        ContentType = "application/json",
        MessageId = job.EventId,
        CorrelationId = job.EventId,
    };
    // channel created with: new CreateChannelOptions(publisherConfirmationsEnabled: true,
    //                                                 publisherConfirmationTrackingEnabled: true)
    // -> this await completes when the broker confirmed the message, and throws if it was rejected.
    await ch.BasicPublishAsync(exchange: "", routingKey: "vlm.jobs", mandatory: true, basicProperties: props, body: body);
}
```

### Python example (pika)

```python
import json, pika

conn = pika.BlockingConnection(pika.URLParameters("amqp://backend:***@rabbitmq:5672/"))
ch = conn.channel()
ch.confirm_delivery()
job = {"event_id": "evt-1043", "event_type": "fall", "is_fight": False, "is_fall": True,
       "is_abandoned_object": False, "clip_path": "zone-corridor-02/evt-1043.mp4", "zone_id": "zone-corridor-02"}
ch.basic_publish(exchange="", routing_key="vlm.jobs", body=json.dumps(job).encode("utf-8"), mandatory=True,
                 properties=pika.BasicProperties(delivery_mode=2, content_type="application/json",
                                                 message_id=job["event_id"], correlation_id=job["event_id"]))
```

---

## 5. Consuming results

### Message

- Queue `vlm.results`, persistent, `content_type=application/json`.
- `message_id` = `event_id`; `correlation_id` = the value you sent with the job.
- Headers: `response_type` (`ok | domain_error | infra_error`) and `event_id`, so you can route without parsing.
- Body: `VLMOutput` ([`VLM_CONTRACT.md`](./VLM_CONTRACT.md) §2). Example with `status=ok`:

```json
{
  "event_id": "evt-1043", "event_type": "fight", "zone_id": "zone-lobby-01",
  "is_fight": true, "is_fall": false, "is_abandoned_object": false, "status": "ok", "response_type": "ok",
  "description": "[0.0s - 6.0s] Two men argue and one shoves the other.\n[6.0s - 9.0s] A guard separates them.",
  "segments": [ { "group_index": 0, "event_type": "fight", "start_s": 0.0, "end_s": 6.0, "chunk_count": 2,
                  "summary_text": "Two men argue and one shoves the other.", "was_summarized_by_llm": true },
                { "group_index": 1, "event_type": "fight", "start_s": 6.0, "end_s": 9.0, "chunk_count": 1,
                  "summary_text": "A guard separates them.", "was_summarized_by_llm": false } ],
  "chunks": [ { "chunk_index": 0, "group_index": 0, "event_type": "fight", "start_s": 0.0, "end_s": 3.0, "description": "..." },
              { "chunk_index": 1, "group_index": 0, "event_type": "fight", "start_s": 3.0, "end_s": 6.0, "description": "..." },
              { "chunk_index": 2, "group_index": 1, "event_type": "fight", "start_s": 6.0, "end_s": 9.0, "description": "..." } ],
  "model_version": "qwen3.5-27b+gemini-2.5-flash:v1",
  "error": null,
  "metadata": { "vision_provider": "VLLM", "vision_model": "Qwen/Qwen3.5-27B", "summary_provider": "GEMINI",
                "summary_model": "gemini-2.5-flash", "prompt_version": "v1", "clip_duration_s": 9.0,
                "total_chunks": 3, "merged_groups": 2, "merge_threshold": 0.65, "total_prompt_tokens": 34200,
                "total_completion_tokens": 680, "total_latency_ms": 14100.5, "total_estimated_cost_usd": 0.00042,
                "processed_at_utc": "2026-12-17T20:24:48Z" }
}
```

### What to do for each `response_type`

| `response_type` | `status` | Meaning | Backend action |
| :--- | :--- | :--- | :--- |
| `ok` | `ok` | description ready | save `description`, `segments`, `chunks`, `metadata`; mark the event **DONE** |
| `domain_error` | `error` | the job itself is bad: missing/corrupt file, path outside storage, contract violation, model name/key wrong (HTTP 4xx) | mark **FAILED**, show `error`; **do not retry automatically** (same input = same error) |
| `infra_error` | `error` | the GPU server failed on all 3 attempts | mark **FAILED_RETRYABLE**; you may publish the same job again later (same `event_id`) when the GPU is healthy |

On error results `is_fight`/`is_fall`/`is_abandoned_object` are always `false`, `segments`/`chunks` are `[]` and `description` is `null`.
Keep the upstream Perception flags from your own event row; do not overwrite them with these.

### Idempotency (important)

Delivery is **at least once**. In rare cases (the worker published the result, then lost its connection before
acking the job) the job is redelivered and you get **two results for the same `event_id`**. Therefore:

1. Use `event_id` as the **primary key** of the results table and **upsert**.
2. Do not let a later error replace an existing `ok` result.
3. Ack the result message **after** your database transaction has committed.

```sql
CREATE TABLE vlm_results (
    event_id        TEXT PRIMARY KEY,
    status          TEXT NOT NULL,            -- ok | error
    response_type   TEXT NOT NULL,            -- ok | domain_error | infra_error
    description     TEXT,
    segments        JSONB NOT NULL,
    chunks          JSONB NOT NULL,
    model_version   TEXT NOT NULL,
    error           TEXT,
    metadata        JSONB NOT NULL,
    processed_at    TIMESTAMPTZ NOT NULL,
    received_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

INSERT INTO vlm_results AS r (event_id, status, response_type, description, segments, chunks,
                              model_version, error, metadata, processed_at)
VALUES (@event_id, @status, @response_type, @description, @segments, @chunks,
        @model_version, @error, @metadata, @processed_at)
ON CONFLICT (event_id) DO UPDATE SET
    status = EXCLUDED.status, response_type = EXCLUDED.response_type, description = EXCLUDED.description,
    segments = EXCLUDED.segments, chunks = EXCLUDED.chunks, model_version = EXCLUDED.model_version,
    error = EXCLUDED.error, metadata = EXCLUDED.metadata, processed_at = EXCLUDED.processed_at,
    received_at = now()
WHERE r.status <> 'ok' OR EXCLUDED.status = 'ok';     -- never replace ok with error
```

(PostgreSQL syntax; SQL Server: use `MERGE`.)

### C# consumer (hosted service sketch)

```csharp
using System.Text;
using System.Text.Json;
using RabbitMQ.Client;
using RabbitMQ.Client.Events;

public sealed class VlmResultConsumer(IConnection connection, IVlmResultStore store, ILogger<VlmResultConsumer> log)
    : BackgroundService
{
    static readonly JsonSerializerOptions SnakeCase = new() { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower };

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var ch = await connection.CreateChannelAsync(cancellationToken: stoppingToken);
        await ch.BasicQosAsync(prefetchSize: 0, prefetchCount: 20, global: false, cancellationToken: stoppingToken);

        var consumer = new AsyncEventingBasicConsumer(ch);
        consumer.ReceivedAsync += async (_, ea) =>
        {
            try
            {
                var result = JsonSerializer.Deserialize<VlmOutput>(ea.Body.Span, SnakeCase)
                             ?? throw new JsonException("empty body");
                await store.UpsertAsync(result, stoppingToken);           // idempotent by event_id
                await ch.BasicAckAsync(ea.DeliveryTag, multiple: false);
            }
            catch (JsonException ex)
            {
                log.LogError(ex, "Unreadable VLM result {MessageId}", ea.BasicProperties.MessageId);
                await ch.BasicRejectAsync(ea.DeliveryTag, requeue: false);   // do not loop on a bad message
            }
            catch (Exception ex)
            {
                log.LogWarning(ex, "DB unavailable, requeue result {MessageId}", ea.BasicProperties.MessageId);
                await ch.BasicNackAsync(ea.DeliveryTag, multiple: false, requeue: true);
            }
        };
        await ch.BasicConsumeAsync("vlm.results", autoAck: false, consumer: consumer, cancellationToken: stoppingToken);
        await Task.Delay(Timeout.Infinite, stoppingToken);
    }
}
```

`VlmOutput` is a C# record that mirrors the JSON in §5 (`EventId`, `EventType`, `ZoneId`, `IsFight`, `IsFall`,
`Status`, `ResponseType`, `Description`, `Segments`, `Chunks`, `ModelVersion`, `Error`, `Metadata`).
With `JsonNamingPolicy.SnakeCaseLower` (.NET 8+) the property names map automatically.

### When no result arrives

The worker processes **one job at a time** (`prefetch=1`), so a job may wait in `vlm.jobs` behind others.
Do not time out jobs on a fixed short timer. Instead watch the queue depth (§9), and only alert when a job is
older than *(jobs ahead × typical job time) + margin*. The `metadata.total_latency_ms` of past results gives
the typical job time.

---

## 6. What the worker does in each situation

| Situation | Worker action on `vlm.jobs` | Result sent? |
| :--- | :--- | :--- |
| Valid job, pipeline succeeded | publish result (confirmed) → **ack** | `ok` |
| Missing/corrupt media, bad path, contract violation, provider 4xx | publish result → **ack** | `domain_error` |
| GPU timeout / 5xx / connection refused, attempts 1–2 | **pause consuming**, nack + requeue, poll vLLM `/health` every `HEALTH_POLL_INTERVAL_S`, resume when healthy | no |
| Same, on attempt 3 (`x-delivery-count ≥ MAX_DELIVERY_ATTEMPTS-1`) | publish result → **ack** | `infra_error` |
| Body is not JSON / has no `event_id` (poison) | **reject** without requeue → `vlm.jobs.dlq` | no (nothing to correlate) |
| Result could not be published (broker down, confirm timeout) | nack + requeue, the job runs again later | later |
| Unexpected internal bug | publish result → **ack** (no endless loop) | `domain_error` "Internal worker error: ..." |
| SIGTERM / Ctrl+C during a job | finish the current job, publish, ack, then stop consuming and exit 0 | yes, for the current job |

The result is always published and confirmed **before** the job is acked, so a crash can cause a duplicate
result, never a lost one.

---

## 7. Configuration for production

Copy [`.env.example`](../.env.example) and change at least:

```ini
LOG_FORMAT=json                      # one JSON object per line, for log collectors
QUEUE_MODE=rabbitmq
RESULT_SENDER_MODE=rabbitmq
RABBITMQ_URL=amqp://vlm-worker:<password>@rabbitmq:5672/
VLM_JOBS_QUEUE=vlm.jobs
VLM_RESULTS_QUEUE=vlm.results
MAX_DELIVERY_ATTEMPTS=3              # = x-delivery-limit of vlm.jobs
STARTUP_HEALTH_TIMEOUT_S=0           # 0 = wait for the GPU as long as needed at startup
SHARED_STORAGE_ROOT=/shared/evidence # read-only mount

VISION_PROVIDER_TYPE=VLLM
VISION_MODEL_NAME=Qwen/Qwen3.5-27B   # = the model the vLLM server serves
VLLM_BASE_URL=http://vllm:8000
VLLM_API_KEY=<same secret as the vLLM server>
ENABLE_THINKING=true                 # reasoning model; server: VLLM_REASONING_PARSER=qwen3

# optional: Pass 2 with Gemini
SUMMARY_PROVIDER_TYPE=GEMINI
SUMMARY_MODEL_NAME=gemini-2.5-flash
GEMINI_API_KEY=<key>

INPUT_PRICE_PER_1M_TOKENS=...        # only for the cost field in metadata
OUTPUT_PRICE_PER_1M_TOKENS=...
```

Rules:

- Real environment variables **override** `.env`, so secrets can come from your secret store
  (`RABBITMQ_URL`, `VLLM_API_KEY`, `GEMINI_API_KEY`).
- An invalid value stops the worker at startup with exit code 2 and a message that lists **every** bad variable.
- Keep `MAX_FRAMES_PER_CHUNK` ≤ the server's `VLLM_MAX_IMAGES`.
- Keep `BERTSCORE_DEVICE=cpu` (default). The BERTScore model (`roberta-large`, ≈1.4 GB) is loaded once at
  startup; bake it into the image or put `HF_HOME` on a persistent volume so restarts do not download it again.

---

## 8. Running it as a process

The worker is a **long-running daemon**: `python -m src.main --env-file <file>`. It needs about 2–3 GB RAM
(mostly BERTScore) and 1–2 CPU cores. It needs no GPU; the GPU belongs to the vLLM server.

**Exit codes**

| Code | Meaning | Restart? |
| :--- | :--- | :--- |
| `0` | clean stop (SIGTERM / SIGINT handled) | only if it was not you who stopped it |
| `1` | unexpected crash | yes, after a few seconds |
| `2` | configuration error, or startup check failed (queue missing, `STARTUP_HEALTH_TIMEOUT_S` expired) | yes, but **slowly** (e.g. every 30–60 s) and alert, a human must fix something |

**Graceful stop:** on SIGTERM the worker finishes the job in progress (this can take as long as one clip:
seconds to several minutes), publishes its result, acks, and exits. Give it a stop timeout longer than your
longest job (e.g. 15 minutes), otherwise the job is killed and simply redelivered (no data loss, only repeated work).

**Start order:** RabbitMQ topology → vLLM server → worker. The worker waits for vLLM `/health` by itself, so
starting it early is harmless.

### Option A — systemd (bare-metal / VM with the GPU)

`/etc/systemd/system/vlm-vllm.service`

```ini
[Unit]
Description=Vigilume vLLM GPU server (Layer 7)
After=network-online.target
Wants=network-online.target

[Service]
User=vigilume
WorkingDirectory=/opt/vlm-worker
Environment=HF_HOME=/var/lib/vigilume/hf
ExecStart=/bin/bash -lc 'source /opt/venv-vllm/bin/activate && exec bash scripts/start_vllm_server.sh /etc/vigilume/vlm.env'
Restart=on-failure
RestartSec=10
TimeoutStartSec=1800

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/vlm-worker.service`

```ini
[Unit]
Description=Vigilume VLM Worker
After=network-online.target vlm-vllm.service
Wants=vlm-vllm.service

[Service]
User=vigilume
WorkingDirectory=/opt/vlm-worker
Environment=HF_HOME=/var/lib/vigilume/hf
EnvironmentFile=/etc/vigilume/vlm-secrets.env
ExecStart=/opt/venv-worker/bin/python -m src.main --env-file /etc/vigilume/vlm.env
Restart=always
RestartSec=30
KillSignal=SIGTERM
TimeoutStopSec=900

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now vlm-vllm vlm-worker
journalctl -u vlm-worker -f            # follow logs
```

### Option B — Docker / Docker Compose

The repo contains a CPU-only [`Dockerfile`](../Dockerfile) for the worker and
[`docker-compose.vllm.yml`](../docker-compose.vllm.yml) for the GPU server.

```bash
docker build -t vigilume/vlm-worker:1.0 --build-arg PRELOAD_BERTSCORE=true .
```

Example stack (`docker-compose.yml` on the Backend side):

```yaml
services:
  vllm:
    extends: { file: ./vlm-worker/docker-compose.vllm.yml, service: vllm }

  vlm-worker:
    image: vigilume/vlm-worker:1.0
    depends_on: [vllm]
    env_file: ./vlm.env                 # QUEUE_MODE=rabbitmq, VLLM_BASE_URL=http://vllm:8000, ...
    volumes:
      - ./vlm.env:/app/.env:ro
      - /shared/evidence:/shared/evidence:ro
      - hf-cache:/models/hf             # only needed if the image was built without PRELOAD_BERTSCORE
    restart: unless-stopped
    stop_grace_period: 15m              # let the current job finish on `docker stop`

volumes:
  hf-cache:
```

### Option C — Kubernetes (outline)

- **vLLM:** a `Deployment` with `nvidia.com/gpu: 1`, a readiness probe on `GET /health`, a `Service` on port 8000,
  and a PVC for the model cache.
- **Worker:** a `Deployment` (no GPU) with `terminationGracePeriodSeconds: 900`, the evidence PVC mounted
  read-only at `SHARED_STORAGE_ROOT`, settings from a `ConfigMap`, and keys from a `Secret`. There is no HTTP port.
  For liveness, use the process itself (Kubernetes restarts it when it exits).

### Windows hosts

If the Backend runs on Windows, run the worker in **Docker Desktop / WSL2** or on a Linux VM. The Python code also
runs natively on Windows (it is tested there), but the vLLM GPU server needs Linux.

---

## 9. Scaling and monitoring

**Scaling**

- One worker handles **one job at a time**. To process more jobs in parallel, run **more worker processes** on
  the same `vlm.jobs` queue (competing consumers). RabbitMQ spreads the jobs between them.
- Several workers can share one vLLM server. vLLM batches concurrent requests; raise `VLLM_MAX_NUM_SEQS` to about
  the number of workers if the GPU has memory for it. When the GPU is saturated, add another vLLM server with its
  own workers.
- With several workers, results can arrive in a different order from the jobs. Always match by `event_id`.

**What to monitor**

| Signal | Where | Alert when |
| :--- | :--- | :--- |
| `vlm.jobs` ready messages | RabbitMQ management / Prometheus plugin | grows for a long time (workers too slow or stopped) |
| `vlm.jobs` consumers | same | 0 (no worker running) |
| `vlm.jobs.dlq` messages | same | > 0 (a Backend bug produced invalid messages) |
| results with `infra_error` | your DB | any (GPU problems) |
| results with `domain_error` | your DB | rising rate (storage/path problems, wrong model config) |
| worker exit code 2 | systemd / Docker / K8s events | any |

**Logs** (`LOG_FORMAT=json`): one JSON object per line with `ts`, `level`, `logger`, `msg` and extra fields such
as `event_id`, `chunks`, `latency_ms`, `prompt_tokens`, `cost_usd`. Useful messages:

| `msg` | Level | Meaning |
| :--- | :--- | :--- |
| `starting VLM worker`, `BERTScore preloaded`, `jobs queue verified`, `consuming started` | INFO | normal startup |
| `job started` / `job finished` | INFO | one per job, with totals |
| `inference provider not healthy; waiting` | WARNING | waiting for the GPU (startup or after a failure) |
| `transient inference error; pausing and requeueing` | WARNING | GPU hiccup, the job will be retried |
| `inference still failing on final attempt` | ERROR | an `infra_error` result was sent |
| `poison message rejected to DLQ` | ERROR | an invalid message went to `vlm.jobs.dlq` |
| `result publish failed` | ERROR | broker problem, the job will be redelivered |
| `worker failed to start` | ERROR | exit code 2 follows |

---

## 10. Testing the integration without a GPU

```bash
# 1. RabbitMQ (management UI on http://localhost:15672, guest/guest)
docker run -d --name rabbit -p 5672:5672 -p 15672:15672 rabbitmq:4-management
# 2. create the topology (§2)
# 3. fake vLLM server: answers /health and /v1/chat/completions with canned text
python scripts/run_fake_vllm.py --port 8000
# 4. worker in RabbitMQ mode
QUEUE_MODE=rabbitmq RESULT_SENDER_MODE=rabbitmq python -m src.main --env-file .env
# 5. publish a job from the Backend (§4) and watch vlm.results
```

The descriptions are fake, but every Backend path can be tested this way: `ok` results, `domain_error`
(publish a job with a missing clip), the DLQ (publish `{"broken"`), and `infra_error` (stop the fake server while a
job runs; the worker pauses and retries, and after 3 attempts sends `infra_error`).

---

## 11. Checklist for going live

```text
[ ] vlm.jobs (quorum, delivery-limit 3, DLX), vlm.jobs.dlq, vlm.results declared by the Backend
[ ] worker RabbitMQ user with limited permissions
[ ] evidence storage mounted read-only at SHARED_STORAGE_ROOT; files are complete before the job is published
[ ] jobs published persistent, with confirms, message_id = event_id
[ ] result consumer: upsert by event_id, never replace ok with error, ack after commit
[ ] domain_error -> no automatic retry; infra_error -> optional delayed retry
[ ] vLLM: /health readiness, model cache on a persistent volume
[ ] worker: LOG_FORMAT=json, stop timeout >= 15 min, restart on exit 1, slow restart and alert on exit 2
[ ] alerts: no consumers, DLQ > 0, infra_error results, growing vlm.jobs
```
