# Layer 6 — Inference Client Factory (Adapter / Anti-Corruption Layer)

> **Status:** Locked & Documented  
> **Plane:** Control Plane (Outbound Inference Boundary)  
> **Package Target:** `src/inference/` *(test doubles like `MockInferenceClient` live in `tests/mocks/`)*

---

## 1. Role & Strict Boundary

Layer 6 is the **Factory + Adapter Anti-Corruption Layer** that isolates **Layer 8 (Chunk Description)**, **Layer 10 (Group Summarization)**, and the **VLM Worker Engine** from provider-specific HTTP/SDK protocols. It supports both **multimodal vision requests** (Pass 1) and **text-only summarization requests** (Pass 2), plus token/cost logging and `/health` readiness checks.

| Owns (In Scope) | Does NOT Own (Out of Scope) |
| :--- | :--- |
| Instantiating `InferenceClient` adapter(s) once at startup via `InferenceClientFactory` (`VLLM`, `GEMINI`) | Building system/user prompt text (**Layer 5**) |
| Sending async HTTP calls to the GPU `vLLM` Server (`httpx.AsyncClient` connection pool) | Loading model weights into GPU VRAM (**Layer 7**) |
| Translating `frames_jpeg` + `PromptSpec` into provider payloads (Base64 Data URIs for `vLLM`; raw JPEG parts for `Gemini`) | Orchestrating the 36-chunk loop or BERTScore merging (**Layers 8–9**) |
| Supporting both `generate_vision()` (Pass 1) and `generate_text()` (Pass 2) | Parsing business verdicts or validating `VLMOutput` (**Layer 11**) |
| Capturing `thinking_text` (when `enable_thinking=true`), token usage, latency, and computing `estimated_cost_usd` from `.env` prices | RabbitMQ `ACK`/`NACK`/pause logic (**Layer 1**) |
| Mapping network/5xx/timeout/429 failures to `InferenceInfraError` | |

---

## 2. Locked Design Decisions

1. **`httpx.AsyncClient` for `VLLMHttpAdapter` (Primary Provider):**
   - Single pooled async HTTP client handling `POST /v1/chat/completions` and `GET /health` with explicit connect/read timeouts (`HTTP_TIMEOUT_S`) and optional bearer auth (`VLLM_API_KEY`).
   - Passes `enable_thinking` via `chat_template_kwargs` when enabled and `temperature = 0.0` for deterministic security logs.
2. **Three First-Class Providers & Independent Pass 1 / Pass 2 Routing via `.env`:**
   - **`VLLM` (`VLLMHttpAdapter`):** Primary production adapter talking to the separated GPU `vLLM` Server (Layer 7).
   - **`GEMINI` (`GeminiAdapter`):** Cloud provider (reads `GEMINI_API_KEY` from `.env`, sends JPEG bytes directly for vision or text for summarization).
   - **`MOCK` (`MockInferenceClient`):** Built-in GPU-free test double (lives in `tests/mocks/`).
   - **Independent Provider Selection:** `.env` supports separate settings for **Layer 8 (Vision)** (`VISION_PROVIDER_TYPE`, `VISION_MODEL_NAME`) and **Layer 10 (Summarization)** (`SUMMARY_PROVIDER_TYPE`, `SUMMARY_MODEL_NAME`, `SUMMARY_INPUT_PRICE_PER_1M_TOKENS`, `SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS`). When `SUMMARY_PROVIDER_TYPE` is unset or matches Layer 8's provider & model, the Engine **reuses the same `InferenceClient` instance**; when different (e.g., Layer 8 = `VLLM` + Layer 10 = `GEMINI`), `InferenceClientFactory` creates a second dedicated adapter for Layer 10.
3. **Structured `InferenceResponse` DTO (with Thinking & Cost):**
   - Every `generate_vision()` and `generate_text()` call returns a frozen `InferenceResponse` containing `raw_text`, optional `thinking_text` (when `enable_thinking=true`), `prompt_tokens`, `completion_tokens`, `latency_ms`, `finish_reason`, `model_name`, and `estimated_cost_usd`.
4. **Config-Driven Token Cost Logging (`CostEstimator`):**
   - Calculates per-request cost using `INPUT_PRICE_PER_1M_TOKENS` and `OUTPUT_PRICE_PER_1M_TOKENS` from `WorkerConfig.inference` (`.env`):
     $$\text{cost} = \frac{\text{prompt\_tokens}}{1{,}000{,}000} \times \text{input\_price} + \frac{\text{completion\_tokens}}{1{,}000{,}000} \times \text{output\_price}$$
   - Logged per request (and aggregated per event by the Engine) for transparent cost observability across `Gemini` and self-hosted `vLLM`.
5. **Two-Bucket Error Translation:**
   - Timeouts, connection errors, HTTP `5xx`, or HTTP `429` → **`InferenceInfraError`** (transient → triggers Layer 1 pause + retry).
   - HTTP `400`/`401`/`403` (bad request / invalid API key) → **`InferenceConfigError`** (non-retryable configuration error).

---

## 3. Data Models

### A. `InferenceConfig` (Instantiated for Vision / Pass 1 & Optionally Summary / Pass 2 from `.env`)

> `WorkerConfig` builds `vision_inference: InferenceConfig` (from `VISION_*` or default `PROVIDER_TYPE`/`MODEL_NAME`) and `summary_inference: InferenceConfig` (from `SUMMARY_*`, falling back to `vision_inference` when unset). `InferenceClientFactory.create_pair()` reuses a single `InferenceClient` when both match, or builds two separate adapters (e.g., `VLLM` + `GEMINI`).

| Field | Type | Default (`.env`) | Description |
| :--- | :--- | :---: | :--- |
| `provider_type` | `ProviderType` | `VLLM` | Active provider: `VLLM` or `GEMINI` (`VISION_PROVIDER_TYPE` / `SUMMARY_PROVIDER_TYPE`). |
| `vllm_base_url` | `string` | `http://localhost:8000` | Base URL of the GPU `vLLM` Server (`VLLM_BASE_URL`). |
| `vllm_api_key` | `string` | `EMPTY` | Optional Bearer token for `vLLM` (`VLLM_API_KEY`). |
| `gemini_api_key` | `string \| null` | `null` | API key used when provider is `GEMINI` (`GEMINI_API_KEY`). |
| `model_name` | `string` | `Qwen/Qwen3.5-27B` | Target model ID (`VISION_MODEL_NAME` / `SUMMARY_MODEL_NAME`). |
| `enable_thinking` | `bool` | `true` | Enables model reasoning/thinking output (`ENABLE_THINKING`). |
| `temperature` | `float` | `0.0` | Sampling temperature (`TEMPERATURE`, `0.0` = deterministic). |
| `max_tokens` | `int \| null` | `null` | Optional output token ceiling (`MAX_TOKENS`, `null` = unconstrained). |
| `http_timeout_s` | `int` | `180` | Per-request HTTP timeout in seconds (`HTTP_TIMEOUT_S`). |
| `input_price_per_1m_tokens` | `float` | `0.0` | Input token price USD/1M (`INPUT_PRICE_PER_1M_TOKENS` / `SUMMARY_INPUT_PRICE_PER_1M_TOKENS`). |
| `output_price_per_1m_tokens` | `float` | `0.0` | Output token price USD/1M (`OUTPUT_PRICE_PER_1M_TOKENS` / `SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS`). |

### B. `InferenceResponse` (Returned to Layers 8 & 10)

| Field | Type | Required | Description |
| :--- | :--- | :---: | :--- |
| `raw_text` | `string` | Yes | Main generated text response from the model (without thinking wrapper). |
| `thinking_text` | `string \| null` | No | Model's reasoning/thinking trace when `enable_thinking=true`; `null` otherwise. |
| `prompt_tokens` | `int` | Yes | Total input tokens (visual + text) reported by the provider. |
| `completion_tokens` | `int` | Yes | Total output tokens (including thinking tokens if enabled). |
| `latency_ms` | `float` | Yes | End-to-end wall-clock latency of the request in milliseconds. |
| `finish_reason` | `string` | Yes | Provider stop reason (e.g., `"stop"`, `"length"` for truncation detection). |
| `model_name` | `string` | Yes | Model identifier that produced this response. |
| `estimated_cost_usd` | `float` | Yes | Calculated cost in USD from `CostEstimator` for structured logging. |

---

## 4. UML Class Diagram

```mermaid
classDiagram
    class ProviderType {
        <<enumeration>>
        VLLM
        GEMINI
    }

    class InferenceConfig {
        <<dataclass, frozen>>
        +ProviderType provider_type
        +string vllm_base_url
        +string vllm_api_key
        +string? gemini_api_key
        +string model_name
        +bool enable_thinking
        +float temperature
        +int? max_tokens
        +int http_timeout_s
        +float input_price_per_1m_tokens
        +float output_price_per_1m_tokens
    }

    class InferenceResponse {
        <<dataclass, frozen>>
        +string raw_text
        +string? thinking_text
        +int prompt_tokens
        +int completion_tokens
        +float latency_ms
        +string finish_reason
        +string model_name
        +float estimated_cost_usd
    }

    class CostEstimator {
        <<Helper>>
        -float input_price_per_1m
        -float output_price_per_1m
        +calculate(prompt_tokens: int, completion_tokens: int) float
    }

    class InferenceClientFactory {
        <<Factory>>
        +create(config: InferenceConfig) InferenceClient
        +create_pair(vision_cfg: InferenceConfig, summary_cfg: InferenceConfig) tuple~InferenceClient, InferenceClient~
    }

    class InferenceClient {
        <<interface>>
        +health_check() async bool
        +generate_vision(frames_jpeg: list~bytes~, prompt: PromptSpec) async InferenceResponse
        +generate_text(prompt: PromptSpec) async InferenceResponse
        +close() async void
    }

    class VLLMHttpAdapter {
        <<Primary Adapter>>
        -InferenceConfig config
        -httpx.AsyncClient http_client
        -CostEstimator cost_estimator
        +health_check() async bool
        +generate_vision(frames_jpeg: list~bytes~, prompt: PromptSpec) async InferenceResponse
        +generate_text(prompt: PromptSpec) async InferenceResponse
        +close() async void
        -build_vision_payload(frames_jpeg: list~bytes~, prompt: PromptSpec) dict
        -build_text_payload(prompt: PromptSpec) dict
        -extract_thinking_and_text(response_json: dict) tuple
    }

    class GeminiAdapter {
        <<Cloud Adapter>>
        -InferenceConfig config
        -CostEstimator cost_estimator
        +health_check() async bool
        +generate_vision(frames_jpeg: list~bytes~, prompt: PromptSpec) async InferenceResponse
        +generate_text(prompt: PromptSpec) async InferenceResponse
        +close() async void
    }

    class MockInferenceClient {
        <<Test Double - tests/mocks/>>
        -InferenceConfig config
        -CostEstimator cost_estimator
        +health_check() async bool
        +generate_vision(frames_jpeg: list~bytes~, prompt: PromptSpec) async InferenceResponse
        +generate_text(prompt: PromptSpec) async InferenceResponse
        +close() async void
    }

    class InferenceInfraError {
        <<exception, transient>>
        +string provider
        +int? status_code
        +string reason
    }

    class InferenceConfigError {
        <<exception, permanent>>
        +string provider
        +int? status_code
        +string reason
    }

    InferenceClientFactory ..> InferenceConfig : reads at startup
    InferenceClientFactory ..> ProviderType : switches on
    InferenceClientFactory ..> VLLMHttpAdapter : creates
    InferenceClientFactory ..> GeminiAdapter : creates
    InferenceClient <|.. VLLMHttpAdapter
    InferenceClient <|.. GeminiAdapter
    InferenceClient <|.. MockInferenceClient
    VLLMHttpAdapter --> CostEstimator : calculates cost
    GeminiAdapter --> CostEstimator : calculates cost
    MockInferenceClient --> CostEstimator : calculates cost
    InferenceClient ..> InferenceResponse : returns
    VLLMHttpAdapter ..> InferenceInfraError : raises on timeout / 5xx / 429
    VLLMHttpAdapter ..> InferenceConfigError : raises on 400 / 401 / 403
```

---

## 5. UML Sequence Diagram

```mermaid
sequenceDiagram
    participant L8 as Layer 8 (Chunk Description)
    participant L10 as Layer 10 (Group Summarization)
    participant AD as VLLMHttpAdapter (Layer 6)
    participant CE as CostEstimator
    participant VLLM as vLLM GPU Server (Layer 7)

    Note over L8,VLLM: Pass 1 - Multimodal Vision Call (Layer 8)
    L8->>AD: generate_vision(chunk.frames_jpeg, prompt_spec)
    AD->>AD: encode JPEG bytes to Base64 Data URIs + attach enable_thinking
    AD->>VLLM: HTTPS POST /v1/chat/completions
    alt Timeout, connection error, 5xx, or 429
        VLLM-->>AD: Error / Timeout
        AD-->>L8: raise InferenceInfraError (transient)
    else HTTP 200 OK
        VLLM-->>AD: JSON completion + token usage
        AD->>AD: split thinking_text and raw_text
        AD->>CE: calculate(prompt_tokens, completion_tokens)
        CE-->>AD: estimated_cost_usd
        AD->>AD: log latency_ms, tokens, finish_reason, cost
        AD-->>L8: InferenceResponse
    end

    Note over L10,VLLM: Pass 2 - Text-Only Summarization Call (reuses VLLMHttpAdapter OR uses GeminiAdapter via .env)
    L10->>AD: generate_text(summary_prompt_spec)
    AD->>VLLM: HTTPS POST /v1/chat/completions (or Gemini API if SUMMARY_PROVIDER_TYPE=GEMINI)
    VLLM-->>AD: JSON summary + token usage
    AD->>CE: calculate(prompt_tokens, completion_tokens)
    CE-->>AD: estimated_cost_usd
    AD-->>L10: InferenceResponse
```

---

## 6. UML State Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> CreatingClient : startup WorkerConfig loaded

    CreatingClient --> Ready : Factory instantiates VLLM / Gemini / Mock adapter
    CreatingClient --> FailedStartup : unsupported ProviderType or missing API key

    Ready --> CheckingHealth : health_check() called
    CheckingHealth --> Ready : healthy (true) or unhealthy (false)

    Ready --> BuildingPayload : generate_vision() or generate_text() called
    BuildingPayload --> AwaitingServer : async HTTP POST sent (timer started)

    AwaitingServer --> ParsingResponse : HTTP 200 OK received
    AwaitingServer --> InfraFailed : timeout, connection error, 5xx, or 429
    AwaitingServer --> ConfigFailed : HTTP 400, 401, or 403

    ParsingResponse --> CalculatingCost : thinking_text and raw_text extracted
    CalculatingCost --> Ready : structured log emitted + InferenceResponse returned

    InfraFailed --> Ready : raise InferenceInfraError
    ConfigFailed --> Ready : raise InferenceConfigError

    Ready --> Closed : close() on worker shutdown
    Closed --> [*]
    FailedStartup --> [*]
```

---

## 7. Layer 6 Verification Test Matrix

| Test ID | Scenario | Expected Outcome |
| :--- | :--- | :--- |
| **`L6-TC-01`** | `Factory.create_pair()` with same provider (`VLLM`/`VLLM`) vs. split (`VLLM`/`GEMINI`) | Reuses 1 `VLLMHttpAdapter` instance when identical; returns `(VLLMHttpAdapter, GeminiAdapter)` when split. |
| **`L6-TC-02`** | `VLLMHttpAdapter.generate_vision()` with 24 JPEG frames + `enable_thinking=true` | Sends Base64 Data URIs + `chat_template_kwargs.enable_thinking=true`; returns `InferenceResponse` with `thinking_text`, `raw_text`, token counts, latency, and `estimated_cost_usd`. |
| **`L6-TC-03`** | `VLLMHttpAdapter.generate_text()` for Pass 2 summarization | Sends text-only payload (no `image_url` parts); returns `InferenceResponse`. |
| **`L6-TC-04`** | `CostEstimator.calculate(10_000, 2_000)` with `$1.00/1M` input & `$4.00/1M` output | Returns exact `$0.018` USD and logs structured cost entry. |
| **`L6-TC-05`** | `vLLM` returns HTTP `503` or times out past `HTTP_TIMEOUT_S` | Raises `InferenceInfraError` (triggers Layer 1 pause + retry). |
| **`L6-TC-06`** | `vLLM` returns HTTP `401` (invalid bearer key) | Raises `InferenceConfigError` (non-retryable). |
| **`L6-TC-07`** | `MockInferenceClient` (in `tests/mocks/`) injected in unit tests | `health_check()` returns `True`; `generate_vision()` and `generate_text()` return deterministic `InferenceResponse` with zero network calls. |
