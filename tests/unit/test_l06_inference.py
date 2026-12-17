"""Layer 6 - adapters over httpx.MockTransport (L6-TC-01 .. L6-TC-07 + error mapping)."""
import base64
import json

import httpx
import pytest

from src.config.worker_config import InferenceConfig
from src.domain.enums import EventType, PromptKind, ProviderType
from src.domain.exceptions import DomainError, InferenceConfigError, InferenceInfraError
from src.domain.models import PromptSpec
from src.inference import (
    CostEstimator,
    GeminiAdapter,
    InferenceClientFactory,
    VLLMHttpAdapter,
    normalize_base_url,
    split_thinking,
)
from tests.mocks import MockInferenceClient

PROMPT = PromptSpec(PromptKind.CHUNK_DESCRIPTION, "SYSTEM", "USER", "v1")
JPEG = b"\xff\xd8\xff\xe0fakejpeg"


def _vllm(handler, **cfg):
    config = InferenceConfig(vllm_base_url="http://gpu:8000/v1/", model_name="Qwen/Qwen3-VL-8B-Instruct",
                             input_price_per_1m_tokens=1.0, output_price_per_1m_tokens=4.0, **cfg)
    return VLLMHttpAdapter(config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def _ok(content="A person walks.", reasoning=None, usage=(10_000, 2_000), finish="stop"):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return httpx.Response(200, json={"model": "Qwen/Qwen3-VL-8B-Instruct",
                                     "choices": [{"message": message, "finish_reason": finish}],
                                     "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]}})


def test_l6_tc01_factory_reuse_vs_split():
    same = InferenceConfig()
    a, b = InferenceClientFactory.create_pair(same, same)
    assert a is b and isinstance(a, VLLMHttpAdapter)
    gem = InferenceConfig(provider_type=ProviderType.GEMINI, model_name="gemini-2.5-flash", gemini_api_key="k")
    v, s = InferenceClientFactory.create_pair(same, gem)
    assert isinstance(v, VLLMHttpAdapter) and isinstance(s, GeminiAdapter)


async def test_l6_tc02_vision_payload_thinking_and_cost():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return _ok(content="<think>count people</think>Two people push each other.", usage=(10_000, 2_000))

    client = _vllm(handler, enable_thinking=True, vllm_api_key="secret")
    resp = await client.generate_vision([JPEG] * 24, PROMPT)
    body = seen["body"]
    assert seen["url"] == "http://gpu:8000/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["temperature"] == 0.0
    assert body["messages"][0] == {"role": "system", "content": "SYSTEM"}
    parts = body["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "USER"}
    images = [p for p in parts if p["type"] == "image_url"]
    assert len(images) == 24
    assert images[0]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
    assert resp.raw_text == "Two people push each other." and resp.thinking_text == "count people"
    assert (resp.prompt_tokens, resp.completion_tokens, resp.finish_reason) == (10_000, 2_000, "stop")
    assert resp.estimated_cost_usd == pytest.approx(0.018) and resp.latency_ms >= 0


async def test_reasoning_field_from_vllm_reasoning_parser():
    client = _vllm(lambda r: _ok(content="Answer.", reasoning="hidden steps"))
    resp = await client.generate_vision([JPEG], PROMPT)
    assert resp.raw_text == "Answer." and resp.thinking_text == "hidden steps"


async def test_l6_tc03_text_payload_has_no_images():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return _ok(content="Summary.")

    resp = await _vllm(handler, max_tokens=300).generate_text(PROMPT)
    assert seen["body"]["messages"][1] == {"role": "user", "content": "USER"}
    assert seen["body"]["max_tokens"] == 300
    assert "image_url" not in json.dumps(seen["body"]) and resp.raw_text == "Summary."


def test_l6_tc04_cost_estimator():
    assert CostEstimator(1.0, 4.0).calculate(10_000, 2_000) == 0.018
    assert CostEstimator(0.0, 0.0).calculate(5, 5) == 0.0


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
async def test_l6_tc05_transient_http_errors(status):
    with pytest.raises(InferenceInfraError) as info:
        await _vllm(lambda r: httpx.Response(status, text="busy")).generate_vision([JPEG], PROMPT)
    assert info.value.status_code == status


async def test_l6_tc05_timeout_and_connection_error():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(InferenceInfraError, match="timed out"):
        await _vllm(timeout).generate_vision([JPEG], PROMPT)
    with pytest.raises(InferenceInfraError, match="Connection error"):
        await _vllm(refused).generate_text(PROMPT)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_l6_tc06_permanent_http_errors(status):
    with pytest.raises(InferenceConfigError) as info:
        await _vllm(lambda r: httpx.Response(status, text="bad")).generate_vision([JPEG], PROMPT)
    assert isinstance(info.value, DomainError)  # engine maps it to DOMAIN_ERROR, no retries


async def test_malformed_success_body_is_transient():
    with pytest.raises(InferenceInfraError):
        await _vllm(lambda r: httpx.Response(200, text="<html>")).generate_text(PROMPT)
    with pytest.raises(InferenceInfraError, match="no choices"):
        await _vllm(lambda r: httpx.Response(200, json={"choices": []})).generate_text(PROMPT)


async def test_health_check():
    assert await _vllm(lambda r: httpx.Response(200)).health_check() is True
    assert await _vllm(lambda r: httpx.Response(503)).health_check() is False

    def boom(request):
        raise httpx.ConnectError("down", request=request)

    assert await _vllm(boom).health_check() is False


def test_base_url_normalization():
    for url in ("http://h:8000", "http://h:8000/", "http://h:8000/v1", "http://h:8000/v1/"):
        assert normalize_base_url(url) == "http://h:8000"


@pytest.mark.parametrize("content, reasoning, thinking, text", [
    ("plain", None, None, "plain"),
    ("<think>a</think> b", None, "a", "b"),
    ("a</think>b", None, "a", "b"),          # opening tag consumed by the chat template
    ("b", "r", "r", "b"),
    ("<think></think>b", None, None, "b"),
])
def test_split_thinking(content, reasoning, thinking, text):
    assert split_thinking(content, reasoning) == (thinking, text)


# --------------------------------------------------------------------------- Gemini
def _gemini(handler, **cfg):
    config = InferenceConfig(provider_type=ProviderType.GEMINI, model_name="gemini-2.5-flash", gemini_api_key="gk",
                             input_price_per_1m_tokens=0.3, output_price_per_1m_tokens=2.5, **cfg)
    return GeminiAdapter(config, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_gemini_vision_payload_and_response():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "think...", "thought": True}, {"text": "Two people fight."}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 40, "thoughtsTokenCount": 60},
        })

    resp = await _gemini(handler, enable_thinking=True).generate_vision([JPEG, JPEG], PROMPT)
    assert seen["url"].endswith("/models/gemini-2.5-flash:generateContent") and seen["key"] == "gk"
    body = seen["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "SYSTEM"
    parts = body["contents"][0]["parts"]
    assert parts[0] == {"text": "USER"} and len([p for p in parts if "inline_data" in p]) == 2
    assert body["generationConfig"]["thinkingConfig"] == {"includeThoughts": True}
    assert resp.raw_text == "Two people fight." and resp.thinking_text == "think..."
    assert (resp.prompt_tokens, resp.completion_tokens) == (1000, 100)
    assert resp.estimated_cost_usd == pytest.approx(1000 / 1e6 * 0.3 + 100 / 1e6 * 2.5)


async def test_gemini_text_no_thinking_config_when_disabled():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "S."}]}, "finishReason": "MAX_TOKENS"}]})

    resp = await _gemini(handler, enable_thinking=False).generate_text(PROMPT)
    assert "thinkingConfig" not in seen["body"]["generationConfig"]
    assert resp.finish_reason == "length" and resp.raw_text == "S."


async def test_gemini_blocked_prompt_returns_empty_text():
    resp = await _gemini(lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})).generate_text(PROMPT)
    assert resp.raw_text == "" and resp.finish_reason == "blocked:SAFETY"


async def test_gemini_error_mapping():
    with pytest.raises(InferenceInfraError):
        await _gemini(lambda r: httpx.Response(429)).generate_text(PROMPT)
    with pytest.raises(InferenceConfigError):
        await _gemini(lambda r: httpx.Response(403)).generate_text(PROMPT)


def test_gemini_requires_key():
    with pytest.raises(InferenceConfigError):
        GeminiAdapter(InferenceConfig(provider_type=ProviderType.GEMINI, gemini_api_key=None))


async def test_l6_tc07_mock_inference_client_is_deterministic():
    mock = MockInferenceClient(InferenceConfig(input_price_per_1m_tokens=1.0, output_price_per_1m_tokens=4.0),
                               prompt_tokens=10_000, completion_tokens=2_000)
    assert await mock.health_check() is True
    r1 = await mock.generate_vision([JPEG], PROMPT)
    r2 = await mock.generate_text(PROMPT)
    assert r1.raw_text == "Scene description 0." and r2.raw_text == "Group summary 0."
    assert r1.estimated_cost_usd == 0.018
