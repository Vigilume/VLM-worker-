"""WorkerConfig.from_env: defaults, overrides, provider split, validation errors."""
from pathlib import Path

import pytest

from src.config.worker_config import WorkerConfig
from src.domain.enums import ProviderType, QueueMode, SenderMode
from src.domain.exceptions import ConfigError


def test_defaults_match_architecture_spec():
    cfg = WorkerConfig.from_env(environ={})
    assert cfg.queue.queue_mode is QueueMode.RABBITMQ and cfg.queue.prefetch_count == 1
    assert cfg.queue.max_delivery_attempts == 3 and cfg.queue.jobs_queue == "vlm.jobs"
    p = cfg.preprocessing
    assert (p.chunk_duration_s, p.target_fps, p.min_tail_chunk_s, p.max_image_side, p.jpeg_quality) == (3.0, 8.0, 0.5, 896, 92)
    assert cfg.merging.similarity_threshold == 0.65 and cfg.merging.device == "cpu"
    assert cfg.summarization.summarize_single_chunk_groups is False
    assert cfg.sender.sender_mode is SenderMode.RABBITMQ and cfg.sender.results_queue == "vlm.results"
    assert cfg.summary_inference == cfg.vision_inference  # summary inherits vision when unset


def test_env_overrides_and_types():
    cfg = WorkerConfig.from_env(environ={
        "QUEUE_MODE": "local_json", "LOCAL_JOBS_FILE": "jobs.json", "RESULT_SENDER_MODE": "LOCAL_FILE",
        "CHUNK_DURATION_S": "2.5", "TARGET_FPS": "4", "MAX_IMAGE_SIDE": "640", "ENABLE_THINKING": "false",
        "MAX_TOKENS": "256", "MAX_CHUNKS_PER_GROUP": "4", "SHARED_STORAGE_ROOT": "/data/evidence",
    })
    assert cfg.queue.queue_mode is QueueMode.LOCAL_JSON and cfg.queue.local_jobs_file == Path("jobs.json")
    assert cfg.sender.sender_mode is SenderMode.LOCAL_FILE
    assert cfg.preprocessing.chunk_duration_s == 2.5 and cfg.preprocessing.target_fps == 4.0
    assert cfg.vision_inference.enable_thinking is False and cfg.vision_inference.max_tokens == 256
    assert cfg.merging.max_chunks_per_group == 4
    assert cfg.storage.shared_storage_root == Path("/data/evidence")


def test_split_provider_vllm_vision_gemini_summary():
    cfg = WorkerConfig.from_env(environ={
        "VISION_PROVIDER_TYPE": "VLLM", "VISION_MODEL_NAME": "Qwen/Qwen3.5-27B",
        "SUMMARY_PROVIDER_TYPE": "GEMINI", "SUMMARY_MODEL_NAME": "gemini-2.5-flash", "GEMINI_API_KEY": "k",
        "SUMMARY_INPUT_PRICE_PER_1M_TOKENS": "0.3", "SUMMARY_OUTPUT_PRICE_PER_1M_TOKENS": "2.5",
        "INPUT_PRICE_PER_1M_TOKENS": "0.1",
    })
    assert cfg.vision_inference.provider_type is ProviderType.VLLM
    assert cfg.summary_inference.provider_type is ProviderType.GEMINI
    assert cfg.summary_inference.model_name == "gemini-2.5-flash"
    assert cfg.summary_inference.input_price_per_1m_tokens == 0.3
    assert cfg.vision_inference.input_price_per_1m_tokens == 0.1
    assert cfg.summarization.summary_provider_type is ProviderType.GEMINI


def test_gemini_without_key_is_a_config_error():
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        WorkerConfig.from_env(environ={"SUMMARY_PROVIDER_TYPE": "GEMINI"})


@pytest.mark.parametrize("env, fragment", [
    ({"QUEUE_MODE": "kafka"}, "QUEUE_MODE"),
    ({"TARGET_FPS": "fast"}, "TARGET_FPS"),
    ({"JPEG_QUALITY": "100"}, "JPEG_QUALITY"),
    ({"MIN_TAIL_CHUNK_S": "3.5"}, "MIN_TAIL_CHUNK_S"),
    ({"MERGE_SIMILARITY_THRESHOLD": "1.5"}, "MERGE_SIMILARITY_THRESHOLD"),
    ({"ENABLE_THINKING": "maybe"}, "ENABLE_THINKING"),
    ({"QUEUE_MODE": "local_json"}, "LOCAL_JOBS_FILE"),
    ({"PREFETCH_COUNT": "0"}, "PREFETCH_COUNT"),
])
def test_invalid_values_fail_fast_with_clear_message(env, fragment):
    with pytest.raises(ConfigError, match=fragment):
        WorkerConfig.from_env(environ=env)


def test_errors_are_collected_together():
    with pytest.raises(ConfigError) as info:
        WorkerConfig.from_env(environ={"TARGET_FPS": "x", "JPEG_QUALITY": "0"})
    assert "TARGET_FPS" in str(info.value) and "JPEG_QUALITY" in str(info.value)


def test_env_file_loaded_but_real_env_wins(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("VLLM_BASE_URL=http://from-file:8000   # comment\nTARGET_FPS=6\n", encoding="utf-8")
    monkeypatch.setenv("TARGET_FPS", "5")
    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    cfg = WorkerConfig.from_env(env_file)
    assert cfg.vision_inference.vllm_base_url == "http://from-file:8000"
    assert cfg.preprocessing.target_fps == 5.0
