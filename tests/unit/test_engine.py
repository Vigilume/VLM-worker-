"""Central Spine - VLMWorkerEngine end-to-end with real media and mocks (ENG-TC-01 .. ENG-TC-08 + extras)."""
import json

import pytest

from src.config.worker_config import InferenceConfig
from src.domain.enums import EngineDisposition, ProviderType, ResponseSignal, ResponseType
from src.domain.exceptions import InferenceConfigError, InferenceInfraError
from src.domain.models import RawMessage
from tests.conftest import build_engine, job_bytes, make_config, write_image, write_video
from tests.mocks import MockInferenceClient, MockResultSender, MockSimilarityScorer


def msg(body: bytes, delivery_count: int = 0, correlation_id: str = "corr-1") -> RawMessage:
    return RawMessage(body=body, delivery_tag=7, delivery_count=delivery_count, correlation_id=correlation_id)


@pytest.fixture
def clip9(storage_root):
    return write_video(storage_root / "zone-lobby-01/evt.mp4", 9.0, 30)


async def test_eng_tc01_happy_path(storage_root, clip9):
    cfg = make_config(storage_root)
    vision = MockInferenceClient(cfg.vision_inference, vision_script=["Two people argue.", "One shoves the other.",
                                                                      "A guard separates them."],
                                 text_script=["Two people argue and one shoves the other."],
                                 prompt_tokens=11_000, completion_tokens=60)
    sender = MockResultSender()
    engine = build_engine(cfg, vision=vision, scorer=MockSimilarityScorer([0.9, 0.15]), sender=sender)
    disposition = await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4")))
    assert disposition is EngineDisposition.ACK
    assert sender.response_types == [ResponseType.OK] and sender.correlation_ids == ["corr-1"]
    data = sender.last_json()
    assert data["status"] == "ok" and data["response_type"] == "ok" and data["error"] is None
    assert len(data["segments"]) == 2 and len(data["chunks"]) == 3
    assert data["description"] == ("[0.0s - 6.0s] Two people argue and one shoves the other.\n"
                                   "[6.0s - 9.0s] A guard separates them.")
    assert [c["group_index"] for c in data["chunks"]] == [0, 0, 1]
    meta = data["metadata"]
    assert meta["total_chunks"] == 3 and meta["merged_groups"] == 2 and meta["clip_duration_s"] == pytest.approx(9.0, abs=0.1)
    assert meta["total_prompt_tokens"] == 4 * 11_000 and meta["total_completion_tokens"] == 4 * 60  # 3 pass-1 + 1 pass-2
    assert data["model_version"] == "qwen3-vl-8b-instruct:v2"
    assert [n for n, _ in vision.vision_calls] == [24, 24, 24]


async def test_eng_tc02_split_providers(storage_root, clip9):
    cfg = make_config(storage_root,
                      vision_inference={"input_price_per_1m_tokens": 1.0, "output_price_per_1m_tokens": 4.0},
                      summary_inference=InferenceConfig(provider_type=ProviderType.GEMINI, model_name="gemini-2.5-flash",
                                                        gemini_api_key="k", input_price_per_1m_tokens=0.3,
                                                        output_price_per_1m_tokens=2.5))
    vision = MockInferenceClient(cfg.vision_inference, prompt_tokens=10_000, completion_tokens=2_000)
    summary = MockInferenceClient(cfg.summary_inference, prompt_tokens=1_000, completion_tokens=100)
    sender = MockResultSender()
    engine = build_engine(cfg, vision=vision, summary=summary, scorer=MockSimilarityScorer([0.9, 0.9]), sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"))) is EngineDisposition.ACK
    assert len(vision.vision_calls) == 3 and vision.text_calls == []
    assert len(summary.text_calls) == 1 and summary.vision_calls == []
    meta = sender.last_json()["metadata"]
    assert (meta["vision_provider"], meta["summary_provider"], meta["summary_model"]) == ("VLLM", "GEMINI", "gemini-2.5-flash")
    assert meta["total_estimated_cost_usd"] == pytest.approx(3 * 0.018 + (1_000 * 0.3 + 100 * 2.5) / 1e6)
    assert sender.last_json()["model_version"] == "qwen3-vl-8b-instruct+gemini-2.5-flash:v2"


async def test_eng_per_chunk_classification_splits_three_phases(storage_root):
    write_video(storage_root / "zone-lobby-01/three_phase.mp4", 15.0, 10)
    cfg = make_config(storage_root)
    vision = MockInferenceClient(
        cfg.vision_inference,
        vision_script=[
            '{"event_type": "normal_scene", "description": "People walk calmly through the lobby."}',
            '{"event_type": "normal_scene", "description": "People continue walking near the entrance."}',
            '{"event_type": "fight", "description": "Two men shove and punch each other."}',
            '{"event_type": "fight", "description": "The two men keep grappling near the door."}',
            '{"event_type": "normal_scene", "description": "A security guard separates them and calm returns."}',
        ],
        text_script=[
            "People walk calmly through the lobby near the entrance.",
            "Two men shove, punch, and grapple with each other near the door.",
        ],
    )
    sender = MockResultSender()
    # Realistic rescaled F1 scores (all >= 0.30); event_type transitions drive the 3-phase split
    engine = build_engine(cfg, vision=vision, scorer=MockSimilarityScorer([0.38, 0.42, 0.35, 0.40]), sender=sender)
    disposition = await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/three_phase.mp4")))
    assert disposition is EngineDisposition.ACK
    data = sender.last_json()
    assert data["status"] == "ok"
    assert data["event_type"] == "fight"  # top-level Backend contract echoed from job
    assert [s["event_type"] for s in data["segments"]] == ["normal_scene", "fight", "normal_scene"]
    assert [s["chunk_count"] for s in data["segments"]] == [2, 2, 1]
    assert [(s["start_s"], s["end_s"]) for s in data["segments"]] == [(0.0, 6.0), (6.0, 12.0), (12.0, 15.0)]
    assert [c["event_type"] for c in data["chunks"]] == ["normal_scene", "normal_scene", "fight", "fight", "normal_scene"]


@pytest.mark.parametrize("body", [b"{bad json", json.dumps({"event_type": "fight"}).encode(), b""])
async def test_eng_tc03_poison_goes_to_dlq_without_result(storage_root, body):
    sender = MockResultSender()
    engine = build_engine(make_config(storage_root), sender=sender)
    assert await engine.handle(msg(body)) is EngineDisposition.REJECT_DLQ
    assert sender.receipts == []


async def test_eng_tc04_domain_errors_publish_and_ack(storage_root):
    sender = MockResultSender()
    engine = build_engine(make_config(storage_root), sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="missing.mp4"))) is EngineDisposition.ACK
    data = sender.last_json()
    assert data["status"] == "error" and data["response_type"] == "domain_error"
    assert "File not found" in data["error"] and data["is_fight"] is False and data["segments"] == []
    assert data["metadata"]["total_chunks"] == 0
    # bad schema with a known event_id -> echo salvaged zone_id / event_type
    assert await engine.handle(msg(job_bytes(event_type="fall", is_fall="yes", zone_id="zone-x"))) is EngineDisposition.ACK
    bad = sender.last_json()
    assert bad["response_type"] == "domain_error" and bad["event_type"] == "fall" and bad["zone_id"] == "zone-x"
    assert "is_fall" in bad["error"]
    # unknown event_type -> contract error, falls back to normal_scene for the required enum
    await engine.handle(msg(job_bytes(event_type="loitering")))
    assert sender.last_json()["event_type"] == "normal_scene" and sender.last_json()["status"] == "error"


async def test_eng_tc05_transient_infra_error_pauses(storage_root, clip9):
    sender = MockResultSender()
    vision = MockInferenceClient(vision_script=[InferenceInfraError("VLLM", "timeout")])
    engine = build_engine(make_config(storage_root), vision=vision, sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"), 0)) is EngineDisposition.PAUSE_AND_NACK
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"), 1)) is EngineDisposition.PAUSE_AND_NACK
    assert sender.receipts == []


async def test_eng_tc06_final_attempt_sends_infra_error(storage_root, clip9):
    sender = MockResultSender()
    vision = MockInferenceClient(vision_script=["ok", InferenceInfraError("VLLM", "503", 503)])
    engine = build_engine(make_config(storage_root), vision=vision, sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"), 2)) is EngineDisposition.ACK
    data = sender.last_json()
    assert data["response_type"] == "infra_error" and data["status"] == "error" and "after 3 attempts" in data["error"]
    assert data["metadata"]["total_chunks"] == 3  # partial telemetry kept


async def test_eng_tc07_publish_failure_requeues(storage_root, clip9):
    sender = MockResultSender([ResponseSignal.PUBLISH_FAILED_RETRY])
    engine = build_engine(make_config(storage_root), sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"))) is EngineDisposition.NACK_REQUEUE


async def test_eng_tc08_close_releases_clients_and_sender(storage_root):
    vision, summary, sender = MockInferenceClient(), MockInferenceClient(), MockResultSender()
    engine = build_engine(make_config(storage_root), vision=vision, summary=summary, sender=sender)
    await engine.close()
    assert vision.closed and summary.closed and sender.closed


async def test_config_error_from_provider_is_domain_error(storage_root, clip9):
    sender = MockResultSender()
    vision = MockInferenceClient(vision_script=[InferenceConfigError("VLLM", "invalid key", 401)])
    engine = build_engine(make_config(storage_root), vision=vision, sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"), 0)) is EngineDisposition.ACK
    assert sender.last_json()["response_type"] == "domain_error" and "401" in sender.last_json()["error"]


async def test_empty_description_is_domain_error(storage_root, clip9):
    sender = MockResultSender()
    engine = build_engine(make_config(storage_root), vision=MockInferenceClient(vision_script=["ok", ""]), sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"))) is EngineDisposition.ACK
    assert sender.last_json()["response_type"] == "domain_error" and "chunk 1" in sender.last_json()["error"]


async def test_normal_scene_frame_paths_untimed(storage_root):
    for i in range(3):
        write_image(storage_root / f"p/{i}.jpg", 1920, 1080)
    sender = MockResultSender()
    engine = build_engine(make_config(storage_root), sender=sender)
    body = job_bytes(event_type="normal_scene", is_fight=False, clip_path=None, frame_paths=[f"p/{i}.jpg" for i in range(3)])
    assert await engine.handle(msg(body)) is EngineDisposition.ACK
    data = sender.last_json()
    assert data["status"] == "ok" and data["description"] == "Scene description 0."
    assert data["segments"][0]["start_s"] is None and data["metadata"]["clip_duration_s"] is None


async def test_unexpected_bug_reported_once_not_redelivered_forever(storage_root, clip9):
    class Exploding(MockSimilarityScorer):
        def score_consecutive_pairs(self, c, r):
            raise ZeroDivisionError("oops")

    sender = MockResultSender()
    engine = build_engine(make_config(storage_root), scorer=Exploding(), sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"))) is EngineDisposition.ACK
    assert "Internal worker error: ZeroDivisionError" in sender.last_json()["error"]


async def test_serialization_failure_falls_back_to_minimal_error(storage_root, clip9):
    sender = MockResultSender([ResponseSignal.SERIALIZATION_FAILED])
    engine = build_engine(make_config(storage_root), sender=sender)
    assert await engine.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"))) is EngineDisposition.ACK
    assert sender.response_types == [ResponseType.OK, ResponseType.DOMAIN_ERROR]
    assert "serialization" in sender.last_json()["error"]
    sender2 = MockResultSender([ResponseSignal.SERIALIZATION_FAILED, ResponseSignal.SERIALIZATION_FAILED])
    engine2 = build_engine(make_config(storage_root), sender=sender2)
    assert await engine2.handle(msg(job_bytes(clip_path="zone-lobby-01/evt.mp4"))) is EngineDisposition.REJECT_DLQ


async def test_health_check_covers_both_clients(storage_root):
    vision, summary = MockInferenceClient(healthy=True), MockInferenceClient(healthy=False)
    engine = build_engine(make_config(storage_root), vision=vision, summary=summary)
    assert await engine.health_check() is False and summary.health_calls == 1


async def test_from_config_builds_real_adapters_when_not_injected(storage_root):
    from src.inference.vllm_adapter import VLLMHttpAdapter
    from src.sender.local_file_sender import LocalFileResultSender
    from src.engine.worker_engine import VLMWorkerEngine

    engine = VLMWorkerEngine.from_config(make_config(storage_root), scorer=MockSimilarityScorer())
    assert isinstance(engine.vision_client, VLLMHttpAdapter) and engine.summary_client is engine.vision_client
    assert isinstance(engine.result_sender, LocalFileResultSender)
    await engine.close()
