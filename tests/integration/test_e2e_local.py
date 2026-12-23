"""End-to-end: real receiver + real VLLMHttpAdapter over HTTP + real PyAV media + local files.

Only the BERTScore scorer is mocked here (a real-model run lives in test_bertscore_real.py).
"""
import json
from dataclasses import replace

import pytest

from src.engine.worker_engine import VLMWorkerEngine
from src.main import run_worker
from tests.conftest import make_config, write_image, write_video
from tests.integration.fake_vllm_server import FakeVLLMServer
from tests.mocks import MockSimilarityScorer

pytestmark = pytest.mark.integration


def _jobs(tmp_path, jobs):
    (tmp_path / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")


def _results(tmp_path):
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "results").glob("*.json")}


@pytest.fixture
def media(storage_root):
    write_video(storage_root / "zone-lobby-01/fight.mp4", 9.0, 30, 1280, 720)
    write_video(storage_root / "zone-corridor-02/fall.mp4", 7.2, 25)
    for i in range(4):
        write_image(storage_root / f"zone-parking-03/f{i}.jpg", 1920, 1080)
    return storage_root


async def test_full_local_run_all_job_kinds(tmp_path, media):
    _jobs(tmp_path, [
        {"event_id": "evt-fight", "event_type": "fight", "is_fight": True, "is_fall": False,
         "is_abandoned_object": False, "clip_path": "zone-lobby-01/fight.mp4", "zone_id": "zone-lobby-01"},
        {"event_id": "evt-fall", "event_type": "fall", "is_fight": False, "is_fall": True,
         "is_abandoned_object": False, "clip_path": "zone-corridor-02/fall.mp4"},
        {"event_id": "evt-abandoned", "event_type": "abandoned_object", "is_fight": False, "is_fall": False,
         "is_abandoned_object": True, "clip_path": "zone-corridor-02/fall.mp4", "zone_id": "zone-corridor-02"},
        {"event_id": "evt-scene", "event_type": "normal_scene", "is_fight": False, "is_fall": False,
         "is_abandoned_object": False, "frame_paths": [f"zone-parking-03/f{i}.jpg" for i in range(4)], "max_frames": 4},
        {"event_id": "evt-missing", "event_type": "fall", "is_fight": False, "is_fall": True,
         "is_abandoned_object": False, "clip_path": "nope.mp4"},
        "{poison",
    ])
    with FakeVLLMServer(api_key="test-key") as server:
        cfg = make_config(media, tmp_path, vision_inference={"vllm_base_url": server.base_url + "/v1",
                                                             "vllm_api_key": "test-key", "max_tokens": 200})
        cfg = replace(cfg, summary_inference=cfg.vision_inference)
        engine = VLMWorkerEngine.from_config(cfg, scorer=MockSimilarityScorer([0.9, 0.2]))
        assert await run_worker(cfg, engine=engine) == 0

    results = _results(tmp_path)
    assert set(results) == {"evt-fight", "evt-fall", "evt-abandoned", "evt-scene", "evt-missing"}
    abandoned = results["evt-abandoned"]
    assert abandoned["status"] == "ok" and abandoned["is_abandoned_object"] is True and abandoned["event_type"] == "abandoned_object"
    fight = results["evt-fight"]
    assert fight["status"] == "ok" and fight["response_type"] == "ok"
    assert [c["start_s"] for c in fight["chunks"]] == [0.0, 3.0, 6.0]
    assert [s["chunk_count"] for s in fight["segments"]] == [2, 1]
    assert fight["description"].startswith("[0.0s - 6.0s] Two people move across the lobby and then separate.")
    assert "(24 frames)" in fight["chunks"][0]["description"]
    assert fight["metadata"]["total_prompt_tokens"] == 3 * (50 + 600 * 24) + 120

    fall = results["evt-fall"]
    assert [(c["start_s"], c["end_s"]) for c in fall["chunks"]] == [(0.0, 3.0), (3.0, 6.0), (6.0, 7.2)]
    scene = results["evt-scene"]
    assert scene["status"] == "ok" and scene["chunks"][0]["start_s"] is None and "(4 frames)" in scene["description"]
    missing = results["evt-missing"]
    assert missing["response_type"] == "domain_error" and "File not found" in missing["error"]

    dlq = (tmp_path / "dlq.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(dlq) == 1 and json.loads(dlq[0])["body"] == "{poison"
    # wire format checks on what the adapter really sent
    first = server.vision_requests()[0]
    assert first["model"] == "Qwen/Qwen3-VL-8B-Instruct" and first["max_tokens"] == 200
    assert first["messages"][0]["role"] == "system"
    assert sum(1 for p in first["messages"][1]["content"] if p["type"] == "image_url") == 24
    assert len(server.vision_requests()) == 3 + 3 + 3 + 1 and len(server.text_requests()) == 3


async def test_gpu_outage_pause_and_recover(tmp_path, media):
    _jobs(tmp_path, [{"event_id": "evt-retry", "event_type": "fight", "is_fight": True, "is_fall": False,
                      "is_abandoned_object": False, "clip_path": "zone-lobby-01/fight.mp4"}])
    with FakeVLLMServer() as server:
        server.fail_next_completions = 1      # first chunk request fails with 503
        cfg = make_config(media, tmp_path, vision_inference={"vllm_base_url": server.base_url})
        cfg = replace(cfg, summary_inference=cfg.vision_inference)
        engine = VLMWorkerEngine.from_config(cfg, scorer=MockSimilarityScorer([0.9, 0.9]))
        server.unhealthy_polls = 0
        assert await run_worker(cfg, engine=engine) == 0
        health_after_run = server.health_calls
    result = _results(tmp_path)["evt-retry"]
    assert result["status"] == "ok"               # the retried delivery succeeded
    assert health_after_run >= 2                  # startup gate + post-NACK health poll


async def test_gpu_down_on_every_attempt_gives_infra_error(tmp_path, media):
    _jobs(tmp_path, [{"event_id": "evt-down", "event_type": "fight", "is_fight": True, "is_fall": False,
                      "is_abandoned_object": False, "clip_path": "zone-lobby-01/fight.mp4"}])
    with FakeVLLMServer() as server:
        server.fail_next_completions = 100
        cfg = make_config(media, tmp_path, vision_inference={"vllm_base_url": server.base_url})
        cfg = replace(cfg, summary_inference=cfg.vision_inference)
        engine = VLMWorkerEngine.from_config(cfg, scorer=MockSimilarityScorer())
        assert await run_worker(cfg, engine=engine) == 0
        attempts = len(server.vision_requests())
    result = _results(tmp_path)["evt-down"]
    assert result["response_type"] == "infra_error" and "after 3 attempts" in result["error"]
    assert attempts == 3  # one failing request per delivery attempt (fail-fast)


async def test_wrong_api_key_is_permanent_domain_error(tmp_path, media):
    _jobs(tmp_path, [{"event_id": "evt-auth", "event_type": "fight", "is_fight": True, "is_fall": False,
                      "is_abandoned_object": False, "clip_path": "zone-lobby-01/fight.mp4"}])
    with FakeVLLMServer(api_key="right") as server:
        cfg = make_config(media, tmp_path, vision_inference={"vllm_base_url": server.base_url, "vllm_api_key": "wrong"})
        cfg = replace(cfg, summary_inference=cfg.vision_inference)
        assert await run_worker(cfg, engine=VLMWorkerEngine.from_config(cfg, scorer=MockSimilarityScorer())) == 0
    result = _results(tmp_path)["evt-auth"]
    assert result["response_type"] == "domain_error" and "HTTP 401" in result["error"]
