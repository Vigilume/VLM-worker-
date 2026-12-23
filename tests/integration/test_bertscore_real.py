"""Real BERTScore on CPU + the real CLI entrypoint (python -m src.main) as a subprocess.

Uses the tiny ``prajjwal1/bert-tiny`` model (~17 MB, downloaded once into the Hugging Face cache)
so the test is fast; production uses the bert-score default (roberta-large) with baseline rescaling.
Skipped automatically when bert-score/torch are missing or the model cannot be downloaded.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.config.worker_config import MergingConfig
from src.domain.enums import EventType
from src.domain.models import ChunkDescription
from src.merging import BertScoreCpuScorer, ChunkMerger
from tests.conftest import write_video
from tests.integration.fake_vllm_server import FakeVLLMServer

pytestmark = [pytest.mark.bertscore, pytest.mark.integration]
TINY = dict(bertscore_model_type="prajjwal1/bert-tiny", bertscore_num_layers=2, rescale_with_baseline=False)
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def tiny_scorer():
    pytest.importorskip("torch")
    pytest.importorskip("bert_score")
    try:
        return BertScoreCpuScorer(MergingConfig(**TINY))
    except Exception as exc:  # offline machine, HF hub down, ...
        pytest.skip(f"tiny BERTScore model unavailable: {exc}")


def test_real_scorer_ranks_paraphrase_above_unrelated(tiny_scorer):
    a = "Two men are pushing each other near the lobby entrance."
    paraphrase = "Two men push each other close to the lobby entrance."
    unrelated = "A red car is parked in an empty parking lot at night."
    scores = tiny_scorer.score_consecutive_pairs([a, a], [paraphrase, unrelated])
    assert len(scores) == 2 and all(isinstance(s, float) for s in scores)
    assert scores[0] > scores[1]


def test_real_scorer_runs_on_cpu_only(tiny_scorer):
    import torch

    params = list(tiny_scorer.scorer._model.parameters())
    assert params and all(p.device.type == "cpu" for p in params)
    if torch.cuda.is_available():  # pragma: no cover - only on GPU hosts
        assert torch.cuda.memory_allocated() == 0


def test_merger_with_real_scores(tiny_scorer):
    texts = ["Two men argue loudly near the lobby doors.",
             "Two men argue loudly near the lobby doors and one pushes the other.",
             "An empty corridor with a closed door and no people."]
    chunks = [ChunkDescription(i, i * 3.0, i * 3.0 + 3.0, EventType.FIGHT, t) for i, t in enumerate(texts)]
    scores = tiny_scorer.score_consecutive_pairs(texts[:-1], texts[1:])
    threshold = (scores[0] + scores[1]) / 2  # data-driven split point between the two pairs
    groups = ChunkMerger(MergingConfig(similarity_threshold=threshold, **TINY), tiny_scorer).merge(chunks)
    assert [[c.chunk_index for c in g.chunks] for g in groups] == [[0, 1], [2]]


def test_cli_entrypoint_end_to_end(tmp_path, tiny_scorer):
    evidence = tmp_path / "evidence"
    write_video(evidence / "zone-a/clip.mp4", 6.0, 25)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([{"event_id": "evt-cli", "event_type": "fight", "is_fight": True, "is_fall": False,
                                 "is_abandoned_object": False, "clip_path": "zone-a/clip.mp4",
                                 "zone_id": "zone-a"}]), encoding="utf-8")
    with FakeVLLMServer() as server:
        env_file = tmp_path / ".env"
        env_file.write_text("\n".join([
            "QUEUE_MODE=local_json", f"LOCAL_JOBS_FILE={jobs}", f"LOCAL_DLQ_FILE={tmp_path / 'dlq.jsonl'}",
            "RESULT_SENDER_MODE=local_file", f"LOCAL_RESULTS_DIR={tmp_path / 'results'}",
            f"SHARED_STORAGE_ROOT={evidence}", f"VLLM_BASE_URL={server.base_url}",
            "VISION_MODEL_NAME=Qwen/Qwen3-VL-8B-Instruct", "ENABLE_THINKING=false",
            "BERTSCORE_MODEL_TYPE=prajjwal1/bert-tiny", "BERTSCORE_NUM_LAYERS=2",
            "BERTSCORE_RESCALE_WITH_BASELINE=false", "HEALTH_POLL_INTERVAL_S=0.1", "LOG_FORMAT=json",
        ]), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("VLLM_", "QUEUE_", "BERTSCORE_"))}
        proc = subprocess.run([sys.executable, "-m", "src.main", "--env-file", str(env_file)], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    result = json.loads((tmp_path / "results" / "evt-cli.json").read_text(encoding="utf-8"))
    assert result["status"] == "ok" and result["metadata"]["total_chunks"] == 2
    log_lines = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    assert any(line["msg"] == "BERTScore preloaded" for line in log_lines)
    assert any(line["msg"] == "chunks merged" for line in log_lines)
