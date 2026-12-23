"""Layer 9 - ChunkMerger with MockSimilarityScorer (L9-TC-01 .. L9-TC-06) + BertScoreCpuScorer wiring."""
import sys
import types

import pytest

from src.config.worker_config import MergingConfig
from src.domain.enums import EventType
from src.domain.models import ChunkDescription
from src.merging import BertScoreCpuScorer, ChunkMerger
from tests.mocks import MockSimilarityScorer

F, A, N = EventType.FIGHT, EventType.FALL, EventType.NORMAL_SCENE


def _chunks(types_):
    return [ChunkDescription(i, i * 3.0, (i + 1) * 3.0, t, f"d{i}") for i, t in enumerate(types_)]


def _merge(types_, scores, **cfg):
    scorer = MockSimilarityScorer(scores)
    return ChunkMerger(MergingConfig(**cfg), scorer).merge(_chunks(types_)), scorer


def _shape(groups):
    return [[c.chunk_index for c in g.chunks] for g in groups]


def test_l9_tc01_early_return_without_scoring():
    scorer = MockSimilarityScorer([])
    merger = ChunkMerger(MergingConfig(), scorer)
    assert merger.merge([]) == []
    one = merger.merge(_chunks([F]))
    assert _shape(one) == [[0]] and one[0].pairwise_f1_scores == [] and scorer.calls == []


def test_l9_tc02_reference_example():
    # pairs: 0-1 = 0.86 (same type), 1-2 type change, 2-3 = 0.81, 3-4 = 0.47
    groups, scorer = _merge([F, F, A, A, A], [0.86, 0.95, 0.81, 0.47], similarity_threshold=0.65)
    assert _shape(groups) == [[0, 1], [2, 3], [4]]
    assert [(g.start_s, g.end_s) for g in groups] == [(0.0, 6.0), (6.0, 12.0), (12.0, 15.0)]
    assert [g.group_index for g in groups] == [0, 1, 2]
    assert groups[0].pairwise_f1_scores == [0.86] and groups[1].pairwise_f1_scores == [0.81]
    assert len(scorer.calls) == 1  # one batch call
    assert scorer.calls[0] == (["d0", "d1", "d2", "d3"], ["d1", "d2", "d3", "d4"])


def test_l9_tc03_threshold_inclusive():
    groups, _ = _merge([F, F], [0.30])
    assert _shape(groups) == [[0, 1]]


def test_l9_tc04_just_below_threshold_splits():
    groups, _ = _merge([F, F], [0.299])
    assert _shape(groups) == [[0], [1]]


def test_l9_three_phase_event_type_split_with_rescaled_scores():
    # Realistic rescaled BERTScore F1 (0.32..0.45) across a normal -> fight -> normal clip
    groups, _ = _merge([N, N, F, F, F, N, N], [0.36, 0.42, 0.34, 0.38, 0.41, 0.33])
    assert _shape(groups) == [[0, 1], [2, 3, 4], [5, 6]]
    assert [g.event_type for g in groups] == [N, F, N]


def test_l9_tc05_type_change_always_splits():
    groups, _ = _merge([F, N], [0.95])
    assert _shape(groups) == [[0], [1]]


def test_l9_tc06_max_chunks_per_group():
    groups, _ = _merge([F] * 4, [0.9, 0.9, 0.9], max_chunks_per_group=2)
    assert _shape(groups) == [[0, 1], [2, 3]]


def test_custom_threshold_and_all_merge():
    groups, _ = _merge([F] * 5, [0.5, 0.5, 0.5, 0.5], similarity_threshold=0.4)
    assert _shape(groups) == [[0, 1, 2, 3, 4]] and groups[0].chunk_count == 5


def test_untimed_and_nan_scores():
    chunks = [ChunkDescription(i, None, None, F, f"d{i}") for i in range(2)]
    groups = ChunkMerger(MergingConfig(), MockSimilarityScorer([float("nan")])).merge(chunks)
    assert _shape(groups) == [[0], [1]] and groups[0].start_s is None


def test_scorer_returning_wrong_length_is_detected():
    with pytest.raises(ValueError):
        ChunkMerger(MergingConfig(), MockSimilarityScorer([0.9])).merge(_chunks([F, F, F]))


def test_l9_tc07_bertscore_scorer_preloads_once_on_cpu(monkeypatch):
    created = []

    class FakeTensor(list):
        def tolist(self):
            return list(self)

    class FakeBERTScorer:
        def __init__(self, **kwargs):
            created.append(kwargs)

        def score(self, cands, refs, batch_size=None):
            return None, None, FakeTensor([0.7] * len(cands))

    fake_module = types.SimpleNamespace(BERTScorer=FakeBERTScorer)
    monkeypatch.setitem(sys.modules, "bert_score", fake_module)
    try:
        import torch  # noqa: F401
    except ImportError:  # keep this unit test runnable without torch installed
        import contextlib
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(
            no_grad=contextlib.nullcontext, set_num_threads=lambda n: None))
    scorer = BertScoreCpuScorer(MergingConfig(bertscore_model_type="tiny", bertscore_num_layers=2))
    assert created == [{"lang": "en", "device": "cpu", "rescale_with_baseline": True, "batch_size": 16,
                        "model_type": "tiny", "num_layers": 2}]
    assert scorer.score_consecutive_pairs(["a", "b"], ["b", "c"]) == [0.7, 0.7]
    assert scorer.score_consecutive_pairs([], []) == []
    assert len(created) == 1  # loaded once, reused for every call
    with pytest.raises(ValueError):
        scorer.score_consecutive_pairs(["a"], [])
