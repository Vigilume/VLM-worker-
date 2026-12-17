"""MockSimilarityScorer - returns scripted pairwise F1 scores."""
from __future__ import annotations

from typing import Optional, Sequence

from src.merging.scorer import SimilarityScorer


class MockSimilarityScorer(SimilarityScorer):
    def __init__(self, scripted_scores: Optional[Sequence[float]] = None, default: float = 0.9) -> None:
        self.scripted_scores = list(scripted_scores) if scripted_scores is not None else None
        self.default = default
        self.calls: list[tuple[list[str], list[str]]] = []

    def score_consecutive_pairs(self, candidates: list[str], references: list[str]) -> list[float]:
        self.calls.append((list(candidates), list(references)))
        if self.scripted_scores is None:
            return [self.default] * len(candidates)
        return list(self.scripted_scores[: len(candidates)])
