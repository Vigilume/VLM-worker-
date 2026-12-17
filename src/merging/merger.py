"""Layer 9 - Semantic Chunk Merging (consecutive chunks, same event_type AND F1 >= threshold)."""
from __future__ import annotations

import logging
import math

from ..config.worker_config import MergingConfig
from ..domain.models import ChunkDescription, ChunkGroup
from .scorer import SimilarityScorer

log = logging.getLogger(__name__)


class ChunkMerger:
    def __init__(self, config: MergingConfig, scorer: SimilarityScorer) -> None:
        self.config = config
        self.scorer = scorer

    def merge(self, chunks: list[ChunkDescription]) -> list[ChunkGroup]:
        chunks = sorted(chunks, key=lambda c: c.chunk_index)
        if not chunks:
            return []
        if len(chunks) == 1:  # early return: no BERTScore compute
            return [self.build_group(0, chunks, [])]

        candidates = [c.description for c in chunks[:-1]]
        references = [c.description for c in chunks[1:]]
        scores = self.scorer.score_consecutive_pairs(candidates, references)  # one CPU batch call
        if len(scores) != len(chunks) - 1:
            raise ValueError(f"Scorer returned {len(scores)} scores for {len(chunks) - 1} pairs")

        groups: list[ChunkGroup] = []
        current = [chunks[0]]
        current_scores: list[float] = []
        for i, score in enumerate(scores):
            nxt = chunks[i + 1]
            if self.should_merge(chunks[i], nxt, score, len(current)):
                current.append(nxt)
                current_scores.append(float(score))
            else:
                groups.append(self.build_group(len(groups), current, current_scores))
                current, current_scores = [nxt], []
        groups.append(self.build_group(len(groups), current, current_scores))
        log.info("chunks merged", extra={"chunks": len(chunks), "groups": len(groups),
                                         "pair_scores": [round(s, 3) for s in scores],
                                         "threshold": self.config.similarity_threshold})
        return groups

    def should_merge(self, prev: ChunkDescription, curr: ChunkDescription, f1: float, group_len: int) -> bool:
        if prev.event_type != curr.event_type:
            return False
        if f1 is None or not math.isfinite(f1) or f1 < self.config.similarity_threshold:
            return False
        cap = self.config.max_chunks_per_group
        return cap is None or group_len < cap

    @staticmethod
    def build_group(index: int, group_chunks: list[ChunkDescription], scores: list[float]) -> ChunkGroup:
        return ChunkGroup(
            group_index=index, event_type=group_chunks[0].event_type,
            start_s=group_chunks[0].start_s, end_s=group_chunks[-1].end_s,
            chunks=list(group_chunks), pairwise_f1_scores=list(scores),
        )
