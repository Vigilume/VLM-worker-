"""SimilarityScorer interface and the startup-preloaded CPU BERTScore implementation."""
from __future__ import annotations

import abc
import logging
import time

from ..config.worker_config import MergingConfig

log = logging.getLogger(__name__)


class SimilarityScorer(abc.ABC):
    @abc.abstractmethod
    def score_consecutive_pairs(self, candidates: list[str], references: list[str]) -> list[float]:
        """Return one F1 score per (candidate, reference) pair."""


class BertScoreCpuScorer(SimilarityScorer):
    """Loads BERTScorer ONCE at worker startup on CPU so vLLM keeps 100% of the GPU.

    ``rescale_with_baseline=True`` (default) maps raw BERTScore F1 (often 0.83+ even for
    unrelated English sentences) onto a rescaled scale where thresholds around 0.30 separate
    continuous activity from scene shifts without requiring near-identical wording.
    """

    def __init__(self, config: MergingConfig) -> None:
        self.config = config
        if config.device.lower() != "cpu":
            log.warning("BERTSCORE_DEVICE is not 'cpu'; BERTScore will compete with vLLM for GPU memory",
                        extra={"device": config.device})
        try:
            import torch
            from bert_score import BERTScorer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "BERTScore merging needs 'bert-score' and 'torch' installed "
                "(pip install -r requirements-bertscore.txt)") from exc
        if config.num_threads:
            torch.set_num_threads(config.num_threads)
        kwargs = dict(lang=config.bertscore_lang, device=config.device,
                      rescale_with_baseline=config.rescale_with_baseline, batch_size=config.batch_size)
        if config.bertscore_model_type:
            kwargs["model_type"] = config.bertscore_model_type
        if config.bertscore_num_layers:
            kwargs["num_layers"] = config.bertscore_num_layers
        start = time.perf_counter()
        self.scorer = BERTScorer(**kwargs)
        self._torch = torch
        log.info("BERTScore preloaded", extra={"model_type": getattr(self.scorer, "model_type", None),
                                               "device": config.device,
                                               "rescale_with_baseline": config.rescale_with_baseline,
                                               "load_ms": round((time.perf_counter() - start) * 1000, 1)})

    def score_consecutive_pairs(self, candidates: list[str], references: list[str]) -> list[float]:
        if len(candidates) != len(references):
            raise ValueError("candidates and references must have the same length")
        if not candidates:
            return []
        with self._torch.no_grad():
            _, _, f1 = self.scorer.score(candidates, references, batch_size=self.config.batch_size)
        return [float(x) for x in f1.tolist()]
