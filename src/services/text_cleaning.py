"""Shared cleanup for model text (Layers 8 and 10)."""
from __future__ import annotations

import re

from ..inference.base import split_thinking

_LABEL_RE = re.compile(r"^\s*(description|summary|answer|output)\s*:\s*", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"^\s*\[\s*\d+(\.\d+)?\s*s?\s*-\s*\d+(\.\d+)?\s*s?\s*\]\s*")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def clean_model_text(raw_text: str) -> str:
    """Strip leftover reasoning, labels, markdown, bullets, quotes and model-generated timestamps."""
    _, text = split_thinking(raw_text or "")
    lines = []
    for line in text.splitlines():
        line = _BULLET_RE.sub("", line)
        line = line.replace("**", "").replace("__", "").strip().lstrip("#").strip()
        if line:
            lines.append(line)
    text = " ".join(lines)
    text = _LABEL_RE.sub("", text)
    text = _TIMESTAMP_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    return text
