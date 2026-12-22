"""Layer 11 - OutputValidator: last contract gate before Layer 12.

A violation means a worker bug. It is logged loudly and the payload is replaced by a
safe, valid ``status="error"`` VLMOutput so Layer 12 never publishes an invalid result.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

from ..domain.enums import EventType, OutputStatus
from ..domain.exceptions import OutputContractError
from ..domain.models import VLMOutput

log = logging.getLogger(__name__)


class OutputValidator:
    def validate(self, output: VLMOutput, expected_event_id: str, expected_event_type: Optional[EventType] = None) -> VLMOutput:
        try:
            self.check_status_invariants(output, expected_event_id, expected_event_type)
            output.model_dump_json()  # must serialize to strict JSON
            return output
        except OutputContractError as exc:
            log.error("internal output contract violation", extra={"event_id": expected_event_id, "reason": exc.reason})
            return self.build_safe_fallback_error(output, expected_event_id, expected_event_type, exc.reason)
        except (ValueError, TypeError) as exc:
            log.error("output serialization failure", extra={"event_id": expected_event_id, "reason": str(exc)})
            return self.build_safe_fallback_error(output, expected_event_id, expected_event_type, f"serialization: {exc}")

    # ------------------------------------------------------------------ checks
    @staticmethod
    def check_status_invariants(output: VLMOutput, expected_event_id: str, expected_event_type: Optional[EventType]) -> None:
        def fail(reason: str) -> None:
            raise OutputContractError(expected_event_id, reason)

        if output.event_id != expected_event_id:
            fail(f"event_id mismatch (output={output.event_id!r}, input={expected_event_id!r})")
        if expected_event_type is not None and output.event_type != expected_event_type:
            fail(f"event_type mismatch (output={output.event_type.value}, input={expected_event_type.value})")
        if not output.model_version or not output.model_version.strip():
            fail("model_version is empty")
        meta = output.metadata
        for name in ("total_latency_ms", "total_estimated_cost_usd", "merge_threshold"):
            value = getattr(meta, name)
            if not math.isfinite(value) or value < 0:
                fail(f"metadata.{name} must be a finite number >= 0")

        if output.status is OutputStatus.OK:
            if not output.description or not output.description.strip():
                fail("status=ok requires a non-empty description")
            if not output.segments:
                fail("status=ok requires non-empty segments")
            if not output.chunks:
                fail("status=ok requires non-empty chunks")
            if output.error is not None:
                fail("status=ok requires error=null")
            for pos, seg in enumerate(output.segments):
                if seg.group_index != pos:
                    fail(f"segments must be ordered by group_index (position {pos} has {seg.group_index})")
                if seg.start_s is not None and seg.end_s is not None and seg.end_s < seg.start_s:
                    fail(f"segment {pos} ends before it starts")
            indices = [c.chunk_index for c in output.chunks]
            if indices != sorted(set(indices)):
                fail("chunks must have unique, ascending chunk_index values")
            for chunk in output.chunks:
                if chunk.group_index >= len(output.segments):
                    fail(f"chunk {chunk.chunk_index} references missing group {chunk.group_index}")
            if sum(s.chunk_count for s in output.segments) != len(output.chunks):
                fail("sum of segments[].chunk_count must equal len(chunks)")
            if meta.total_chunks != len(output.chunks) or meta.merged_groups != len(output.segments):
                fail("metadata.total_chunks/merged_groups disagree with chunks/segments")
        else:
            if output.description is not None:
                fail("status=error requires description=null")
            if output.segments or output.chunks:
                fail("status=error requires empty segments and chunks")
            if output.is_fight or output.is_fall or output.is_abandoned_object:
                fail("status=error requires is_fight=false, is_fall=false, and is_abandoned_object=false")
            if not output.error or not output.error.strip():
                fail("status=error requires a non-empty error")

    @staticmethod
    def build_safe_fallback_error(
        output: VLMOutput, expected_event_id: str, expected_event_type: Optional[EventType], reason: str,
    ) -> VLMOutput:
        return VLMOutput(
            event_id=expected_event_id,
            event_type=expected_event_type or output.event_type,
            zone_id=output.zone_id,
            is_fight=False, is_fall=False, is_abandoned_object=False, status=OutputStatus.ERROR,
            description=None, segments=[], chunks=[],
            model_version=output.model_version.strip() or "unknown",
            error=f"Internal output contract violation: {reason}",
            metadata=output.metadata,
        )
