"""Layer 11 - OutputAssembler + OutputValidator (L11-TC-01 .. L11-TC-07)."""
import json

import pytest

from src.domain.enums import EventType, OutputStatus
from src.domain.models import (
    ChunkDescription,
    ChunkGroup,
    ChunkSummary,
    GroupSummary,
    ProcessingMetadata,
    SegmentSummary,
    VLMInput,
    VLMOutput,
)
from src.output import OutputAssembler, build_model_version, utc_now_iso
from src.validation.output_validator import OutputValidator

JOB = VLMInput(event_id="evt-1", event_type=EventType.FIGHT, is_fight=True, is_fall=False,
               is_abandoned_object=False, clip_path="c.mp4", zone_id="zone-lobby-01")
ASM = OutputAssembler("qwen3-vl-8b-instruct:v1")
VAL = OutputValidator()


def _meta(**kw):
    base = dict(vision_provider="VLLM", vision_model="Qwen/Qwen3-VL-8B-Instruct", summary_provider="VLLM",
                summary_model="Qwen/Qwen3-VL-8B-Instruct", prompt_version="v1", clip_duration_s=15.0, total_chunks=5,
                merged_groups=3, merge_threshold=0.65, total_prompt_tokens=100, total_completion_tokens=10,
                total_latency_ms=55.0, total_estimated_cost_usd=0.001, processed_at_utc=utc_now_iso())
    base.update(kw)
    return ProcessingMetadata(**base)


def _groups_and_summaries(spans, timed=True):
    groups, summaries, idx = [], [], 0
    for g, size in enumerate(spans):
        chunks = [ChunkDescription(idx + k, (idx + k) * 3.0 if timed else None, (idx + k + 1) * 3.0 if timed else None,
                                   EventType.FIGHT, f"chunk {idx + k}") for k in range(size)]
        idx += size
        group = ChunkGroup(g, EventType.FIGHT, chunks[0].start_s, chunks[-1].end_s, chunks)
        groups.append(group)
        summaries.append(GroupSummary(g, EventType.FIGHT, group.start_s, group.end_s, size, f"summary {g}", size > 1))
    return groups, summaries


def test_l11_tc01_three_timed_segments_five_chunks():
    groups, summaries = _groups_and_summaries([2, 2, 1])
    out = ASM.build_success(JOB, groups, summaries, _meta())
    assert out.status is OutputStatus.OK and out.error is None
    assert out.description == "[0.0s - 6.0s] summary 0\n[6.0s - 12.0s] summary 1\n[12.0s - 15.0s] summary 2"
    assert [s.group_index for s in out.segments] == [0, 1, 2]
    assert [(c.chunk_index, c.group_index) for c in out.chunks] == [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2)]
    assert out.zone_id == "zone-lobby-01" and out.is_fight and not out.is_fall and not out.is_abandoned_object
    assert VAL.validate(out, "evt-1", EventType.FIGHT) is out


def test_l11_tc02_untimed_description_has_no_prefix():
    groups, summaries = _groups_and_summaries([1], timed=False)
    out = ASM.build_success(JOB, groups, summaries, _meta(total_chunks=1, merged_groups=1, clip_duration_s=None))
    assert out.description == "summary 0" and "None" not in out.description
    assert VAL.validate(out, "evt-1", EventType.FIGHT).status is OutputStatus.OK


def test_l11_tc03_domain_error_shape():
    out = ASM.build_error("evt-1", "Clip file not found: x.mp4", _meta(total_chunks=0, merged_groups=0), EventType.FALL, "z")
    assert out.status is OutputStatus.ERROR and out.description is None and out.segments == [] and out.chunks == []
    assert not out.is_fight and not out.is_fall and not out.is_abandoned_object
    assert out.error == "Clip file not found: x.mp4"
    assert VAL.validate(out, "evt-1", EventType.FALL) is out


def _bad_ok(**over):
    groups, summaries = _groups_and_summaries([2, 1])
    good = ASM.build_success(JOB, groups, summaries, _meta(total_chunks=3, merged_groups=2))
    return good.model_copy(update=over)


@pytest.mark.parametrize("over, fragment", [
    ({"description": ""}, "description"),
    ({"segments": []}, "segments"),
    ({"chunks": []}, "chunks"),
    ({"error": "oops"}, "error=null"),
])
def test_l11_tc04_ok_contract_bugs_become_safe_error(over, fragment):
    fixed = VAL.validate(_bad_ok(**over), "evt-1", EventType.FIGHT)
    assert fixed.status is OutputStatus.ERROR and fragment in fixed.error
    assert fixed.error.startswith("Internal output contract violation")
    assert fixed.segments == [] and not fixed.is_fight


def test_l11_tc05_event_id_mismatch_uses_original_id():
    fixed = VAL.validate(_bad_ok(event_id="other-id"), "evt-1", EventType.FIGHT)
    assert fixed.event_id == "evt-1" and fixed.status is OutputStatus.ERROR and "mismatch" in fixed.error


def test_other_invariants_detected():
    seg = SegmentSummary(group_index=5, event_type=EventType.FIGHT, chunk_count=1, summary_text="x",
                         was_summarized_by_llm=False)
    assert VAL.validate(_bad_ok(segments=[seg]), "evt-1", EventType.FIGHT).status is OutputStatus.ERROR
    bad_chunk = ChunkSummary(chunk_index=0, group_index=9, event_type=EventType.FIGHT, description="x")
    assert VAL.validate(_bad_ok(chunks=[bad_chunk]), "evt-1", EventType.FIGHT).status is OutputStatus.ERROR
    err = ASM.build_error("evt-1", "x", _meta()).model_copy(update={"is_fight": True})
    assert "is_fight" in VAL.validate(err, "evt-1", EventType.NORMAL_SCENE).error
    err_ab = ASM.build_error("evt-1", "x", _meta()).model_copy(update={"is_abandoned_object": True})
    assert "is_abandoned_object" in VAL.validate(err_ab, "evt-1", EventType.NORMAL_SCENE).error
    assert VAL.validate(_bad_ok(event_type=EventType.FALL), "evt-1", EventType.FIGHT).status is OutputStatus.ERROR


def test_l11_tc06_metadata_totals_come_from_engine_sums():
    meta = _meta(total_prompt_tokens=33_000 + 1_200, total_completion_tokens=600 + 80, total_estimated_cost_usd=0.00042)
    groups, summaries = _groups_and_summaries([2, 2, 1])
    out = ASM.build_success(JOB, groups, summaries, meta)
    assert out.metadata.total_prompt_tokens == 34_200 and out.metadata.total_completion_tokens == 680


def test_l11_tc07_json_serialization_is_strict_utf8():
    groups, summaries = _groups_and_summaries([1])
    out = ASM.build_success(JOB, groups, summaries, _meta(total_chunks=1, merged_groups=1))
    data = json.loads(out.model_dump_json().encode("utf-8"))
    assert data["metadata"]["processed_at_utc"].endswith("Z") and "NaN" not in out.model_dump_json()
    with pytest.raises(Exception):
        _meta(total_latency_ms=float("nan"))  # NaN rejected at model level


def test_model_version_composition():
    assert build_model_version("Qwen/Qwen3.5-27B", "gemini-2.5-flash", "v1") == "qwen3.5-27b+gemini-2.5-flash:v1"
    assert build_model_version("Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-8B-Instruct", "v1") == "qwen3-vl-8b-instruct:v1"


def test_output_models_are_frozen_and_forbid_extra():
    out = ASM.build_error("e", "x", _meta())
    with pytest.raises(Exception):
        out.error = "changed"
    with pytest.raises(Exception):
        VLMOutput(**{**out.model_dump(), "unexpected": 1})
