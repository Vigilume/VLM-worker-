"""Layer 5 - PromptFactory, event heads, GroupSummaryPromptBuilder (L5-TC-01 .. L5-TC-06)."""
import pytest

from src.domain.enums import EventType, PromptKind
from src.domain.exceptions import PromptBuildError, UnknownEventTypeError
from src.domain.models import ChunkDescription, ChunkGroup, VLMInput
from src.prompts import FIXED_SUMMARY_SYSTEM_PROMPT, FIXED_VISION_SYSTEM_PROMPT, PROMPT_VERSION, PromptFactory

F = PromptFactory()


def _job(event_type, zone_id):
    clip = "c.mp4"
    return VLMInput(
        event_id="e", event_type=event_type,
        is_fight=event_type is EventType.FIGHT,
        is_fall=event_type is EventType.FALL,
        is_abandoned_object=event_type is EventType.ABANDONED_OBJECT,
        clip_path=clip, zone_id=zone_id,
    )


def test_l5_tc01_fight_with_zone():
    spec = F.get_chunk_builder(EventType.FIGHT).build(_job(EventType.FIGHT, "zone-lobby-01"))
    assert spec.prompt_kind is PromptKind.CHUNK_DESCRIPTION
    assert spec.system_prompt == FIXED_VISION_SYSTEM_PROMPT
    assert "zone-lobby-01" in spec.user_prompt and "fight" in spec.user_prompt.lower()
    assert spec.prompt_version == PROMPT_VERSION == "v2"
    assert '"event_type"' in spec.user_prompt and '"normal_scene"' in spec.user_prompt


@pytest.mark.parametrize("event_type", [EventType.FALL, EventType.ABANDONED_OBJECT, EventType.NORMAL_SCENE])
def test_l5_tc02_no_zone_no_none_literal(event_type):
    spec = F.get_chunk_builder(event_type).build(_job(event_type, None))
    assert "None" not in spec.user_prompt and "zone" not in spec.user_prompt.lower()


def test_l5_abandoned_object_with_zone_and_description_first_key_order():
    spec = F.get_chunk_builder(EventType.ABANDONED_OBJECT).build(_job(EventType.ABANDONED_OBJECT, "zone-corridor-01"))
    assert "zone-corridor-01" in spec.user_prompt and "abandoned_object" in spec.user_prompt
    assert spec.user_prompt.index('"description"') < spec.user_prompt.index('"event_type"')


def test_l5_tc03_system_prompt_identical_across_heads():
    systems = {F.get_chunk_builder(t).build(_job(t, "z")).system_prompt for t in EventType}
    assert len(systems) == 1
    # Within one job the whole spec is identical for every chunk -> 100% prefix-cache hits
    builder = F.get_chunk_builder(EventType.FIGHT)
    assert builder.build(_job(EventType.FIGHT, "z")) == builder.build(_job(EventType.FIGHT, "z"))


def test_l5_tc04_unregistered_event_type():
    factory = PromptFactory()
    factory._chunk_registry.pop(EventType.FALL)
    with pytest.raises(UnknownEventTypeError):
        factory.get_chunk_builder(EventType.FALL)


def _group(n, timed=True, zone_desc="Person {i} walks."):
    chunks = [ChunkDescription(i, i * 3.0 if timed else None, (i + 1) * 3.0 if timed else None,
                               EventType.FIGHT, zone_desc.format(i=i)) for i in range(n)]
    return ChunkGroup(0, EventType.FIGHT, chunks[0].start_s if n else None, chunks[-1].end_s if n else None, chunks)


def test_l5_tc05_group_summary_prompt():
    spec = F.get_summary_builder().build(_group(3), "zone-lobby-01")
    assert spec.prompt_kind is PromptKind.GROUP_SUMMARY and spec.system_prompt == FIXED_SUMMARY_SYSTEM_PROMPT
    text = spec.user_prompt
    assert "fight" in text and "zone-lobby-01" in text and "0.0s to 9.0s" in text
    positions = [text.index(f"Person {i} walks.") for i in range(3)]
    assert positions == sorted(positions)


def test_group_summary_untimed_group_and_no_zone():
    spec = F.get_summary_builder().build(_group(2, timed=False), None)
    assert "Time span" not in spec.user_prompt and "None" not in spec.user_prompt


def test_l5_tc06_empty_group_rejected():
    with pytest.raises(PromptBuildError):
        F.get_summary_builder().build(ChunkGroup(0, EventType.FIGHT, None, None, []), "z")


def test_prompts_never_ask_model_for_timestamps():
    assert "no timestamps" in FIXED_VISION_SYSTEM_PROMPT.lower()
    assert "no timestamps" in FIXED_SUMMARY_SYSTEM_PROMPT.lower()
    assert "json" in FIXED_VISION_SYSTEM_PROMPT.lower() and "event_type" in FIXED_VISION_SYSTEM_PROMPT
