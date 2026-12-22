"""Layer 8 (ChunkDescriptionService) and Layer 10 (GroupSummarizationService)."""
import pytest

from src.config.worker_config import SummarizationConfig
from src.domain.enums import EventType
from src.domain.exceptions import ChunkDescriptionError, GroupSummarizationError, InferenceInfraError, UnknownEventTypeError
from src.domain.models import ChunkDescription, ChunkGroup, MediaChunk, VLMInput
from src.prompts import PromptFactory
from src.services import ChunkDescriptionService, GroupSummarizationService
from src.services.describer import parse_chunk_response
from src.services.text_cleaning import clean_model_text
from tests.mocks import MockInferenceClient

JOB = VLMInput(event_id="evt-9", event_type=EventType.FIGHT, is_fight=True, is_fall=False,
               is_abandoned_object=False, clip_path="c.mp4", zone_id="zone-1")


def _chunks(n, timed=True, frames=24):
    return [MediaChunk(i, i * 3.0 if timed else None, (i + 1) * 3.0 if timed else None, [b"j"] * frames) for i in range(n)]


class CountingFactory(PromptFactory):
    def __init__(self):
        super().__init__()
        self.chunk_lookups = 0

    def get_chunk_builder(self, event_type):
        self.chunk_lookups += 1
        return super().get_chunk_builder(event_type)


# ------------------------------------------------------------------ Layer 8
async def test_l8_tc01_36_chunks_sequential_prompt_built_once():
    factory, client = CountingFactory(), MockInferenceClient()
    out = await ChunkDescriptionService(factory, client).describe_all(_chunks(36), JOB)
    assert factory.chunk_lookups == 1
    assert len(client.vision_calls) == 36
    assert len({id(p) for _, p in client.vision_calls}) == 1  # the same PromptSpec object reused
    assert [d.chunk_index for d in out] == list(range(36))
    assert [(d.start_s, d.end_s) for d in out][:2] == [(0.0, 3.0), (3.0, 6.0)]
    assert all(d.event_type is EventType.FIGHT for d in out)


async def test_l8_tc02_single_untimed_chunk():
    client = MockInferenceClient()
    out = await ChunkDescriptionService(PromptFactory(), client).describe_all(_chunks(1, timed=False, frames=6), JOB)
    assert len(out) == 1 and out[0].start_s is None and out[0].end_s is None and client.vision_calls[0][0] == 6


async def test_l8_tc03_fail_fast_on_infra_error():
    script = ["ok"] * 17 + [InferenceInfraError("VLLM", "503")] + ["ok"] * 20
    client = MockInferenceClient(vision_script=script)
    with pytest.raises(InferenceInfraError):
        await ChunkDescriptionService(PromptFactory(), client).describe_all(_chunks(36), JOB)
    assert len(client.vision_calls) == 18  # chunks 18..35 never called


async def test_l8_tc04_empty_description_is_domain_error():
    client = MockInferenceClient(vision_script=["a", "b", "c", "d", "e", "   ", "g"])
    with pytest.raises(ChunkDescriptionError) as info:
        await ChunkDescriptionService(PromptFactory(), client).describe_all(_chunks(7), JOB)
    assert (info.value.event_id, info.value.chunk_index) == ("evt-9", 5)
    assert len(client.vision_calls) == 6


async def test_l8_tc05_metrics_preserved():
    client = MockInferenceClient(thinking_text="reasoning", prompt_tokens=11_000, completion_tokens=70)
    out = await ChunkDescriptionService(PromptFactory(), client).describe_all(_chunks(2), JOB)
    d = out[0]
    assert (d.thinking_text, d.prompt_tokens, d.completion_tokens, d.latency_ms) == ("reasoning", 11_000, 70, 12.5)
    assert d.estimated_cost_usd == 0.0


async def test_l8_empty_chunk_list_and_unknown_event_type():
    with pytest.raises(ChunkDescriptionError):
        await ChunkDescriptionService(PromptFactory(), MockInferenceClient()).describe_all([], JOB)
    factory = PromptFactory()
    factory._chunk_registry.clear()
    with pytest.raises(UnknownEventTypeError) as info:
        await ChunkDescriptionService(factory, MockInferenceClient()).describe_all(_chunks(1), JOB)
    assert info.value.event_id == "evt-9"


@pytest.mark.parametrize("raw, default_type, expected_type, expected_desc", [
    ('{"event_type": "normal_scene", "description": "People walk calmly."}', EventType.FIGHT,
     EventType.NORMAL_SCENE, "People walk calmly."),
    ('{"event_type": "normal", "description": "Empty hallway."}', EventType.FIGHT,
     EventType.NORMAL_SCENE, "Empty hallway."),
    ('```json\n{"event_type": "fight", "description": "Two people shove each other."}\n```', EventType.FIGHT,
     EventType.FIGHT, "Two people shove each other."),
    ('<think>checking frames</think>{"event_type": "fall", "description": "A person collapses."}', EventType.FALL,
     EventType.FALL, "A person collapses."),
    ('{"description": "A handbag sits unattended on a bench.", "event_type": "abandoned_object"}',
     EventType.NORMAL_SCENE, EventType.ABANDONED_OBJECT, "A handbag sits unattended on a bench."),
    ('{"description": "Suitcase left alone.", "event_type": "abandoned"}',
     EventType.ABANDONED_OBJECT, EventType.ABANDONED_OBJECT, "Suitcase left alone."),
    ('{"event_type": "unknown_label", "description": "Someone runs."}', EventType.FIGHT,
     EventType.FIGHT, "Someone runs."),
    ("Plain text without JSON wrapper.", EventType.FIGHT,
     EventType.FIGHT, "Plain text without JSON wrapper."),
    ('{"event_type": "fight", "description": "   "}', EventType.FIGHT,
     EventType.FIGHT, ""),
])
def test_parse_chunk_response(raw, default_type, expected_type, expected_desc):
    assert parse_chunk_response(raw, default_type) == (expected_type, expected_desc)


async def test_l8_per_chunk_event_type_parsed_from_json():
    script = [
        '{"event_type": "normal_scene", "description": "People stand near the counter."}',
        '{"event_type": "fight", "description": "Two people punch each other."}',
        '{"event_type": "normal_scene", "description": "Bystanders separate them and walk away."}',
    ]
    client = MockInferenceClient(vision_script=script)
    out = await ChunkDescriptionService(PromptFactory(), client).describe_all(_chunks(3), JOB)
    assert [d.event_type for d in out] == [EventType.NORMAL_SCENE, EventType.FIGHT, EventType.NORMAL_SCENE]
    assert [d.description for d in out] == [
        "People stand near the counter.",
        "Two people punch each other.",
        "Bystanders separate them and walk away.",
    ]


async def test_l8_empty_json_description_is_domain_error():
    client = MockInferenceClient(vision_script=['{"event_type": "fight", "description": "  "}'])
    with pytest.raises(ChunkDescriptionError):
        await ChunkDescriptionService(PromptFactory(), client).describe_all(_chunks(1), JOB)


@pytest.mark.parametrize("raw, clean", [
    ("  Two people argue.  ", "Two people argue."),
    ("Description: Two people argue.", "Two people argue."),
    ("**Two** people\n- argue\n- shove", "Two people argue shove"),
    ('"Quoted text."', "Quoted text."),
    ("[0.0s - 3.0s] A man walks.", "A man walks."),
    ("<think>x</think>A man walks.", "A man walks."),
    ("", ""),
])
def test_clean_model_text(raw, clean):
    assert clean_model_text(raw) == clean


# ------------------------------------------------------------------ Layer 10
def _groups(sizes, timed=True):
    groups, idx = [], 0
    for g, size in enumerate(sizes):
        chunks = [ChunkDescription(idx + k, (idx + k) * 3.0 if timed else None, (idx + k + 1) * 3.0 if timed else None,
                                   EventType.FIGHT, f"desc {idx + k}", prompt_tokens=100, completion_tokens=10,
                                   estimated_cost_usd=0.001) for k in range(size)]
        idx += size
        groups.append(ChunkGroup(g, EventType.FIGHT, chunks[0].start_s, chunks[-1].end_s, chunks))
    return groups


async def test_l10_tc01_single_chunk_groups_pass_through():
    client = MockInferenceClient()
    out = await GroupSummarizationService(SummarizationConfig(), PromptFactory(), client).summarize_all(_groups([2, 2, 1]), JOB)
    assert len(client.text_calls) == 2
    assert [s.was_summarized_by_llm for s in out] == [True, True, False]
    last = out[2]
    assert last.summary_text == "desc 4" and (last.prompt_tokens, last.estimated_cost_usd, last.latency_ms) == (0, 0.0, 0.0)
    assert (out[0].start_s, out[0].end_s, out[0].chunk_count) == (0.0, 6.0, 2)


async def test_l10_tc02_force_single_chunk_summaries():
    client = MockInferenceClient()
    svc = GroupSummarizationService(SummarizationConfig(summarize_single_chunk_groups=True), PromptFactory(), client)
    out = await svc.summarize_all(_groups([2, 2, 1]), JOB)
    assert len(client.text_calls) == 3 and all(s.was_summarized_by_llm for s in out)


async def test_l10_tc05_fail_fast_on_infra_error():
    client = MockInferenceClient(text_script=["ok", InferenceInfraError("GEMINI", "429"), "never"])
    svc = GroupSummarizationService(SummarizationConfig(), PromptFactory(), client)
    with pytest.raises(InferenceInfraError):
        await svc.summarize_all(_groups([2, 2, 2]), JOB)
    assert len(client.text_calls) == 2


async def test_l10_tc06_empty_summary_is_domain_error():
    client = MockInferenceClient(text_script=["  "])
    svc = GroupSummarizationService(SummarizationConfig(), PromptFactory(), client)
    with pytest.raises(GroupSummarizationError) as info:
        await svc.summarize_all(_groups([2]), JOB)
    assert (info.value.event_id, info.value.group_index) == ("evt-9", 0)


async def test_l10_empty_groups_and_prompt_content():
    client = MockInferenceClient()
    svc = GroupSummarizationService(SummarizationConfig(), PromptFactory(), client)
    with pytest.raises(GroupSummarizationError):
        await svc.summarize_all([], JOB)
    await svc.summarize_all(_groups([3]), JOB)
    prompt = client.text_calls[0].user_prompt
    assert "desc 0" in prompt and "desc 2" in prompt and "zone-1" in prompt
