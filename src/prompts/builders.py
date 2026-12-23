"""Layer 5 - Prompt Builder.

Pass 1 (Layer 8): ``BaseChunkPromptBuilder`` + event heads, built once per job.
Pass 2 (Layer 10): ``GroupSummaryPromptBuilder``, built once per merged ChunkGroup.

The fixed system prompts always come first and never change between calls, so the
vLLM Automatic Prefix Cache is hit on every request. Timestamps are never asked
from the model: Layers 4/8/9/10/11 track them in code.
"""
from __future__ import annotations

import abc
from typing import Optional

from ..domain.enums import EventType, PromptKind
from ..domain.exceptions import PromptBuildError, UnknownEventTypeError
from ..domain.models import ChunkGroup, PromptSpec, VLMInput

PROMPT_VERSION = "v2"

FIXED_VISION_SYSTEM_PROMPT = (
    "You are a security video analyst for an intelligent surveillance system. "
    "You receive a short sequence of frames sampled in chronological order (about 8 frames per second) "
    "from one continuous CCTV segment of roughly three seconds.\n"
    "Rules:\n"
    "1. Describe only what is visible in the frames. Do not guess identities, names, intentions or anything "
    "outside the frames.\n"
    "2. Refer to people neutrally (for example 'a person in a red jacket').\n"
    "3. Focus on actions, movements and interactions, and how they change across the frames.\n"
    "4. First write the description as 1 to 3 short factual sentences in plain English. No lists, no markdown, "
    "no timestamps, no frame numbers.\n"
    "5. Then classify this specific segment's event_type based ONLY on what is visibly happening in these frames, "
    "not what might happen before or after.\n"
    "6. Return ONLY valid JSON with keys \"description\" and \"event_type\" (in that order) and no extra text."
)

FIXED_SUMMARY_SYSTEM_PROMPT = (
    "You are a security incident report writer for an intelligent surveillance system. "
    "You receive several short factual descriptions of consecutive CCTV segments that show one continuous "
    "activity. Merge them into one concise summary.\n"
    "Rules:\n"
    "1. Use only facts present in the descriptions. Do not add new details or speculation.\n"
    "2. Remove duplicate or repeated details and keep the chronological order of what happened.\n"
    "3. Write 1 to 10 sentences in plain English. No lists, no markdown, no timestamps, no segment numbers."
)


def _zone_line(zone_id: Optional[str]) -> str:
    return f"Camera zone: {zone_id}.\n" if zone_id else ""


class BaseChunkPromptBuilder(abc.ABC):
    """Template Method: fixed system prompt first, then an event-specific user head."""

    FIXED_VISION_SYSTEM_PROMPT = FIXED_VISION_SYSTEM_PROMPT
    PROMPT_VERSION = PROMPT_VERSION
    event_type: EventType

    def build(self, job: VLMInput) -> PromptSpec:
        return PromptSpec(
            prompt_kind=PromptKind.CHUNK_DESCRIPTION,
            system_prompt=self.FIXED_VISION_SYSTEM_PROMPT,
            user_prompt=self.build_user_head(job.zone_id),
            prompt_version=self.PROMPT_VERSION,
        )

    @abc.abstractmethod
    def build_user_head(self, zone_id: Optional[str]) -> str:
        """Event-specific instruction grounded with zone_id (omitted when None)."""


class FightPromptHead(BaseChunkPromptBuilder):
    event_type = EventType.FIGHT

    def build_user_head(self, zone_id: Optional[str]) -> str:
        return (
            _zone_line(zone_id)
            + "The upstream detector flagged a possible fight somewhere in this clip. "
            "Describe what the people in these frames are doing to each other: any pushing, hitting, kicking, "
            "grabbing, chasing or attempts to separate them, and how many people are involved. "
            'Set event_type to "fight" ONLY if clear physical violence or altercation is visible in these '
            'frames (punching, kicking, hitting, grappling, pushing, brawling); otherwise set event_type to '
            '"normal_scene" and describe the normal activity briefly.\n'
            'Return JSON: {"description": "...", "event_type": "fight" or "normal_scene"}'
        )


class FallPromptHead(BaseChunkPromptBuilder):
    event_type = EventType.FALL

    def build_user_head(self, zone_id: Optional[str]) -> str:
        return (
            _zone_line(zone_id)
            + "The upstream detector flagged a possible fall somewhere in this clip. "
            "Describe the posture and movement of the people in these frames: whether someone loses balance, "
            "falls, is lying on the ground, tries to get up, or receives help. "
            'Set event_type to "fall" ONLY if a person is actively falling, collapsing, or lying/collapsed on '
            'the ground in these frames; otherwise set event_type to "normal_scene" and describe the normal '
            "activity briefly.\n"
            'Return JSON: {"description": "...", "event_type": "fall" or "normal_scene"}'
        )


class AbandonedObjectPromptHead(BaseChunkPromptBuilder):
    event_type = EventType.ABANDONED_OBJECT

    def build_user_head(self, zone_id: Optional[str]) -> str:
        return (
            _zone_line(zone_id)
            + "The upstream detector flagged a possible abandoned object somewhere in this clip. "
            "Describe any bags, backpacks, handbags, suitcases, packages or items placed or left on the floor, "
            "seat or counter, whether a person leaves an item behind and walks away, or whether an owner is "
            "present nearby holding or attending to it. "
            'Set event_type to "abandoned_object" ONLY if an unattended bag, package, or object left behind '
            'without an owner nearby is visible in these frames; otherwise set event_type to "normal_scene" '
            "and describe the normal activity briefly.\n"
            'Return JSON: {"description": "...", "event_type": "abandoned_object" or "normal_scene"}'
        )


class NormalScenePromptHead(BaseChunkPromptBuilder):
    event_type = EventType.NORMAL_SCENE

    def build_user_head(self, zone_id: Optional[str]) -> str:
        return (
            _zone_line(zone_id)
            + "Describe the scene in these frames: the people present, what they are doing, "
            "and any notable objects or movements. "
            'Set event_type to "fight" if clear physical violence is visible, "fall" if someone falls or is '
            'collapsed on the ground, "abandoned_object" if an unattended bag or package is visibly left behind '
            'with no owner nearby, or "normal_scene" otherwise.\n'
            'Return JSON: {"description": "...", "event_type": "normal_scene" or "fight" or "fall" or "abandoned_object"}'
        )


def _fmt_time(value: Optional[float]) -> str:
    return f"{value:.1f}s"


class GroupSummaryPromptBuilder:
    FIXED_SUMMARY_SYSTEM_PROMPT = FIXED_SUMMARY_SYSTEM_PROMPT
    PROMPT_VERSION = PROMPT_VERSION

    def build(self, group: ChunkGroup, zone_id: Optional[str]) -> PromptSpec:
        if not group.chunks:
            raise PromptBuildError("", f"Cannot build a summary prompt for empty ChunkGroup {group.group_index}")
        lines = [f"Event type: {group.event_type.value}."]
        if zone_id:
            lines.append(f"Camera zone: {zone_id}.")
        if group.start_s is not None and group.end_s is not None:
            lines.append(f"Time span: {_fmt_time(group.start_s)} to {_fmt_time(group.end_s)} "
                         f"({group.chunk_count} consecutive segments).")
        else:
            lines.append(f"Number of segments: {group.chunk_count}.")
        lines.append("Segment descriptions in chronological order:")
        lines.append(self.format_group_descriptions(group))
        lines.append("Write the merged summary now.")
        return PromptSpec(
            prompt_kind=PromptKind.GROUP_SUMMARY,
            system_prompt=self.FIXED_SUMMARY_SYSTEM_PROMPT,
            user_prompt="\n".join(lines),
            prompt_version=self.PROMPT_VERSION,
        )

    @staticmethod
    def format_group_descriptions(group: ChunkGroup) -> str:
        return "\n".join(f"{n}. {chunk.description}" for n, chunk in enumerate(group.chunks, start=1))


class PromptFactory:
    """Registry of Pass 1 event heads + the Pass 2 summary builder."""

    def __init__(self) -> None:
        self._chunk_registry: dict[EventType, BaseChunkPromptBuilder] = {}
        self._summary_builder = GroupSummaryPromptBuilder()
        for head in (FightPromptHead(), FallPromptHead(), AbandonedObjectPromptHead(), NormalScenePromptHead()):
            self.register_chunk_head(head.event_type, head)

    def register_chunk_head(self, event_type: EventType, builder: BaseChunkPromptBuilder) -> None:
        self._chunk_registry[event_type] = builder

    def get_chunk_builder(self, event_type: EventType) -> BaseChunkPromptBuilder:
        try:
            return self._chunk_registry[event_type]
        except KeyError:
            raise UnknownEventTypeError(getattr(event_type, "value", str(event_type))) from None

    def get_summary_builder(self) -> GroupSummaryPromptBuilder:
        return self._summary_builder
