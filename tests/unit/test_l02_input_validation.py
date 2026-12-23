"""Layer 2 - InputValidator (L2-TC-01 .. L2-TC-08 + edge cases)."""
import json

import pytest

from src.domain.enums import EventType
from src.domain.exceptions import InputContractError, PoisonMessageError
from src.validation.input_validator import InputValidator
from tests.conftest import job_bytes, job_dict

V = InputValidator()


@pytest.mark.parametrize("event_type, flags", [
    ("fight", (True, False, False)),
    ("fall", (False, True, False)),
    ("abandoned_object", (False, False, True)),
])
def test_l2_tc01_valid_fight_or_fall_or_abandoned_with_clip(event_type, flags):
    job = V.validate(job_bytes(event_type=event_type, is_fight=flags[0], is_fall=flags[1],
                               is_abandoned_object=flags[2], clip_path="/shared/evidence/zone/evt.MP4"))
    assert job.event_type is EventType(event_type)
    assert job.clip_path == "/shared/evidence/zone/evt.MP4"
    assert (job.is_fight, job.is_fall, job.is_abandoned_object) == flags
    with pytest.raises(Exception):
        job.event_id = "changed"  # frozen


def test_l2_tc02_normal_scene_with_frames_or_clip():
    frames = V.validate(job_bytes(event_type="normal_scene", is_fight=False, clip_path=None,
                                  frame_paths=["a/1.jpg", "a/2.jpeg", "a/3.PNG"]))
    assert frames.clip_path is None and len(frames.frame_paths) == 3
    clip = V.validate(job_bytes(event_type="normal_scene", is_fight=False, clip_path="a/x.mkv", frame_paths=None))
    assert clip.clip_path == "a/x.mkv" and clip.frame_paths == []


@pytest.mark.parametrize("body", [b"", b"   ", b"{not json", b"\xff\xfe\x00", b"[1, 2, 3]", b'"text"', b"null"])
def test_l2_tc03_malformed_json_is_poison(body):
    with pytest.raises(PoisonMessageError):
        V.validate(body)


@pytest.mark.parametrize("event_id", [None, "", "   ", 123, ["x"]])
def test_l2_tc04_missing_or_blank_event_id_is_poison(event_id):
    data = job_dict(event_id=event_id)
    if event_id is None:
        data.pop("event_id")
    with pytest.raises(PoisonMessageError, match="event_id"):
        V.validate(json.dumps(data).encode())


def test_l2_tc05_unknown_event_type_is_contract_error():
    with pytest.raises(InputContractError) as info:
        V.validate(job_bytes(event_type="loitering"))
    assert info.value.event_id == "evt-1"
    assert any("event_type" in e for e in info.value.field_errors)


@pytest.mark.parametrize("over", [
    {"event_type": "fight", "clip_path": None},
    {"event_type": "fall", "is_fight": False, "is_fall": True, "clip_path": "  "},
    {"event_type": "abandoned_object", "is_fight": False, "is_abandoned_object": True, "clip_path": None},
    {"event_type": "normal_scene", "is_fight": False, "clip_path": None, "frame_paths": []},
])
def test_l2_tc06_missing_media_for_event_type(over):
    with pytest.raises(InputContractError, match="requires"):
        V.validate(job_bytes(**over))


@pytest.mark.parametrize("over", [
    {"is_fight": True, "is_fall": True},
    {"is_fight": True, "is_abandoned_object": True},
    {"is_fall": True, "is_abandoned_object": True, "is_fight": False},
    {"is_fight": True, "is_fall": True, "is_abandoned_object": True},
])
def test_l2_multiple_true_flags_rejected(over):
    with pytest.raises(InputContractError, match="at most one"):
        V.validate(job_bytes(**over))


@pytest.mark.parametrize("over", [
    {"clip_path": "../etc/passwd.mp4"},
    {"clip_path": "zone/../../secret.mp4"},
    {"clip_path": "zone\\..\\x.mp4"},
    {"clip_path": "clip.exe"},
    {"clip_path": "clip.txt"},
    {"clip_path": "clip"},
    {"event_type": "normal_scene", "clip_path": None, "frame_paths": ["ok.jpg", "../bad.jpg"]},
    {"event_type": "normal_scene", "clip_path": None, "frame_paths": ["frame.gif"]},
    {"event_type": "normal_scene", "clip_path": None, "frame_paths": ["ok.jpg", ""]},
])
def test_l2_tc07_traversal_or_bad_extension(over):
    with pytest.raises(InputContractError):
        V.validate(job_bytes(**over))


@pytest.mark.parametrize("over", [
    {"is_fight": "yes"}, {"is_fall": 1}, {"is_abandoned_object": "false"}, {"max_frames": 0},
    {"max_frames": -3}, {"max_frames": 2.5}, {"zone_id": 42}, {"frame_paths": "a.jpg"}, {"clip_path": 7},
])
def test_l2_tc08_wrong_field_types(over):
    with pytest.raises(InputContractError):
        V.validate(job_bytes(**over))


def test_contract_error_keeps_raw_data_for_echo():
    with pytest.raises(InputContractError) as info:
        V.validate(job_bytes(is_fight="yes", zone_id="zone-9"))
    assert info.value.raw_data["zone_id"] == "zone-9"


def test_unknown_extra_fields_are_ignored_for_forward_compatibility():
    job = V.validate(job_bytes(camera_vendor="acme", priority=5))
    assert not hasattr(job, "camera_vendor")


def test_whitespace_is_stripped_and_blank_zone_becomes_none():
    job = V.validate(job_bytes(event_id="  evt-9  ", zone_id="  "))
    assert job.event_id == "evt-9" and job.zone_id is None


def test_utf8_event_id_and_str_body_accepted():
    job = V.validate(json.dumps(job_dict(event_id="évt-ü")))
    assert job.event_id == "évt-ü"
