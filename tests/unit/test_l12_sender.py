"""Layer 12 - serializer, LocalFileResultSender, RabbitMQResultSender (fake channel), factory."""
import asyncio
import json

import pytest

from src.config.worker_config import SenderConfig
from src.domain.enums import EventType, ResponseSignal, ResponseType, SenderMode
from src.domain.models import ProcessingMetadata
from src.output import OutputAssembler, utc_now_iso
from src.sender import (
    LocalFileResultSender,
    RabbitMQResultSender,
    ResultSenderFactory,
    SerializationError,
    safe_filename,
    serialize_output,
)
from tests.mocks import MockResultSender

META = ProcessingMetadata(vision_provider="VLLM", vision_model="m", summary_provider="VLLM", summary_model="m",
                          prompt_version="v1", total_chunks=0, merged_groups=0, merge_threshold=0.65,
                          total_prompt_tokens=0, total_completion_tokens=0, total_latency_ms=1.0,
                          total_estimated_cost_usd=0.0, processed_at_utc=utc_now_iso())
ERR = OutputAssembler("m:v1").build_error("evt-1043", "Clip file not found", META, EventType.FALL, "zone-2")


def test_serializer_adds_response_type_in_contract_order():
    data = json.loads(serialize_output(ERR, ResponseType.DOMAIN_ERROR))
    assert list(data)[:9] == ["event_id", "event_type", "zone_id", "is_fight", "is_fall",
                              "is_abandoned_object", "status", "response_type", "description"]
    assert data["response_type"] == "domain_error" and data["status"] == "error"


def test_serializer_refuses_inconsistent_type():
    with pytest.raises(SerializationError):
        serialize_output(ERR, ResponseType.OK)


async def test_l12_tc05_local_file_sender(tmp_path):
    sender = LocalFileResultSender(SenderConfig(sender_mode=SenderMode.LOCAL_FILE, local_output_dir=tmp_path / "out"))
    receipt = await sender.send(ERR, ResponseType.INFRA_ERROR)
    path = tmp_path / "out" / "evt-1043.json"
    assert receipt.signal is ResponseSignal.PUBLISHED_ACK and receipt.destination == str(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["response_type"] == "infra_error" and receipt.payload_bytes > 0
    assert not list((tmp_path / "out").glob("*.tmp"))  # atomic write leaves no temp file


async def test_local_file_sender_serialization_failure(tmp_path):
    sender = LocalFileResultSender(SenderConfig(local_output_dir=tmp_path))
    receipt = await sender.send(ERR, ResponseType.OK)
    assert receipt.signal is ResponseSignal.SERIALIZATION_FAILED and not list(tmp_path.iterdir())


async def test_local_file_sender_write_failure_asks_for_retry(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    sender = LocalFileResultSender(SenderConfig(local_output_dir=blocker / "sub"))  # parent is a file
    receipt = await sender.send(ERR, ResponseType.DOMAIN_ERROR)
    assert receipt.signal is ResponseSignal.PUBLISH_FAILED_RETRY


def test_safe_filename():
    assert safe_filename("evt/../../etc passwd") == "evt_.._.._etc_passwd"
    assert safe_filename("...") == "event"


class FakeExchange:
    def __init__(self, behaviour="ok"):
        self.behaviour = behaviour
        self.published = []

    async def publish(self, message, routing_key, mandatory=False):
        if self.behaviour == "error":
            raise ConnectionError("broker connection lost")
        if self.behaviour == "slow":
            await asyncio.sleep(5)
        self.published.append((message, routing_key, mandatory))


class FakeChannel:
    def __init__(self, behaviour="ok"):
        self.default_exchange = FakeExchange(behaviour)
        self.is_closed = False
        self.declared = []

    async def declare_queue(self, name, passive=False):
        self.declared.append((name, passive))


@pytest.mark.parametrize("rtype", [ResponseType.DOMAIN_ERROR, ResponseType.INFRA_ERROR])
async def test_l12_tc02_tc03_rabbitmq_publishes_persistent_json(rtype):
    import aio_pika

    channel = FakeChannel()
    sender = RabbitMQResultSender(SenderConfig(), channel_provider=lambda: channel)
    receipt = await sender.send(ERR, rtype, correlation_id="corr-7")
    message, routing_key, mandatory = channel.default_exchange.published[0]
    assert receipt.signal is ResponseSignal.PUBLISHED_ACK and routing_key == "vlm.results" and mandatory
    assert message.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
    assert message.content_type == "application/json" and message.correlation_id == "corr-7"
    assert message.headers["response_type"] == rtype.value
    assert json.loads(message.body)["response_type"] == rtype.value


async def test_l12_tc04_broker_disconnect_means_retry():
    sender = RabbitMQResultSender(SenderConfig(), channel_provider=lambda: FakeChannel("error"))
    receipt = await sender.send(ERR, ResponseType.DOMAIN_ERROR)
    assert receipt.signal is ResponseSignal.PUBLISH_FAILED_RETRY and "broker connection lost" in receipt.error_detail


async def test_publish_confirm_timeout_means_retry():
    sender = RabbitMQResultSender(SenderConfig(publish_timeout_s=0.05), channel_provider=lambda: FakeChannel("slow"))
    receipt = await sender.send(ERR, ResponseType.DOMAIN_ERROR)
    assert receipt.signal is ResponseSignal.PUBLISH_FAILED_RETRY


async def test_rabbitmq_without_channel_or_url_is_retry_not_crash():
    receipt = await RabbitMQResultSender(SenderConfig()).send(ERR, ResponseType.DOMAIN_ERROR)
    assert receipt.signal is ResponseSignal.PUBLISH_FAILED_RETRY


async def test_verify_results_queue_is_passive():
    channel = FakeChannel()
    await RabbitMQResultSender(SenderConfig(), channel_provider=lambda: channel).verify_results_queue()
    assert channel.declared == [("vlm.results", True)]


def test_factory_modes(tmp_path):
    assert isinstance(ResultSenderFactory.create(SenderConfig(sender_mode=SenderMode.LOCAL_FILE)), LocalFileResultSender)
    rabbit = ResultSenderFactory.create(SenderConfig(sender_mode=SenderMode.RABBITMQ), mq_channel="chan")
    assert isinstance(rabbit, RabbitMQResultSender) and rabbit.channel_provider() == "chan"


async def test_l12_tc06_mock_sender_captures_bytes():
    sender = MockResultSender()
    receipt = await sender.send(ERR, ResponseType.DOMAIN_ERROR, "c1")
    assert receipt.signal is ResponseSignal.PUBLISHED_ACK and sender.last_json()["event_id"] == "evt-1043"
