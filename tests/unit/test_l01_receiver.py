"""Layer 1 - EventQueueReceiver + gateways (L1-TC-01 .. L1-TC-06 + local JSON + aio-pika gateway)."""
import asyncio
import json
import types

import pytest

from src.config.worker_config import QueueConfig
from src.domain.enums import EngineDisposition
from src.messaging import AioPikaReceiverGateway, EventQueueReceiver, LocalJsonQueueGateway, StartupError, delivery_count_from
from tests.mocks import MockQueueGateway

CFG = QueueConfig(health_poll_interval_s=0.01)


def scripted_handler(*dispositions):
    seen = []
    script = list(dispositions)

    async def handler(msg):
        seen.append(msg)
        return script.pop(0) if len(script) > 1 else script[0]

    handler.seen = seen
    return handler


def healthy_after(n_false):
    calls = {"n": 0}

    async def check():
        calls["n"] += 1
        return calls["n"] > n_false

    check.calls = calls
    return check


async def run_until_drained(receiver, timeout=5):
    await asyncio.wait_for(receiver.run(), timeout)


async def test_l1_tc01_missing_jobs_queue_fails_fast():
    gw = MockQueueGateway(fail_verify=True)
    gw.push_job({"event_id": "x"})
    handler = scripted_handler(EngineDisposition.ACK)
    with pytest.raises(RuntimeError, match="no queue"):
        await EventQueueReceiver(CFG, gw, handler, healthy_after(0)).run()
    assert handler.seen == [] and gw.closed


async def test_l1_tc02_ack():
    gw = MockQueueGateway()
    tag = gw.push_job({"event_id": "a"})
    await run_until_drained(EventQueueReceiver(CFG, gw, scripted_handler(EngineDisposition.ACK), healthy_after(0)))
    assert gw.get_acked_tags() == [tag] and gw.get_dlq() == [] and gw.closed


async def test_l1_tc03_reject_to_dlq():
    gw = MockQueueGateway()
    tag = gw.push_job(b"{broken")
    await run_until_drained(EventQueueReceiver(CFG, gw, scripted_handler(EngineDisposition.REJECT_DLQ), healthy_after(0)))
    assert gw.rejected_tags == [tag] and [m.body for m in gw.get_dlq()] == [b"{broken"] and gw.get_acked_tags() == []


async def test_l1_tc04_pause_before_nack_then_resume_and_redeliver():
    gw = MockQueueGateway()
    gw.push_job({"event_id": "gpu"})
    handler = scripted_handler(EngineDisposition.PAUSE_AND_NACK, EngineDisposition.ACK)
    health = healthy_after(3)  # 1 startup poll ok? no: first 3 polls fail
    receiver = EventQueueReceiver(CFG, gw, handler, health)
    await run_until_drained(receiver)
    kinds = [k for k, _ in gw.events]
    assert kinds.index("pause") < kinds.index("nack") < kinds.index("resume")
    assert [m.delivery_count for m in handler.seen] == [0, 1]  # redelivered with x-delivery-count = 1
    assert handler.seen[1].headers["x-delivery-count"] == 1
    assert len(gw.get_acked_tags()) == 1 and health.calls["n"] >= 4


async def test_l1_tc05_nack_requeue_without_ack():
    gw = MockQueueGateway()
    first = gw.push_job({"event_id": "pub"})
    handler = scripted_handler(EngineDisposition.NACK_REQUEUE, EngineDisposition.ACK)
    await run_until_drained(EventQueueReceiver(CFG, gw, handler, healthy_after(0)))
    assert gw.get_nacked_tags() == [first] and first not in gw.get_acked_tags()
    kinds = [k for k, _ in gw.events]
    assert len(handler.seen) == 2
    assert kinds.index("pause") > kinds.index("ack")  # only the final drain pauses; NACK_REQUEUE never pauses


async def test_l1_tc06_sigterm_mid_job_finishes_inflight_then_closes():
    gw = MockQueueGateway()
    t1 = gw.push_job({"event_id": "first"})
    t2 = gw.push_job({"event_id": "second"})
    started = asyncio.Event()
    release = asyncio.Event()
    processed = []

    async def slow_handler(msg):
        processed.append(msg.delivery_tag)
        started.set()
        await release.wait()
        return EngineDisposition.ACK

    receiver = EventQueueReceiver(QueueConfig(health_poll_interval_s=0.01, local_exit_when_done=False), gw,
                                  slow_handler, healthy_after(0))
    task = asyncio.create_task(receiver.run())
    await asyncio.wait_for(started.wait(), 2)
    receiver.request_shutdown()
    await asyncio.sleep(0.05)
    assert not task.done()            # still waiting for the in-flight job
    release.set()
    await asyncio.wait_for(task, 2)
    assert processed == [t1] and gw.get_acked_tags() == [t1] and t2 not in gw.get_acked_tags()
    assert gw.paused and gw.closed


async def test_startup_waits_for_gpu_and_times_out():
    gw = MockQueueGateway()
    gw.push_job({"event_id": "a"})
    health = healthy_after(2)
    await run_until_drained(EventQueueReceiver(CFG, gw, scripted_handler(EngineDisposition.ACK), health))
    assert health.calls["n"] == 3 and gw.events[0] == ("connect", 0)
    never = healthy_after(10_000)
    cfg = QueueConfig(health_poll_interval_s=0.01, startup_health_timeout_s=0.05)
    with pytest.raises(StartupError):
        await EventQueueReceiver(cfg, MockQueueGateway(), scripted_handler(EngineDisposition.ACK), never).run()


async def test_engine_exception_is_requeued_not_lost():
    gw = MockQueueGateway()
    gw.push_job({"event_id": "boom"})
    calls = {"n": 0}

    async def flaky(msg):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("bug")
        return EngineDisposition.ACK

    await run_until_drained(EventQueueReceiver(CFG, gw, flaky, healthy_after(0)))
    assert calls["n"] == 2 and len(gw.get_acked_tags()) == 1


async def test_startup_checks_run_before_consuming():
    gw = MockQueueGateway()
    gw.push_job({"event_id": "a"})
    order = []

    async def check():
        order.append(("check", list(gw.events)))

    await run_until_drained(EventQueueReceiver(CFG, gw, scripted_handler(EngineDisposition.ACK), healthy_after(0),
                                               startup_checks=[check]))
    assert order and ("verify", 0) in order[0][1] and gw.get_acked_tags()


async def test_jobs_processed_strictly_sequentially():
    gw = MockQueueGateway()
    for i in range(5):
        gw.push_job({"event_id": f"e{i}"})
    active = {"now": 0, "max": 0}

    async def handler(msg):
        active["now"] += 1
        active["max"] = max(active["max"], active["now"])
        await asyncio.sleep(0.005)
        active["now"] -= 1
        return EngineDisposition.ACK

    await run_until_drained(EventQueueReceiver(CFG, gw, handler, healthy_after(0)))
    assert active["max"] == 1 and len(gw.get_acked_tags()) == 5


# --------------------------------------------------------------------------- LocalJsonQueueGateway
async def test_local_json_gateway_formats_and_dlq_file(tmp_path):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"jobs": [{"event_id": "a"}, "{poison"]}), encoding="utf-8")
    dlq = tmp_path / "dlq.jsonl"
    gw = LocalJsonQueueGateway(QueueConfig(local_jobs_file=jobs, health_poll_interval_s=0.01), dlq_file=dlq)
    handler = scripted_handler(EngineDisposition.ACK, EngineDisposition.REJECT_DLQ)
    await run_until_drained(EventQueueReceiver(CFG, gw, handler, healthy_after(0)))
    assert [m.body for m in handler.seen] == [b'{"event_id": "a"}', b"{poison"]
    assert json.loads(dlq.read_text().splitlines()[0])["body"] == "{poison"


@pytest.mark.parametrize("content", ['{"event_id": "single"}', '[{"event_id": "x"}, {"event_id": "y"}]'])
async def test_local_json_gateway_accepts_object_or_array(tmp_path, content):
    path = tmp_path / "jobs.json"
    path.write_text(content, encoding="utf-8")
    gw = LocalJsonQueueGateway(QueueConfig(local_jobs_file=path))
    await gw.connect()
    await gw.verify_jobs_queue()
    assert len(gw.inbox) == content.count("event_id")


async def test_local_json_gateway_missing_or_invalid_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        await LocalJsonQueueGateway(QueueConfig(local_jobs_file=tmp_path / "nope.json")).connect()
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    with pytest.raises(ValueError):
        await LocalJsonQueueGateway(QueueConfig(local_jobs_file=bad)).connect()


# --------------------------------------------------------------------------- AioPikaReceiverGateway (fakes)
def test_delivery_count_header_parsing():
    assert delivery_count_from({"x-delivery-count": 2}, False) == 2
    assert delivery_count_from({}, False) == 0
    assert delivery_count_from(None, True) == 1
    assert delivery_count_from({"x-delivery-count": "bad"}, True) == 1


class FakeIncoming:
    def __init__(self, tag, body=b"{}", headers=None, redelivered=False):
        self.delivery_tag, self.body, self.headers, self.redelivered = tag, body, headers or {}, redelivered
        self.message_id, self.correlation_id = f"m{tag}", f"c{tag}"
        self.result = None

    async def ack(self):
        self.result = "ack"

    async def nack(self, requeue=True):
        self.result = f"nack:{requeue}"

    async def reject(self, requeue=False):
        self.result = f"reject:{requeue}"


async def test_aio_pika_gateway_flow(monkeypatch):
    import aio_pika

    state = {}

    class FakeQueue:
        async def consume(self, cb, no_ack=False):
            state["cb"], state["no_ack"] = cb, no_ack
            state["consumes"] = state.get("consumes", 0) + 1
            return f"ctag-{state['consumes']}"

        async def cancel(self, tag):
            state.setdefault("cancelled", []).append(tag)

    class FakeChannel:
        is_closed = False

        async def set_qos(self, prefetch_count):
            state["prefetch"] = prefetch_count

        async def declare_queue(self, name, passive=False):
            state["declared"] = (name, passive)
            return FakeQueue()

        async def close(self):
            state["channel_closed"] = True

    class FakeConnection:
        is_closed = False

        async def channel(self, publisher_confirms=True, on_return_raises=False):
            state["confirms"] = (publisher_confirms, on_return_raises)
            return FakeChannel()

        async def close(self):
            state["conn_closed"] = True

    async def fake_connect(url):
        state["url"] = url
        return FakeConnection()

    monkeypatch.setattr(aio_pika, "connect_robust", fake_connect)
    gw = AioPikaReceiverGateway(QueueConfig(rabbitmq_url="amqp://u:p@mq:5672/", prefetch_count=1))
    await gw.connect()
    await gw.verify_jobs_queue()
    received = []

    async def callback(raw):
        received.append(raw)

    await gw.start_consuming(callback)
    assert state["prefetch"] == 1 and state["declared"] == ("vlm.jobs", True) and state["no_ack"] is False
    assert state["confirms"] == (True, True) and gw.get_channel() is not None

    msgs = [FakeIncoming(1, b'{"a":1}', {"x-delivery-count": 2}), FakeIncoming(2), FakeIncoming(3)]
    for m in msgs:
        await state["cb"](m)
    assert received[0].delivery_count == 2 and received[0].body == b'{"a":1}' and received[0].correlation_id == "c1"
    await gw.ack(1)
    await gw.nack(2, requeue=True)
    await gw.reject(3)
    assert [m.result for m in msgs] == ["ack", "nack:True", "reject:False"]
    await gw.pause_consuming()
    await gw.resume_consuming()
    assert state["cancelled"] == ["ctag-1"] and state["consumes"] == 2
    await gw.close()
    assert state["channel_closed"] and state["conn_closed"]
