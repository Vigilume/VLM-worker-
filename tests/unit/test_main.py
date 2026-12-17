"""src.main: exit codes and gateway selection."""
from src.config.worker_config import QueueConfig
from src.domain.enums import QueueMode
from src.main import build_gateway, main, run_worker
from src.messaging import AioPikaReceiverGateway, LocalJsonQueueGateway
from tests.conftest import build_engine, make_config


def test_invalid_env_exits_with_code_2(tmp_path, capsys, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("TARGET_FPS=fast\n", encoding="utf-8")
    monkeypatch.delenv("TARGET_FPS", raising=False)
    assert main(["--env-file", str(env)]) == 2
    assert "TARGET_FPS" in capsys.readouterr().err


def test_gateway_selection(tmp_path):
    cfg = make_config(tmp_path, tmp_path)
    assert isinstance(build_gateway(cfg), LocalJsonQueueGateway)
    from dataclasses import replace
    rabbit = replace(cfg, queue=QueueConfig(queue_mode=QueueMode.RABBITMQ))
    assert isinstance(build_gateway(rabbit), AioPikaReceiverGateway)


async def test_missing_local_jobs_file_is_startup_failure(tmp_path):
    cfg = make_config(tmp_path, tmp_path)  # jobs.json does not exist
    engine = build_engine(cfg)
    assert await run_worker(cfg, engine=engine) == 2
    assert engine.result_sender.closed  # engine closed even on startup failure


async def test_empty_jobs_file_exits_cleanly(tmp_path):
    cfg = make_config(tmp_path, tmp_path)
    (tmp_path / "jobs.json").write_text("[]", encoding="utf-8")
    assert await run_worker(cfg, engine=build_engine(cfg)) == 0
