"""Layer 7 launcher: scripts/start_vllm_server.sh builds the right vLLM command line from .env.

A stub ``vllm`` executable on PATH prints its arguments instead of starting a GPU server.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")


@pytest.mark.skipif(BASH is None, reason="bash not available")
def test_launcher_flags(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "vllm"
    stub.write_text('#!/usr/bin/env bash\nfor a in "$@"; do echo "ARG:$a"; done\n', encoding="utf-8")
    stub.chmod(0o755)
    env_file = tmp_path / ".env"
    env_file.write_text("VLLM_MODEL=Qwen/Qwen3-VL-8B-Instruct   # dev preset\nVLLM_MAX_IMAGES=32\n"
                        "VLLM_API_KEY=s3cret\nVLLM_REASONING_PARSER=qwen3\nVLLM_PORT=8001\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env["PATH"] = f"{stub_dir}{os.pathsep}{env.get('PATH', '')}"
    script = (REPO / "scripts/start_vllm_server.sh").as_posix()
    proc = subprocess.run([BASH, script, env_file.as_posix()], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    args = [line[4:] for line in proc.stdout.splitlines() if line.startswith("ARG:")]
    assert args[:2] == ["serve", "Qwen/Qwen3-VL-8B-Instruct"]
    flat = " ".join(args)
    for expected in ("--port 8001", "--limit-mm-per-prompt", '{"image": 32}', "--enable-prefix-caching",
                     "--enable-chunked-prefill", "--api-key s3cret", "--reasoning-parser qwen3", "--max-model-len 32768"):
        assert expected in flat
    assert "s3cret" not in proc.stdout.split("ARG:")[0]  # the echoed command line masks the key
