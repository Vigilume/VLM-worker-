"""Run a GPU-free fake vLLM server for dry runs and Backend integration tests.

    python scripts/run_fake_vllm.py [--port 8000] [--api-key KEY]

It answers /health and /v1/chat/completions with canned text (and realistic token usage),
so the whole worker pipeline, RabbitMQ wiring and result handling can be exercised on any
laptop. Descriptions are obviously fake; use the real vLLM server for content quality.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.integration.fake_vllm_server import FakeVLLMServer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()
    server = FakeVLLMServer(api_key=args.api_key, host=args.host, port=args.port)
    with server:
        print(f"fake vLLM listening on http://{args.host}:{args.port}  (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print(f"\nserved {len(server.requests)} completion requests")


if __name__ == "__main__":
    main()
