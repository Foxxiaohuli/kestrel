"""Unit tests for InfiniLMClient protocol compatibility."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from infinirsi_agent.config import LLMConfig  # noqa: E402
from infinirsi_agent.llm import InfiniLMClient, InfiniLMError, LLMMessage  # noqa: E402
from infinirsi_agent.mock import create_mock_infinilm_server  # noqa: E402


class TestInfiniLMClient(unittest.TestCase):
    def test_native_tools_strips_strict_and_retries_502(self) -> None:
        srv = create_mock_infinilm_server(inject_transient_502=True)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            cfg = LLMConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="Qwen3.8-27B",
                tool_mode="native_tools",
                max_retries=2,
                retry_backoff_s=0.01,
            )
            client = InfiniLMClient(cfg)
            health = client.health_check()
            self.assertTrue(health["ok"])

            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file_slice",
                        "description": "Read slice",
                        "strict": True,  # must be stripped before reaching InfiniLM
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                }
            ]
            resp = client.chat_completion(
                [
                    LLMMessage(role="system", content="sys"),
                    LLMMessage(role="user", content="## Evolution Round 1"),
                ],
                tools=tools,
            )
            self.assertEqual(resp.attempts, 2)
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].name, "read_file_slice")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fenced_mode_fallback_parses_tool_block(self) -> None:
        srv = create_mock_infinilm_server(inject_transient_502=False)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            port = srv.server_address[1]
            cfg = LLMConfig(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="Qwen3.8-27B",
                tool_mode="fenced",
                max_retries=1,
            )
            client = InfiniLMClient(cfg)
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file_slice",
                        "description": "Read slice",
                        "parameters": {"type": "object"},
                    },
                }
            ]
            resp = client.chat_completion(
                [
                    LLMMessage(role="system", content="sys"),
                    LLMMessage(role="user", content="## Evolution Round 1"),
                ],
                tools=tools,
            )
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].name, "read_file_slice")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_400_raises_without_retry(self) -> None:
        calls = {"count": 0}

        class BadReqHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                calls["count"] += 1
                raw = json.dumps(
                    {"error": {"message": "Request exceeds KV budget", "type": "invalid_request_error"}}
                ).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), BadReqHandler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            cfg = LLMConfig(
                base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
                max_retries=3,
                retry_backoff_s=0.01,
            )
            client = InfiniLMClient(cfg)
            with self.assertRaises(InfiniLMError) as ctx:
                client.chat_completion([LLMMessage(role="user", content="hi")])
            self.assertEqual(ctx.exception.status_code, 400)
            self.assertEqual(calls["count"], 1)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
