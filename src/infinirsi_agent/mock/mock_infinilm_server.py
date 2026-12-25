"""Mock InfiniLM OpenAI-compatible server validating `agent_protocol.py` rules."""

from __future__ import annotations

import json
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_ROUND_RE = re.compile(r"## Evolution Round\s+(\d+)")


def _validate_infinilm_protocol(payload: dict[str, Any]) -> tuple[bool, str]:
    """Enforce key checks mirroring `infinilm/server/agent_protocol.py`."""
    for tool in payload.get("tools") or []:
        fn = tool.get("function") or {}
        if fn.get("strict"):
            return False, "strict=true requires constrained decoding, which is not supported"

    pending: dict[str, str] = {}
    for msg in payload.get("messages") or []:
        role = msg.get("role")
        if role == "tool":
            cid = msg.get("tool_call_id")
            if not cid or cid not in pending:
                return False, "Tool result has no pending tool_call_id"
            expected_name = pending.pop(cid)
            if msg.get("name", expected_name) != expected_name:
                return False, "Tool result name does not match its call"
        elif pending:
            return False, "Missing tool results before next message"
        for call in msg.get("tool_calls") or []:
            cid = call.get("id")
            fn = call.get("function") or {}
            if not cid:
                return False, "Tool call IDs must be nonempty"
            pending[cid] = str(fn.get("name", ""))
    if pending:
        return False, "Missing tool results"
    return True, ""


def _build_scripted_action(messages: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    user_text = ""
    for msg in messages:
        if msg.get("role") == "user":
            user_text = str(msg.get("content", ""))
            break
    match = _ROUND_RE.search(user_text)
    round_num = int(match.group(1)) if match else 1
    tool_steps = sum(1 for msg in messages if msg.get("role") == "tool")

    if round_num == 1:
        if tool_steps == 0:
            return ("read_file_slice", {"path": "infinilm_w4_kernel.py", "start_line": 1, "end_line": 40})
        if tool_steps == 1:
            return (
                "replace_in_file",
                {
                    "path": "infinilm_w4_kernel.py",
                    "target": 'MODE = "baseline"\nPREFETCH_GROUPS = 1\nSCRATCH_POOL_MB = 2048',
                    "replacement": 'MODE = "fused_gemv"\nPREFETCH_GROUPS = 4\nSCRATCH_POOL_MB = 1720',
                },
            )
        return (
            "finish_hypothesis",
            {
                "title": "Fuse W4 GEMV dequant and shrink scratch pool",
                "rationale": "Edge decode is memory-bandwidth bound; fusing dequant and lowering scratch cuts TPOT and peak memory.",
                "expected_gain": "-18% TPOT, -328 MB peak memory",
                "target_area": "w4_gemv",
            },
        )

    if round_num == 2:
        if tool_steps == 0:
            return ("read_file_slice", {"path": "infinilm_w4_kernel.py", "start_line": 1, "end_line": 40})
        if tool_steps == 1:
            return (
                "replace_in_file",
                {
                    "path": "infinilm_w4_kernel.py",
                    "target": "QUANT_SCALE_FP32 = True",
                    "replacement": "QUANT_SCALE_FP32 = False",
                },
            )
        return (
            "finish_hypothesis",
            {
                "title": "Drop FP32 group scale for aggressive W4 speed",
                "rationale": "Test whether lower-precision group scales reduce memory traffic.",
                "expected_gain": "-5% TPOT",
                "target_area": "w4_quant",
            },
        )

    if round_num == 3:
        if tool_steps == 0:
            return ("read_file_slice", {"path": "infinilm_w4_kernel.py", "start_line": 1, "end_line": 40})
        if tool_steps == 1:
            return (
                "replace_in_file",
                {
                    "path": "infinilm_w4_kernel.py",
                    "target": "SCRATCH_POOL_MB = 1720",
                    "replacement": "SCRATCH_POOL_MB = 8192",
                },
            )
        return (
            "finish_hypothesis",
            {
                "title": "Preallocate 8GB staging buffer for W4 matmul",
                "rationale": "Explore larger staging arena to reduce dynamic reallocations.",
                "expected_gain": "-3% TTFT",
                "target_area": "memory",
            },
        )

    return (
        "finish_hypothesis",
        {
            "title": f"no-op round {round_num}",
            "rationale": "All scripted demo hypotheses completed.",
            "target_area": "done",
        },
    )


def create_mock_infinilm_server(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    model_id: str = "Qwen3.8-27B",
    inject_transient_502: bool = True,
) -> ThreadingHTTPServer:
    """Create a local mock InfiniLM server for offline testing and demos."""
    state = {"chat_calls": 0, "502_injected": False}

    class MockHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in {"/v1/models", "/models"}:
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": model_id, "object": "model"}]},
                )
                return
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") not in {"/v1/chat/completions", "/chat/completions"}:
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            payload = json.loads(body)

            ok, err_msg = _validate_infinilm_protocol(payload)
            if not ok:
                self._send_json(
                    400,
                    {"error": {"message": err_msg, "type": "invalid_request_error"}},
                )
                return

            state["chat_calls"] += 1
            if inject_transient_502 and not state["502_injected"]:
                state["502_injected"] = True
                self._send_json(
                    502,
                    {
                        "error": {
                            "message": "Simulated malformed tool markup",
                            "type": "invalid_model_output",
                        }
                    },
                )
                return

            tool_name, args = _build_scripted_action(payload.get("messages") or [])
            use_fenced = not bool(payload.get("tools"))
            call_id = f"call_{uuid.uuid4().hex[:12]}"

            if use_fenced:
                content = (
                    "```tool_call\n"
                    + json.dumps({"name": tool_name, "arguments": args}, ensure_ascii=False)
                    + "\n```"
                )
                message = {"role": "assistant", "content": content}
                finish_reason = "stop"
            else:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                    ],
                }
                finish_reason = "tool_calls"

            self._send_json(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": payload.get("model", model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {"prompt_tokens": 128, "completion_tokens": 32, "total_tokens": 160},
                },
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), MockHandler)
