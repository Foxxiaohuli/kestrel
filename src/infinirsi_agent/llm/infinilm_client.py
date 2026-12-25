"""OpenAI-compatible HTTP client adapted for InfiniLM (`agent_protocol.py`).

Key InfiniLM server constraints handled here:
- Rejects `strict: true` inside tool function definitions (stripped automatically).
- Enforces strict `tool_call_id` + `name` pairing for `role="tool"` messages.
- Keeps `system` content at index 0 (avoids mid-conversation system hoisting issues).
- Retries transient HTTP 502 (`invalid_model_output`), 503, and 504 errors.
- Supports `tool_mode="fenced"` fallback when InfiniLM runs with `--tool-call-parser none`.
"""

from __future__ import annotations

import copy
import ipaddress
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..config import LLMConfig

_FENCED_TOOL_RE = re.compile(
    r"```(?:tool_call|json)\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE
)
_RETRYABLE_STATUS_CODES = frozenset({502, 503, 504})


class InfiniLMError(RuntimeError):
    """Error raised when communicating with the InfiniLM server."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        error_type: str | None = None,
        body: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.body = body


@dataclass
class ToolCall:
    """Normalized tool call returned by InfiniLM."""

    id: str
    name: str
    arguments: dict[str, Any]

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass
class LLMMessage:
    """Normalized chat message compatible with InfiniLM agent protocol."""

    role: str
    content: str | None = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role}
        if self.tool_calls:
            msg["content"] = self.content
            msg["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        else:
            msg["content"] = "" if self.content is None else self.content
        if self.role == "tool":
            if self.tool_call_id:
                msg["tool_call_id"] = self.tool_call_id
            if self.name:
                msg["name"] = self.name
        return msg


@dataclass
class LLMResponse:
    """Normalized response from InfiniLM chat completions."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)
    attempts: int = 1


def _normalize_base_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned
    return cleaned + "/v1"


def _sanitize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip unsupported `strict` flags required by InfiniLM `agent_protocol.py`."""
    sanitized: list[dict[str, Any]] = []
    for tool in tools:
        cloned = copy.deepcopy(tool)
        fn = cloned.get("function")
        if isinstance(fn, dict):
            fn.pop("strict", None)
        sanitized.append(cloned)
    return sanitized


def _normalize_messages(messages: list[LLMMessage | dict[str, Any]]) -> list[dict[str, Any]]:
    """Hoist extra system entries to index 0 and ensure valid content types."""
    leading_system_parts: list[str] = []
    rest: list[dict[str, Any]] = []
    for idx, item in enumerate(messages):
        raw = item.to_openai_dict() if isinstance(item, LLMMessage) else copy.deepcopy(item)
        role = raw.get("role")
        if role == "system":
            text = raw.get("content") or ""
            if isinstance(text, str) and text.strip():
                leading_system_parts.append(text.strip())
            elif idx == 0:
                leading_system_parts.append("")
            continue
        if role != "assistant" and "tool_calls" in raw:
            raw.pop("tool_calls", None)
        if raw.get("content") is None and not raw.get("tool_calls"):
            raw["content"] = ""
        rest.append(raw)

    result: list[dict[str, Any]] = []
    if leading_system_parts:
        result.append({"role": "system", "content": "\n\n".join(p for p in leading_system_parts if p)})
    result.extend(rest)
    return result


def _format_fenced_tools_instruction(tools: list[dict[str, Any]]) -> str:
    compact = []
    for tool in tools:
        fn = tool.get("function", {})
        compact.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {"type": "object"}),
            }
        )
    return (
        "[Available Tools - Fenced JSON Mode]\n"
        "You must invoke exactly one tool per turn using a fenced block:\n"
        "```tool_call\n"
        '{"name": "<tool_name>", "arguments": {<json_args>}}\n'
        "```\n"
        "Tool definitions:\n"
        + json.dumps(compact, ensure_ascii=False, indent=2)
    )


def _parse_fenced_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for match in _FENCED_TOOL_RE.finditer(text or ""):
        blob = match.group(1).strip()
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("name"), str):
            args = parsed.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if isinstance(args, dict):
                calls.append(
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex}",
                        name=parsed["name"],
                        arguments=args,
                    )
                )
    return calls


def _extract_error_meta(raw_body: str) -> tuple[str | None, str]:
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        return None, raw_body.strip()
    err = payload.get("error")
    if isinstance(err, dict):
        return err.get("type"), str(err.get("message", raw_body))
    if err is not None:
        return None, str(err)
    return None, raw_body.strip()


def _is_loopback_url(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _open_url(req: urllib.request.Request, timeout: float):
    if _is_loopback_url(req.full_url):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


class InfiniLMClient:
    """Zero-dependency HTTP client for InfiniLM `/v1/chat/completions`."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.v1_base = _normalize_base_url(config.base_url)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _http_json(
        self, method: str, url: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers=self._headers(), method=method
        )
        with _open_url(req, timeout=self.config.timeout_s) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body)

    def health_check(self) -> dict[str, Any]:
        """Probe `/models` and fall back to `/health` for connectivity checks."""
        models_url = f"{self.v1_base}/models"
        try:
            data = self._http_json("GET", models_url)
            return {"ok": True, "endpoint": models_url, "response": data}
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raw = exc.read().decode("utf-8", errors="replace")
                return {
                    "ok": False,
                    "endpoint": models_url,
                    "status_code": exc.code,
                    "error": raw,
                }
        except Exception as exc:
            return {"ok": False, "endpoint": models_url, "error": str(exc)}

        root_base = self.v1_base[:-3] if self.v1_base.endswith("/v1") else self.v1_base
        health_url = f"{root_base}/health"
        try:
            data = self._http_json("GET", health_url)
            return {"ok": True, "endpoint": health_url, "response": data}
        except Exception as exc:
            return {"ok": False, "endpoint": health_url, "error": str(exc)}

    def chat_completion(
        self,
        messages: list[LLMMessage | dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> LLMResponse:
        """Send a chat completion request with InfiniLM-specific compatibility."""
        norm_messages = _normalize_messages(messages)
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": norm_messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort

        use_fenced = self.config.tool_mode == "fenced"
        if tools:
            clean_tools = _sanitize_tools(tools)
            if use_fenced:
                instruction = _format_fenced_tools_instruction(clean_tools)
                if norm_messages and norm_messages[0].get("role") == "system":
                    norm_messages[0]["content"] = (
                        norm_messages[0]["content"] + "\n\n" + instruction
                    ).strip()
                else:
                    norm_messages.insert(0, {"role": "system", "content": instruction})
            else:
                payload["tools"] = clean_tools
                payload["tool_choice"] = tool_choice
                payload["parallel_tool_calls"] = self.config.parallel_tool_calls

        url = f"{self.v1_base}/chat/completions"
        last_exc: Exception | None = None
        max_attempts = max(1, int(self.config.max_retries) + 1)

        for attempt in range(1, max_attempts + 1):
            try:
                raw = self._http_json("POST", url, payload)
                return self._parse_response(raw, use_fenced=use_fenced, attempts=attempt)
            except urllib.error.HTTPError as exc:
                raw_body = exc.read().decode("utf-8", errors="replace")
                err_type, err_msg = _extract_error_meta(raw_body)
                last_exc = InfiniLMError(
                    f"InfiniLM HTTP {exc.code} ({err_type or 'error'}): {err_msg}",
                    status_code=exc.code,
                    error_type=err_type,
                    body=raw_body,
                )
                if exc.code in _RETRYABLE_STATUS_CODES and attempt < max_attempts:
                    time.sleep(self.config.retry_backoff_s * (2 ** (attempt - 1)))
                    continue
                raise last_exc from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_exc = InfiniLMError(f"InfiniLM request failed: {exc}")
                if attempt < max_attempts:
                    time.sleep(self.config.retry_backoff_s * (2 ** (attempt - 1)))
                    continue
                raise last_exc from exc

        assert last_exc is not None
        raise last_exc

    def _parse_response(
        self, raw: dict[str, Any], *, use_fenced: bool, attempts: int
    ) -> LLMResponse:
        choices = raw.get("choices") or []
        if not choices:
            raise InfiniLMError("InfiniLM returned empty choices", body=json.dumps(raw))
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = choice.get("finish_reason") or "stop"
        usage = raw.get("usage") or {}

        tool_calls: list[ToolCall] = []
        raw_calls = message.get("tool_calls") or []
        for rc in raw_calls:
            fn = rc.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError as exc:
                    raise InfiniLMError(
                        f"Malformed tool_call JSON arguments for {name}: {exc}",
                        error_type="invalid_model_output",
                        body=raw_args,
                    ) from exc
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            tool_calls.append(
                ToolCall(
                    id=rc.get("id") or f"call_{uuid.uuid4().hex}",
                    name=name,
                    arguments=parsed_args,
                )
            )

        if not tool_calls and use_fenced and content:
            tool_calls = _parse_fenced_tool_calls(content)

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw_response=raw,
            attempts=attempts,
        )
