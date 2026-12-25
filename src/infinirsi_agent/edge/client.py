"""HTTP client used by the Cloud Orchestrator to invoke the Edge Runner."""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .protocol import EdgeEvalRequest, EdgeEvalResponse


def _open_url(req: urllib.request.Request, timeout: float):
    host = urllib.parse.urlparse(req.full_url).hostname or ""
    is_loopback = host.lower() == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if is_loopback:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


class EdgeRunnerClient:
    """Zero-dependency client for remote Edge Runner `/health` and `/evaluate`."""

    def __init__(self, base_url: str, timeout_s: float = 360.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def health(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with _open_url(req, timeout=min(15.0, self.timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def evaluate(self, request: EdgeEvalRequest) -> EdgeEvalResponse:
        data = json.dumps(request.to_dict(), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/evaluate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _open_url(req, timeout=self.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return EdgeEvalResponse.from_dict(json.loads(body))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return EdgeEvalResponse(
                ok=False,
                iter_id=request.iter_id,
                candidate_id=request.candidate_id,
                crash_detail=f"EdgeRunner HTTP {exc.code}: {body}",
            )
        except Exception as exc:
            return EdgeEvalResponse(
                ok=False,
                iter_id=request.iter_id,
                candidate_id=request.candidate_id,
                timed_out="timed out" in str(exc).lower(),
                crash_detail=f"EdgeRunner unreachable: {exc}",
            )
