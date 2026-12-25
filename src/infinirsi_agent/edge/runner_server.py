"""Lightweight zero-dependency HTTP Edge Runner daemon.

Implements the edge-side feedback loop from the midterm report:
1. Watchdog timeout & peak memory hard budget guard (anti-OOM / anti-hang).
2. 3-tier W4 correctness veto gate (`unit_test` -> `operator_numeric` -> `e2e_generation`).
3. Anti-thermal-throttling interleaved A/B benchmark with median, CV, and temp/clock telemetry.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from ..config import EdgeProfileConfig
from .protocol import (
    AccuracyTierResult,
    BenchmarkMetrics,
    EdgeEvalRequest,
    EdgeEvalResponse,
    ThermalTelemetry,
)

EdgeEvaluator = Callable[[EdgeEvalRequest, EdgeProfileConfig], EdgeEvalResponse]


def compute_interleaved_stats(
    candidate_samples: list[dict[str, float]],
    baseline_samples: list[dict[str, float]] | None = None,
) -> BenchmarkMetrics:
    """Compute robust median metrics and CV from interleaved benchmark samples."""
    if not candidate_samples:
        return BenchmarkMetrics()
    tpot_vals = [float(s["tpot_ms"]) for s in candidate_samples if "tpot_ms" in s]
    ttft_vals = [float(s["ttft_ms"]) for s in candidate_samples if "ttft_ms" in s]
    tput_vals = [
        float(s["throughput_tok_s"])
        for s in candidate_samples
        if "throughput_tok_s" in s
    ]
    mem_vals = [
        float(s["peak_memory_mb"]) for s in candidate_samples if "peak_memory_mb" in s
    ]
    med_tpot = statistics.median(tpot_vals) if tpot_vals else 0.0
    med_ttft = statistics.median(ttft_vals) if ttft_vals else 0.0
    med_tput = (
        statistics.median(tput_vals)
        if tput_vals
        else (1000.0 / med_tpot if med_tpot > 0 else 0.0)
    )
    max_mem = max(mem_vals) if mem_vals else 0.0
    cv = (
        statistics.stdev(tpot_vals) / statistics.mean(tpot_vals)
        if len(tpot_vals) >= 2 and statistics.mean(tpot_vals) > 0
        else 0.0
    )
    base_tpots = [
        float(s["tpot_ms"])
        for s in (baseline_samples or [])
        if "tpot_ms" in s
    ]
    return BenchmarkMetrics(
        ttft_ms=round(med_ttft, 4),
        tpot_ms=round(med_tpot, 4),
        throughput_tok_s=round(med_tput, 4),
        peak_memory_mb=round(max_mem, 2),
        tpot_cv=round(cv, 4),
        samples_tpot_ms=[round(v, 4) for v in tpot_vals],
        baseline_samples_tpot_ms=[round(v, 4) for v in base_tpots],
    )


def evaluate_thermal_stability(
    temp_start_c: float,
    temp_end_c: float,
    nominal_clock_mhz: float,
    min_clock_mhz: float,
    profile: EdgeProfileConfig,
) -> ThermalTelemetry:
    """Detect DVFS clock drops or thermal throttling violations."""
    drop_pct = 0.0
    if nominal_clock_mhz > 0 and min_clock_mhz >= 0:
        drop_pct = max(0.0, (nominal_clock_mhz - min_clock_mhz) / nominal_clock_mhz * 100.0)
    reasons: list[str] = []
    if temp_end_c > profile.max_temp_c:
        reasons.append(f"temp {temp_end_c:.1f}C > limit {profile.max_temp_c:.1f}C")
    if drop_pct > profile.max_clock_drop_pct:
        reasons.append(
            f"clock drop {drop_pct:.1f}% > limit {profile.max_clock_drop_pct:.1f}%"
        )
    return ThermalTelemetry(
        temp_start_c=round(temp_start_c, 2),
        temp_end_c=round(temp_end_c, 2),
        nominal_clock_mhz=round(nominal_clock_mhz, 2),
        min_clock_mhz=round(min_clock_mhz, 2),
        clock_drop_pct=round(drop_pct, 2),
        throttled=bool(reasons),
        reason="; ".join(reasons),
    )


def _run_guarded_cmd(command: str, timeout_s: float) -> tuple[int, str, str, bool]:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        return proc.returncode, proc.stdout, proc.stderr, False
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return -1, out, f"Timed out after {timeout_s}s", True


def _try_parse_json(text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for candidate in ([text.strip()] + list(reversed(lines))):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {}


class CommandEdgeEvaluator:
    """Real shell-hook evaluator driven by `EdgeProfileConfig.commands`."""

    def _read_telemetry(self, profile: EdgeProfileConfig) -> dict[str, float]:
        cmd = (profile.commands.get("telemetry") or "").strip()
        if not cmd:
            return {"temp_c": 0.0, "clock_mhz": 0.0}
        rc, out, _, timed_out = _run_guarded_cmd(cmd, min(15.0, profile.eval_timeout_s))
        if rc != 0 or timed_out:
            return {"temp_c": 0.0, "clock_mhz": 0.0}
        data = _try_parse_json(out)
        return {
            "temp_c": float(data.get("temp_c", 0.0)),
            "clock_mhz": float(data.get("clock_mhz", 0.0)),
        }

    def __call__(
        self, req: EdgeEvalRequest, profile: EdgeProfileConfig
    ) -> EdgeEvalResponse:
        budget_mb = float(req.memory_budget_mb or profile.memory_budget_mb)
        tiers: list[AccuracyTierResult] = []
        logs: list[str] = []

        # 1. 3-tier W4 correctness veto gate (short-circuit on first failure).
        for tier_name in ("unit_test", "operator_numeric", "e2e_generation"):
            cmd = (profile.commands.get(tier_name) or "").strip()
            if not cmd:
                tiers.append(
                    AccuracyTierResult(tier=tier_name, passed=True, detail="not configured")
                )
                continue
            start = time.monotonic()
            rc, out, err, timed_out = _run_guarded_cmd(cmd, profile.eval_timeout_s)
            dur = round(time.monotonic() - start, 3)
            logs.append(f"[{tier_name}] rc={rc} {err.strip()}".strip())
            if timed_out:
                return EdgeEvalResponse(
                    ok=False,
                    iter_id=req.iter_id,
                    candidate_id=req.candidate_id,
                    timed_out=True,
                    crash_detail=f"Watchdog timeout during {tier_name}",
                    accuracy_tiers=tiers,
                    raw_log="\n".join(logs),
                )
            parsed = _try_parse_json(out)
            passed = rc == 0 and bool(parsed.get("passed", True))
            tier_res = AccuracyTierResult(
                tier=tier_name,
                passed=passed,
                max_abs_error=parsed.get("max_abs_error"),
                detail=str(parsed.get("detail", err.strip() or out.strip()[:300])),
                duration_s=dur,
            )
            tiers.append(tier_res)
            if not passed:
                return EdgeEvalResponse(
                    ok=True,
                    iter_id=req.iter_id,
                    candidate_id=req.candidate_id,
                    accuracy_passed=False,
                    accuracy_tiers=tiers,
                    raw_log="\n".join(logs),
                )

        # 2. Anti-thermal-throttling cooldown + warmup + interleaved A/B benchmark.
        bench_cmd = (profile.commands.get("benchmark") or "").strip()
        if not bench_cmd:
            return EdgeEvalResponse(
                ok=True,
                iter_id=req.iter_id,
                candidate_id=req.candidate_id,
                accuracy_passed=True,
                accuracy_tiers=tiers,
                raw_log="\n".join(logs + ["[benchmark] not configured"]),
            )

        if profile.cooldown_s > 0:
            time.sleep(profile.cooldown_s)
        t_start = self._read_telemetry(profile)
        nominal_clock = t_start["clock_mhz"]
        min_clock = nominal_clock
        temp_peak = t_start["temp_c"]

        for _ in range(max(0, profile.warmup_runs)):
            _run_guarded_cmd(bench_cmd, profile.eval_timeout_s)

        cand_samples: list[dict[str, float]] = []
        base_samples: list[dict[str, float]] = []
        for rep in range(max(1, profile.ab_repeats)):
            rc, out, err, timed_out = _run_guarded_cmd(
                f"{bench_cmd}", profile.eval_timeout_s
            )
            if timed_out:
                return EdgeEvalResponse(
                    ok=False,
                    iter_id=req.iter_id,
                    candidate_id=req.candidate_id,
                    timed_out=True,
                    crash_detail=f"Watchdog timeout during benchmark rep {rep}",
                    accuracy_passed=True,
                    accuracy_tiers=tiers,
                    raw_log="\n".join(logs + [err]),
                )
            if rc != 0:
                oom_hit = "oom" in (err + out).lower() or "out of memory" in (err + out).lower()
                return EdgeEvalResponse(
                    ok=False,
                    iter_id=req.iter_id,
                    candidate_id=req.candidate_id,
                    oom=oom_hit,
                    crash_detail=err.strip() or out.strip()[:400],
                    accuracy_passed=True,
                    accuracy_tiers=tiers,
                    raw_log="\n".join(logs + [err]),
                )
            sample = _try_parse_json(out)
            cand_samples.append(sample)
            if "baseline_tpot_ms" in sample:
                base_samples.append({"tpot_ms": float(sample["baseline_tpot_ms"])})
            cur_t = self._read_telemetry(profile)
            if cur_t["clock_mhz"] > 0:
                min_clock = min(min_clock, cur_t["clock_mhz"]) if min_clock > 0 else cur_t["clock_mhz"]
            temp_peak = max(temp_peak, cur_t["temp_c"])

        metrics = compute_interleaved_stats(cand_samples, base_samples)
        telemetry = evaluate_thermal_stability(
            temp_start_c=t_start["temp_c"],
            temp_end_c=temp_peak,
            nominal_clock_mhz=nominal_clock,
            min_clock_mhz=min_clock,
            profile=profile,
        )
        oom = metrics.peak_memory_mb > budget_mb
        crash_detail = (
            f"Peak memory {metrics.peak_memory_mb:.1f} MB exceeded budget {budget_mb:.1f} MB"
            if oom
            else ""
        )
        return EdgeEvalResponse(
            ok=not oom,
            iter_id=req.iter_id,
            candidate_id=req.candidate_id,
            oom=oom,
            crash_detail=crash_detail,
            accuracy_passed=True,
            accuracy_tiers=tiers,
            metrics=metrics,
            telemetry=telemetry,
            raw_log="\n".join(logs),
        )


def create_edge_http_server(
    host: str,
    port: int,
    profile: EdgeProfileConfig,
    evaluator: EdgeEvaluator | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer exposing `/health` and `/evaluate`."""
    active_evaluator = evaluator or CommandEdgeEvaluator()

    class EdgeHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "profile": profile.profile_name,
                        "device_name": profile.device_name,
                        "quantization": profile.quantization,
                        "memory_budget_mb": profile.memory_budget_mb,
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/evaluate":
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                req = EdgeEvalRequest.from_dict(json.loads(body))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid EdgeEvalRequest: {exc}"})
                return
            resp = active_evaluator(req, profile)
            self._send_json(200, resp.to_dict())

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), EdgeHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the InfiniRSIAgent Edge Runner daemon.")
    parser.add_argument("--profile", required=True, help="Path to edge profile JSON.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8090, help="Bind port.")
    args = parser.parse_args(argv)

    profile = EdgeProfileConfig.from_file(args.profile)
    server = create_edge_http_server(args.host, args.port, profile)
    print(
        f"[EdgeRunner] Listening on http://{args.host}:{args.port} "
        f"(profile={profile.profile_name}, device={profile.device_name}, "
        f"quant={profile.quantization}, mem_budget={profile.memory_budget_mb}MB)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[EdgeRunner] Shutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
