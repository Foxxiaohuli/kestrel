"""Typed Cloud-Edge evaluation & telemetry protocol dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AccuracyTierResult:
    """Result of one tier in the 3-tier W4 correctness veto gate."""

    tier: str  # "unit_test" | "operator_numeric" | "e2e_generation"
    passed: bool
    max_abs_error: float | None = None
    detail: str = ""
    duration_s: float = 0.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AccuracyTierResult:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ThermalTelemetry:
    """Device temperature & clock stability telemetry collected during benchmarking."""

    temp_start_c: float = 0.0
    temp_end_c: float = 0.0
    nominal_clock_mhz: float = 0.0
    min_clock_mhz: float = 0.0
    clock_drop_pct: float = 0.0
    throttled: bool = False
    reason: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThermalTelemetry:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class BenchmarkMetrics:
    """Edge inference performance and memory metrics (medians over interleaved A/B)."""

    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    throughput_tok_s: float = 0.0
    peak_memory_mb: float = 0.0
    tpot_cv: float = 0.0
    samples_tpot_ms: list[float] = field(default_factory=list)
    baseline_samples_tpot_ms: list[float] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkMetrics:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EdgeEvalRequest:
    """Request sent from Cloud Orchestrator to Edge Runner."""

    iter_id: int
    candidate_id: str
    is_baseline: bool = False
    hypothesis_title: str = ""
    repo_path: str = ""
    artifact_paths: list[str] = field(default_factory=list)
    baseline_commit: str = ""
    candidate_commit: str = ""
    memory_budget_mb: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EdgeEvalRequest:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EdgeEvalResponse:
    """Structured evaluation & telemetry response returned by Edge Runner."""

    ok: bool
    iter_id: int
    candidate_id: str
    oom: bool = False
    timed_out: bool = False
    crash_detail: str = ""
    accuracy_passed: bool = False
    accuracy_tiers: list[AccuracyTierResult] = field(default_factory=list)
    metrics: BenchmarkMetrics = field(default_factory=BenchmarkMetrics)
    telemetry: ThermalTelemetry = field(default_factory=ThermalTelemetry)
    raw_log: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EdgeEvalResponse:
        tiers = [
            AccuracyTierResult.from_dict(t) if isinstance(t, dict) else t
            for t in data.get("accuracy_tiers", [])
        ]
        metrics_raw = data.get("metrics") or {}
        telemetry_raw = data.get("telemetry") or {}
        return cls(
            ok=bool(data.get("ok", False)),
            iter_id=int(data.get("iter_id", 0)),
            candidate_id=str(data.get("candidate_id", "")),
            oom=bool(data.get("oom", False)),
            timed_out=bool(data.get("timed_out", False)),
            crash_detail=str(data.get("crash_detail", "")),
            accuracy_passed=bool(data.get("accuracy_passed", False)),
            accuracy_tiers=tiers,
            metrics=BenchmarkMetrics.from_dict(metrics_raw),
            telemetry=ThermalTelemetry.from_dict(telemetry_raw),
            raw_log=str(data.get("raw_log", "")),
        )
