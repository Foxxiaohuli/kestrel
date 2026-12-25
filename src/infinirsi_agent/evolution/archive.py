"""Evolution archive with Artifact Side-Channel inspired by `openevolve`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..edge.protocol import BenchmarkMetrics, ThermalTelemetry


@dataclass
class EvolutionEntry:
    """Single recorded baseline or candidate iteration."""

    iter_id: int
    title: str
    status: str  # baseline | accepted | accuracy_vetoed | oom_or_timeout | build_failed | thermal_noisy | rejected_perf | no_change
    branch: str
    commit_sha: str
    metrics: BenchmarkMetrics = field(default_factory=BenchmarkMetrics)
    telemetry: ThermalTelemetry = field(default_factory=ThermalTelemetry)
    improvement_pct: float = 0.0
    rationale: str = ""
    failure_detail: str = ""
    patch_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvolutionArchive:
    """Tracks lineage, current best, and side-channel lessons for future prompts."""

    def __init__(self, max_lessons: int = 8) -> None:
        self.max_lessons = max_lessons
        self.baseline: EvolutionEntry | None = None
        self.best: EvolutionEntry | None = None
        self.entries: list[EvolutionEntry] = []
        self.compiler_errors: list[str] = []
        self.accuracy_failures: list[str] = []
        self.oom_events: list[str] = []
        self.negative_lessons: list[str] = []

    def record_baseline(self, entry: EvolutionEntry) -> None:
        self.baseline = entry
        self.best = entry
        self.entries.append(entry)

    def record(self, entry: EvolutionEntry) -> None:
        self.entries.append(entry)
        if entry.status == "accepted":
            self.best = entry
        elif entry.status == "build_failed" and entry.failure_detail:
            self.compiler_errors.append(f"iter {entry.iter_id} ({entry.title}): {entry.failure_detail[:240]}")
        elif entry.status == "accuracy_vetoed" and entry.failure_detail:
            self.accuracy_failures.append(f"iter {entry.iter_id} ({entry.title}): {entry.failure_detail[:240]}")
        elif entry.status == "oom_or_timeout" and entry.failure_detail:
            self.oom_events.append(f"iter {entry.iter_id} ({entry.title}): {entry.failure_detail[:240]}")
        elif entry.status in {"rejected_perf", "thermal_noisy", "no_change"} and entry.failure_detail:
            self.negative_lessons.append(f"iter {entry.iter_id} ({entry.title}): {entry.failure_detail[:240]}")

    def build_prompt_context(self) -> str:
        lines: list[str] = []
        if self.baseline is not None:
            bm = self.baseline.metrics
            lines.append(
                f"Baseline (iter 0): TPOT={bm.tpot_ms:.3f} ms, TTFT={bm.ttft_ms:.3f} ms, "
                f"Throughput={bm.throughput_tok_s:.2f} tok/s, PeakMem={bm.peak_memory_mb:.1f} MB"
            )
        if self.best is not None:
            m = self.best.metrics
            t = self.best.telemetry
            lines.append(
                f"Current Best (iter {self.best.iter_id}, {self.best.title}): "
                f"TPOT={m.tpot_ms:.3f} ms, TTFT={m.ttft_ms:.3f} ms, "
                f"Throughput={m.throughput_tok_s:.2f} tok/s, PeakMem={m.peak_memory_mb:.1f} MB, "
                f"Temp={t.temp_end_c:.1f}C, ClockDrop={t.clock_drop_pct:.1f}%"
            )
        accepted = [e for e in self.entries if e.status == "accepted"]
        if accepted:
            lines.append("Accepted optimizations:")
            for e in accepted[-self.max_lessons :]:
                lines.append(f"  - iter {e.iter_id}: {e.title} ({e.improvement_pct:+.2f}%)")
        if self.accuracy_failures:
            lines.append("W4 Accuracy Veto History (DO NOT repeat):")
            for item in self.accuracy_failures[-self.max_lessons :]:
                lines.append(f"  - {item}")
        if self.oom_events:
            lines.append("Edge OOM / Watchdog History (respect memory budget):")
            for item in self.oom_events[-self.max_lessons :]:
                lines.append(f"  - {item}")
        if self.compiler_errors:
            lines.append("Recent Build Failures:")
            for item in self.compiler_errors[-self.max_lessons :]:
                lines.append(f"  - {item}")
        if self.negative_lessons:
            lines.append("Negative / No-Gain Lessons:")
            for item in self.negative_lessons[-self.max_lessons :]:
                lines.append(f"  - {item}")
        return "\n".join(lines)
