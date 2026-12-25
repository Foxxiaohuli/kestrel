"""Typed configuration dataclasses with zero external dependencies."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class LLMConfig:
    """Configuration for connecting to an InfiniLM OpenAI-compatible server."""

    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "Qwen3.8-27B"
    api_key: str = "EMPTY"
    tool_mode: str = "native_tools"  # "native_tools" or "fenced"
    tool_call_parser: str = "qwen3_coder"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_s: float = 180.0
    max_retries: int = 3
    retry_backoff_s: float = 1.5
    parallel_tool_calls: bool = False
    reasoning_effort: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LLMConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class BuildConfig:
    """Configuration for cloud compilation / cross-compilation."""

    command: str = ""
    cwd: str = "."
    timeout_s: float = 600.0
    max_build_retries: int = 2
    artifact_paths: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EdgeProfileConfig:
    """Pluggable edge device & W4 quantization profile."""

    profile_name: str = "edge_w4_template"
    device_name: str = "TBD_EDGE_DEVICE"
    quantization: str = "W4_TBD"
    memory_budget_mb: float = 18432.0
    max_temp_c: float = 85.0
    max_clock_drop_pct: float = 8.0
    cooldown_s: float = 5.0
    warmup_runs: int = 1
    ab_repeats: int = 3
    eval_timeout_s: float = 120.0
    commands: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EdgeProfileConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)

    @classmethod
    def from_file(cls, path: str | Path) -> EdgeProfileConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvaluationConfig:
    """Thresholds governing the edge feedback decision gate."""

    min_improvement_pct: float = 1.0
    primary_metric: str = "tpot_ms"  # lower is better for *_ms, higher for throughput_tok_s
    max_peak_memory_mb: float = 18432.0
    require_zero_accuracy_regressions: bool = True
    max_thermal_retries: int = 2
    max_allowed_clock_drop_pct: float = 8.0
    max_allowed_temp_c: float = 85.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class EvolutionConfig:
    """Budgets and prompt controls for the evolutionary loop."""

    max_iterations: int = 10
    max_steps_per_hypothesis: int = 8
    max_archive_lessons: int = 8
    target_files_hint: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvolutionConfig:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class AgentConfig:
    """Top-level configuration for InfiniRSIAgent."""

    run_name: str = "infinilm_qwen3_8_27b_edge_w4"
    target_repo_path: str = "."
    program_prompt_path: str = "prompts/program.md"
    system_prompt_path: str = "prompts/system_prompt.md"
    runs_dir: str = "runs"
    llm: LLMConfig = field(default_factory=LLMConfig)
    build: BuildConfig = field(default_factory=BuildConfig)
    edge_profile_path: str = "configs/profiles/edge_w4_template.json"
    edge_runner_url: str = "http://127.0.0.1:8090"
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)

    @classmethod
    def from_file(cls, path: str | Path) -> AgentConfig:
        cfg_path = Path(path).resolve()
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls(
            run_name=raw.get("run_name", cls.run_name),
            target_repo_path=raw.get("target_repo_path", "."),
            program_prompt_path=raw.get("program_prompt_path", "prompts/program.md"),
            system_prompt_path=raw.get("system_prompt_path", "prompts/system_prompt.md"),
            runs_dir=raw.get("runs_dir", "runs"),
            llm=LLMConfig.from_dict(raw.get("llm", {})),
            build=BuildConfig.from_dict(raw.get("build", {})),
            edge_profile_path=raw.get(
                "edge_profile_path", "configs/profiles/edge_w4_template.json"
            ),
            edge_runner_url=raw.get("edge_runner_url", "http://127.0.0.1:8090"),
            evaluation=EvaluationConfig.from_dict(raw.get("evaluation", {})),
            evolution=EvolutionConfig.from_dict(raw.get("evolution", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
