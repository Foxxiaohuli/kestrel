"""Simulated target Git repository and W4 edge evaluator for offline E2E runs."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from typing import Any

from ..config import EdgeProfileConfig
from ..edge.protocol import (
    AccuracyTierResult,
    EdgeEvalRequest,
    EdgeEvalResponse,
)
from ..edge.runner_server import (
    compute_interleaved_stats,
    evaluate_thermal_stability,
)

BASELINE_KERNEL_SOURCE = '''"""Simulated InfiniLM W4 quantized kernel config for offline prototype testing."""

MODE = "baseline"
PREFETCH_GROUPS = 1
SCRATCH_POOL_MB = 2048
QUANT_SCALE_FP32 = True


def compute_w4_token_step() -> dict:
    return {
        "mode": MODE,
        "prefetch_groups": PREFETCH_GROUPS,
        "scratch_pool_mb": SCRATCH_POOL_MB,
        "quant_scale_fp32": QUANT_SCALE_FP32,
    }
'''


def _git(repo_dir: Path, *args: str) -> None:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")


def create_mock_target_repo(repo_dir: str | Path) -> Path:
    """Create a clean temporary Git repository containing the mock W4 kernel."""
    root = Path(repo_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    kernel_path = root / "infinilm_w4_kernel.py"
    kernel_path.write_text(BASELINE_KERNEL_SOURCE, encoding="utf-8")
    (root / "README.md").write_text(
        "# Mock InfiniLM Target Repo\nUsed to verify InfiniRSIAgent closed-loop evolution.\n",
        encoding="utf-8",
    )
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "InfiniRSIAgent-Mock")
    _git(root, "config", "user.email", "mock@infinirsi.local")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "chore: initial baseline v1 mock kernel")
    return root


def _parse_kernel_constants(kernel_path: Path) -> dict[str, Any]:
    tree = ast.parse(kernel_path.read_text(encoding="utf-8"))
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(node.value)
                except ValueError:
                    pass
    return values


def mock_edge_evaluator(
    req: EdgeEvalRequest, profile: EdgeProfileConfig
) -> EdgeEvalResponse:
    """Deterministic edge evaluator exercising W4 accuracy veto, OOM guard, and A/B stats."""
    kernel_path = Path(req.repo_path) / "infinilm_w4_kernel.py"
    if not kernel_path.is_file():
        return EdgeEvalResponse(
            ok=False,
            iter_id=req.iter_id,
            candidate_id=req.candidate_id,
            crash_detail=f"Missing kernel file: {kernel_path}",
        )
    consts = _parse_kernel_constants(kernel_path)
    mode = str(consts.get("MODE", "baseline"))
    scratch_mb = float(consts.get("SCRATCH_POOL_MB", 2048.0))
    quant_fp32 = bool(consts.get("QUANT_SCALE_FP32", True))
    peak_mem_mb = 14800.0 + scratch_mb

    # 1. Peak memory budget guard (anti-OOM).
    if peak_mem_mb > float(req.memory_budget_mb or profile.memory_budget_mb):
        return EdgeEvalResponse(
            ok=False,
            iter_id=req.iter_id,
            candidate_id=req.candidate_id,
            oom=True,
            crash_detail=(
                f"Edge OOM: peak memory {peak_mem_mb:.1f} MB exceeded budget "
                f"{float(req.memory_budget_mb or profile.memory_budget_mb):.1f} MB"
            ),
            metrics=compute_interleaved_stats(
                [{"tpot_ms": 0.0, "ttft_ms": 0.0, "peak_memory_mb": peak_mem_mb}]
            ),
            telemetry=evaluate_thermal_stability(68.0, 74.0, 1200.0, 1185.0, profile),
        )

    # 2. 3-tier W4 correctness veto gate.
    tiers = [
        AccuracyTierResult(tier="unit_test", passed=True, detail="3/3 passed", duration_s=0.02)
    ]
    if not quant_fp32 or mode == "broken_quant":
        tiers.append(
            AccuracyTierResult(
                tier="operator_numeric",
                passed=False,
                max_abs_error=0.148,
                detail="W4 dequant drift exceeded tolerance (0.148 > 0.02)",
                duration_s=0.03,
            )
        )
        return EdgeEvalResponse(
            ok=True,
            iter_id=req.iter_id,
            candidate_id=req.candidate_id,
            accuracy_passed=False,
            accuracy_tiers=tiers,
            telemetry=evaluate_thermal_stability(68.0, 70.0, 1200.0, 1192.0, profile),
        )
    tiers.append(
        AccuracyTierResult(
            tier="operator_numeric",
            passed=True,
            max_abs_error=0.004,
            detail="max_abs_error=0.004 <= 0.02",
            duration_s=0.03,
        )
    )
    tiers.append(
        AccuracyTierResult(
            tier="e2e_generation",
            passed=True,
            max_abs_error=0.006,
            detail="short/long context greedy tokens aligned",
            duration_s=0.04,
        )
    )

    # 3. Interleaved A/B benchmark metrics.
    if mode == "fused_gemv":
        cand_samples = [
            {"tpot_ms": 31.1, "ttft_ms": 408.0, "peak_memory_mb": peak_mem_mb},
            {"tpot_ms": 31.4, "ttft_ms": 412.0, "peak_memory_mb": peak_mem_mb},
            {"tpot_ms": 31.2, "ttft_ms": 410.0, "peak_memory_mb": peak_mem_mb},
        ]
        temp_end = 71.5
        min_clock = 1185.0
    else:
        cand_samples = [
            {"tpot_ms": 38.4, "ttft_ms": 462.0, "peak_memory_mb": peak_mem_mb},
            {"tpot_ms": 38.6, "ttft_ms": 468.0, "peak_memory_mb": peak_mem_mb},
            {"tpot_ms": 38.5, "ttft_ms": 465.0, "peak_memory_mb": peak_mem_mb},
        ]
        temp_end = 68.5
        min_clock = 1198.0

    base_samples = [{"tpot_ms": 38.5}, {"tpot_ms": 38.4}, {"tpot_ms": 38.6}]
    metrics = compute_interleaved_stats(cand_samples, base_samples)
    telemetry = evaluate_thermal_stability(67.0, temp_end, 1200.0, min_clock, profile)
    return EdgeEvalResponse(
        ok=True,
        iter_id=req.iter_id,
        candidate_id=req.candidate_id,
        accuracy_passed=True,
        accuracy_tiers=tiers,
        metrics=metrics,
        telemetry=telemetry,
    )
