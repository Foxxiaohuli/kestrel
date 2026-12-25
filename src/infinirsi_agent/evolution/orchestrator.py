"""Main Cloud-Edge autonomous evolution orchestrator."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..config import AgentConfig, EdgeProfileConfig
from ..edge import EdgeEvalRequest, EdgeEvalResponse, EdgeRunnerClient
from ..llm import InfiniLMClient
from ..tools import CloudBuilder, GitRatchet, RepoTools
from .archive import EvolutionArchive, EvolutionEntry
from .audit import AuditLogger
from .coding_loop import InnerCodingLoop


def compute_improvement_pct(
    candidate_val: float, baseline_val: float, primary_metric: str
) -> float:
    """Positive return means the candidate improved over the baseline."""
    if baseline_val <= 0 or candidate_val <= 0:
        return 0.0
    higher_is_better = primary_metric in {"throughput_tok_s", "tok_s"}
    if higher_is_better:
        return (candidate_val - baseline_val) / baseline_val * 100.0
    return (baseline_val - candidate_val) / baseline_val * 100.0


class EvolutionOrchestrator:
    """Coordinates InfiniLM Qwen3.8-27B coding, Git ratchet, builds, and Edge Runner gates."""

    def __init__(
        self,
        config: AgentConfig,
        edge_profile: EdgeProfileConfig,
        *,
        run_id: str | None = None,
        allow_dirty_repo: bool = False,
        llm_client: InfiniLMClient | None = None,
        edge_client: EdgeRunnerClient | None = None,
    ) -> None:
        self.config = config
        self.edge_profile = edge_profile
        self.repo_path = Path(config.target_repo_path).resolve()
        self.run_id = run_id or f"{config.run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.audit = AuditLogger(Path(config.runs_dir) / self.run_id)
        self.archive = EvolutionArchive(max_lessons=config.evolution.max_archive_lessons)
        self.git = GitRatchet(self.repo_path, allow_dirty=allow_dirty_repo)
        self.builder = CloudBuilder(config.build, self.repo_path)
        self.repo_tools = RepoTools(self.repo_path)
        self.llm_client = llm_client or InfiniLMClient(config.llm)
        self.edge_client = edge_client or EdgeRunnerClient(config.edge_runner_url)

        system_prompt = self._load_prompt(config.system_prompt_path)
        program_prompt = self._load_prompt(config.program_prompt_path)
        self.coding_loop = InnerCodingLoop(
            llm_client=self.llm_client,
            repo_tools=self.repo_tools,
            system_prompt=system_prompt,
            program_prompt=program_prompt,
            audit=self.audit,
            max_steps=config.evolution.max_steps_per_hypothesis,
        )
        self.run_meta: dict[str, Any] = {
            "run_id": self.run_id,
            "run_name": config.run_name,
            "model": config.llm.model,
            "edge_profile": edge_profile.profile_name,
            "baseline_commit": self.git.baseline_commit,
        }

    def _load_prompt(self, path_str: str) -> str:
        path = Path(path_str)
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if path.is_file():
            return path.read_text(encoding="utf-8")
        return ""

    def _evaluate_with_thermal_retry(self, req: EdgeEvalRequest) -> EdgeEvalResponse:
        max_retries = max(0, int(self.config.evaluation.max_thermal_retries))
        last_resp: EdgeEvalResponse | None = None
        for attempt in range(max_retries + 1):
            resp = self.edge_client.evaluate(req)
            self.audit.log_event(
                "edge_evaluate",
                req.iter_id,
                {"attempt": attempt + 1, "response": resp.to_dict()},
            )
            last_resp = resp
            if not resp.telemetry.throttled:
                return resp
        assert last_resp is not None
        return last_resp

    def _metric_value(self, resp: EdgeEvalResponse) -> float:
        return float(getattr(resp.metrics, self.config.evaluation.primary_metric, resp.metrics.tpot_ms))

    def run(self) -> EvolutionArchive:
        # 1. Evaluate & lock Baseline v1
        base_req = EdgeEvalRequest(
            iter_id=0,
            candidate_id="baseline",
            is_baseline=True,
            hypothesis_title="Baseline v1",
            repo_path=str(self.repo_path),
            baseline_commit=self.git.baseline_commit,
            candidate_commit=self.git.baseline_commit,
            memory_budget_mb=self.edge_profile.memory_budget_mb,
        )
        base_resp = self._evaluate_with_thermal_retry(base_req)
        baseline_entry = EvolutionEntry(
            iter_id=0,
            title="Baseline v1",
            status="baseline",
            branch=self.git.best_branch,
            commit_sha=self.git.baseline_commit,
            metrics=base_resp.metrics,
            telemetry=base_resp.telemetry,
            improvement_pct=0.0,
        )
        self.archive.record_baseline(baseline_entry)
        self.audit.write_ledger(self.run_meta, self.archive)

        # 2. Evolutionary iterations
        for iter_id in range(1, self.config.evolution.max_iterations + 1):
            self._run_single_iteration(iter_id)
            self.audit.write_ledger(self.run_meta, self.archive)

        self.audit.log_event(
            "run_finished",
            0,
            {
                "best_commit": self.archive.best.commit_sha if self.archive.best else "",
                "best_title": self.archive.best.title if self.archive.best else "",
                "total_entries": len(self.archive.entries),
            },
        )
        return self.archive

    def _run_single_iteration(self, iter_id: int) -> None:
        exp_branch = self.git.start_hypothesis(iter_id, f"round-{iter_id}")
        self.audit.log_event(
            "iteration_start",
            iter_id,
            {"branch": exp_branch, "base_commit": self.git.best_commit},
        )

        # Inner coding loop (mini-swe-agent style)
        loop_res = self.coding_loop.run_hypothesis(
            iter_id=iter_id,
            archive_context=self.archive.build_prompt_context(),
            target_files_hint=self.config.evolution.target_files_hint,
        )
        diff_text = self.git.capture_diff()
        if not diff_text.strip():
            self.git.rollback_to_best()
            self.archive.record(
                EvolutionEntry(
                    iter_id=iter_id,
                    title=loop_res.title,
                    status="no_change",
                    branch=exp_branch,
                    commit_sha=self.git.best_commit,
                    rationale=loop_res.rationale,
                    failure_detail="Agent produced no code changes.",
                )
            )
            return

        # Cloud build + bounded LLM self-repair
        build_res = self.builder.build()
        self.audit.log_event(
            "cloud_build",
            iter_id,
            {"attempt": 0, "success": build_res.success, "rc": build_res.returncode, "diagnostics": build_res.diagnostics()},
        )
        repair_attempt = 0
        while not build_res.success and repair_attempt < self.config.build.max_build_retries:
            repair_attempt += 1
            self.coding_loop.repair_build_error(
                iter_id=iter_id,
                messages=loop_res.messages,
                build_diagnostics=build_res.diagnostics(),
            )
            diff_text = self.git.capture_diff()
            build_res = self.builder.build()
            self.audit.log_event(
                "cloud_build",
                iter_id,
                {
                    "attempt": repair_attempt,
                    "success": build_res.success,
                    "rc": build_res.returncode,
                    "diagnostics": build_res.diagnostics(),
                },
            )

        if not build_res.success:
            patch_file = self.audit.save_patch(iter_id, "build_failed", diff_text)
            self.git.rollback_to_best()
            self.archive.record(
                EvolutionEntry(
                    iter_id=iter_id,
                    title=loop_res.title,
                    status="build_failed",
                    branch=exp_branch,
                    commit_sha=self.git.best_commit,
                    rationale=loop_res.rationale,
                    failure_detail=build_res.diagnostics(max_chars=500),
                    patch_file=patch_file,
                )
            )
            return

        # Edge Runner evaluation (Watchdog/OOM -> 3-tier W4 accuracy -> anti-thermal A/B bench)
        eval_req = EdgeEvalRequest(
            iter_id=iter_id,
            candidate_id=f"iter_{iter_id:03d}",
            is_baseline=False,
            hypothesis_title=loop_res.title,
            repo_path=str(self.repo_path),
            artifact_paths=self.config.build.artifact_paths,
            baseline_commit=self.git.best_commit,
            memory_budget_mb=self.edge_profile.memory_budget_mb,
        )
        eval_resp = self._evaluate_with_thermal_retry(eval_req)

        # Decision gate
        assert self.archive.best is not None
        best_metric = float(
            getattr(
                self.archive.best.metrics,
                self.config.evaluation.primary_metric,
                self.archive.best.metrics.tpot_ms,
            )
        )
        cand_metric = self._metric_value(eval_resp)
        mem_budget = min(
            self.edge_profile.memory_budget_mb,
            self.config.evaluation.max_peak_memory_mb,
        )
        valid_perf_sample = (
            eval_resp.ok
            and not eval_resp.oom
            and not eval_resp.timed_out
            and eval_resp.metrics.peak_memory_mb <= mem_budget
            and (
                eval_resp.accuracy_passed
                or not self.config.evaluation.require_zero_accuracy_regressions
            )
            and cand_metric > 0
        )
        improvement_pct = (
            compute_improvement_pct(
                cand_metric, best_metric, self.config.evaluation.primary_metric
            )
            if valid_perf_sample
            else 0.0
        )

        if eval_resp.oom or eval_resp.timed_out or (not eval_resp.ok):
            status = "oom_or_timeout"
            reason = eval_resp.crash_detail or "Edge OOM or watchdog timeout"
        elif eval_resp.metrics.peak_memory_mb > mem_budget:
            status = "oom_or_timeout"
            reason = f"Peak memory {eval_resp.metrics.peak_memory_mb:.1f} MB > budget {mem_budget:.1f} MB"
        elif self.config.evaluation.require_zero_accuracy_regressions and not eval_resp.accuracy_passed:
            failed = [t for t in eval_resp.accuracy_tiers if not t.passed]
            status = "accuracy_vetoed"
            reason = (
                f"Failed tier {failed[0].tier}: {failed[0].detail}"
                if failed
                else "W4 accuracy veto failed"
            )
        elif eval_resp.telemetry.throttled:
            status = "thermal_noisy"
            reason = f"Thermal/DVFS instability persisted: {eval_resp.telemetry.reason}"
        elif improvement_pct < self.config.evaluation.min_improvement_pct:
            status = "rejected_perf"
            reason = (
                f"Improvement {improvement_pct:+.2f}% < threshold "
                f"{self.config.evaluation.min_improvement_pct:.2f}%"
            )
        else:
            status = "accepted"
            reason = ""

        patch_file = self.audit.save_patch(iter_id, status, diff_text)
        if status == "accepted":
            commit_sha = self.git.commit_accepted(
                f"opt(iter-{iter_id:03d}): {loop_res.title} ({improvement_pct:+.2f}%)"
            )
        else:
            self.git.rollback_to_best()
            commit_sha = self.git.best_commit

        entry = EvolutionEntry(
            iter_id=iter_id,
            title=loop_res.title,
            status=status,
            branch=exp_branch,
            commit_sha=commit_sha,
            metrics=eval_resp.metrics,
            telemetry=eval_resp.telemetry,
            improvement_pct=round(improvement_pct, 2),
            rationale=loop_res.rationale,
            failure_detail=reason,
            patch_file=patch_file,
        )
        self.archive.record(entry)
        self.audit.log_event("iteration_verdict", iter_id, entry.to_dict())
