"""End-to-end test of the Cloud-Edge autonomous evolution loop."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infinirsi_agent.config import (  # noqa: E402
    AgentConfig,
    BuildConfig,
    EdgeProfileConfig,
    EvaluationConfig,
    EvolutionConfig,
    LLMConfig,
)
from infinirsi_agent.edge import create_edge_http_server  # noqa: E402
from infinirsi_agent.evolution import EvolutionOrchestrator  # noqa: E402
from infinirsi_agent.mock import (  # noqa: E402
    create_mock_infinilm_server,
    create_mock_target_repo,
    mock_edge_evaluator,
)


class TestE2EOrchestrator(unittest.TestCase):
    def test_three_round_evolution_accept_veto_oom_and_audit(self) -> None:
        profile = EdgeProfileConfig.from_file(ROOT / "configs" / "profiles" / "mock_edge_w4.json")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_dir = create_mock_target_repo(tmp_path / "repo")
            runs_dir = tmp_path / "runs"

            llm_srv = create_mock_infinilm_server(inject_transient_502=True)
            edge_srv = create_edge_http_server("127.0.0.1", 0, profile, evaluator=mock_edge_evaluator)
            threading.Thread(target=llm_srv.serve_forever, daemon=True).start()
            threading.Thread(target=edge_srv.serve_forever, daemon=True).start()
            try:
                cfg = AgentConfig(
                    run_name="e2e_test",
                    target_repo_path=str(repo_dir),
                    program_prompt_path=str(ROOT / "prompts" / "program.md"),
                    system_prompt_path=str(ROOT / "prompts" / "system_prompt.md"),
                    runs_dir=str(runs_dir),
                    llm=LLMConfig(
                        base_url=f"http://127.0.0.1:{llm_srv.server_address[1]}/v1",
                        model="Qwen3.8-27B",
                        tool_mode="native_tools",
                        max_retries=2,
                        retry_backoff_s=0.01,
                    ),
                    build=BuildConfig(
                        command=f'"{sys.executable}" -m py_compile infinilm_w4_kernel.py',
                        cwd=str(repo_dir),
                        timeout_s=30.0,
                    ),
                    edge_runner_url=f"http://127.0.0.1:{edge_srv.server_address[1]}",
                    evaluation=EvaluationConfig(
                        min_improvement_pct=1.0,
                        primary_metric="tpot_ms",
                        max_peak_memory_mb=profile.memory_budget_mb,
                    ),
                    evolution=EvolutionConfig(max_iterations=3, max_steps_per_hypothesis=6),
                )
                orch = EvolutionOrchestrator(cfg, profile, run_id="test_run")
                archive = orch.run()

                statuses = {e.iter_id: e.status for e in archive.entries}
                self.assertEqual(statuses[0], "baseline")
                self.assertEqual(statuses[1], "accepted")
                self.assertEqual(statuses[2], "accuracy_vetoed")
                self.assertEqual(statuses[3], "oom_or_timeout")

                assert archive.best is not None
                self.assertEqual(archive.best.iter_id, 1)
                self.assertLess(archive.best.metrics.tpot_ms, archive.baseline.metrics.tpot_ms)  # type: ignore[union-attr]

                # Repository working tree must reflect ONLY the accepted Round 1 change.
                final_kernel = (repo_dir / "infinilm_w4_kernel.py").read_text(encoding="utf-8")
                self.assertIn('MODE = "fused_gemv"', final_kernel)
                self.assertIn("QUANT_SCALE_FP32 = True", final_kernel)
                self.assertIn("SCRATCH_POOL_MB = 1720", final_kernel)

                # Audit artifacts must exist and be valid.
                run_dir = runs_dir / "test_run"
                traj_lines = (run_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertGreater(len(traj_lines), 10)
                parsed_first = json.loads(traj_lines[0])
                self.assertIn("event", parsed_first)

                ledger = json.loads((run_dir / "ledger.json").read_text(encoding="utf-8"))
                self.assertEqual(len(ledger["entries"]), 4)
                ledger_md = (run_dir / "ledger.md").read_text(encoding="utf-8")
                self.assertNotIn("+100.00%", ledger_md)
                self.assertEqual(archive.entries[2].improvement_pct, 0.0)
                self.assertEqual(archive.entries[3].improvement_pct, 0.0)
                self.assertTrue((run_dir / "ledger.md").is_file())
                self.assertTrue((run_dir / "patches" / "iter_001_accepted.patch").is_file())
                self.assertTrue((run_dir / "patches" / "iter_002_accuracy_vetoed.patch").is_file())
                self.assertTrue((run_dir / "patches" / "iter_003_oom_or_timeout.patch").is_file())
            finally:
                llm_srv.shutdown()
                edge_srv.shutdown()
                llm_srv.server_close()
                edge_srv.server_close()


if __name__ == "__main__":
    unittest.main()
