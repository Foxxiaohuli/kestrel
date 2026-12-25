"""Unit tests for Edge Runner OOM guard, W4 accuracy veto, and thermal stability."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from infinirsi_agent.config import EdgeProfileConfig  # noqa: E402
from infinirsi_agent.edge import (  # noqa: E402
    EdgeEvalRequest,
    EdgeEvalResponse,
    EdgeRunnerClient,
    create_edge_http_server,
)
from infinirsi_agent.edge.runner_server import (  # noqa: E402
    compute_interleaved_stats,
    evaluate_thermal_stability,
)


class TestEdgeFeedback(unittest.TestCase):
    def test_interleaved_median_and_thermal_detection(self) -> None:
        profile = EdgeProfileConfig(max_temp_c=80.0, max_clock_drop_pct=5.0)
        stats = compute_interleaved_stats(
            [
                {"tpot_ms": 30.0, "ttft_ms": 400.0, "peak_memory_mb": 16000.0},
                {"tpot_ms": 42.0, "ttft_ms": 420.0, "peak_memory_mb": 16200.0},
                {"tpot_ms": 31.0, "ttft_ms": 410.0, "peak_memory_mb": 16100.0},
            ],
            [{"tpot_ms": 38.0}, {"tpot_ms": 38.0}, {"tpot_ms": 38.0}],
        )
        self.assertEqual(stats.tpot_ms, 31.0)
        self.assertEqual(stats.ttft_ms, 410.0)
        self.assertEqual(stats.peak_memory_mb, 16200.0)
        self.assertGreater(stats.throughput_tok_s, 30.0)

        hot = evaluate_thermal_stability(68.0, 84.5, 1200.0, 1080.0, profile)
        self.assertTrue(hot.throttled)
        self.assertIn("temp", hot.reason)
        self.assertIn("clock drop", hot.reason)

        stable = evaluate_thermal_stability(67.0, 72.0, 1200.0, 1188.0, profile)
        self.assertFalse(stable.throttled)

    def test_http_edge_runner_health_and_evaluate(self) -> None:
        profile = EdgeProfileConfig(
            profile_name="unit_edge",
            device_name="Mock-NPU",
            quantization="W4",
            memory_budget_mb=18432.0,
        )

        def fake_eval(req: EdgeEvalRequest, prof: EdgeProfileConfig) -> EdgeEvalResponse:
            return EdgeEvalResponse(
                ok=True,
                iter_id=req.iter_id,
                candidate_id=req.candidate_id,
                accuracy_passed=False,
                raw_log=prof.device_name,
            )

        srv = create_edge_http_server("127.0.0.1", 0, profile, evaluator=fake_eval)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            client = EdgeRunnerClient(f"http://127.0.0.1:{srv.server_address[1]}")
            health = client.health()
            self.assertTrue(health["ok"])
            self.assertEqual(health["profile"], "unit_edge")

            resp = client.evaluate(EdgeEvalRequest(iter_id=1, candidate_id="cand-1"))
            self.assertTrue(resp.ok)
            self.assertFalse(resp.accuracy_passed)
            self.assertEqual(resp.raw_log, "Mock-NPU")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
