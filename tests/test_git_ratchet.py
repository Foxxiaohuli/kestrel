"""Unit tests for GitRatchet accept/rollback isolation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from infinirsi_agent.mock import create_mock_target_repo  # noqa: E402
from infinirsi_agent.tools import GitRatchet  # noqa: E402


class TestGitRatchet(unittest.TestCase):
    def test_accept_and_rollback_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = create_mock_target_repo(Path(tmp) / "repo")
            ratchet = GitRatchet(repo)
            baseline_sha = ratchet.baseline_commit
            kernel = repo / "infinilm_w4_kernel.py"

            # Round 1: accept
            branch1 = ratchet.start_hypothesis(1, "Fuse GEMV")
            self.assertTrue(branch1.startswith("exp/iter-001-"))
            kernel.write_text(
                kernel.read_text(encoding="utf-8").replace('MODE = "baseline"', 'MODE = "fused_gemv"'),
                encoding="utf-8",
            )
            diff1 = ratchet.capture_diff()
            self.assertIn('MODE = "fused_gemv"', diff1)
            new_sha = ratchet.commit_accepted("opt: fuse gemv")
            self.assertNotEqual(new_sha, baseline_sha)
            self.assertEqual(ratchet.best_commit, new_sha)

            # Round 2: rollback must remove edits and untracked files
            ratchet.start_hypothesis(2, "Bad change")
            kernel.write_text(
                kernel.read_text(encoding="utf-8").replace("QUANT_SCALE_FP32 = True", "QUANT_SCALE_FP32 = False"),
                encoding="utf-8",
            )
            (repo / "stray_temp.txt").write_text("junk", encoding="utf-8")
            ratchet.rollback_to_best()

            self.assertEqual(ratchet.best_commit, new_sha)
            self.assertIn("QUANT_SCALE_FP32 = True", kernel.read_text(encoding="utf-8"))
            self.assertIn('MODE = "fused_gemv"', kernel.read_text(encoding="utf-8"))
            self.assertFalse((repo / "stray_temp.txt").exists())
            self.assertFalse(ratchet.is_dirty())


if __name__ == "__main__":
    unittest.main()
