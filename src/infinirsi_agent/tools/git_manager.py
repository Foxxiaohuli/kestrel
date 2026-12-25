"""Git branch ratchet inspired by `karpathy/autoresearch`.

Every optimization hypothesis runs on an isolated branch (`exp/iter-XXX-slug`).
Accepted hypotheses commit and advance `best_commit`; rejected hypotheses
hard-reset cleanly back to `best_branch` while preserving diff artifacts.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


class GitRatchetError(RuntimeError):
    """Raised on Git ratchet safety or command failures."""


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "opt").lower()).strip("-")
    return (slug[:32] or "opt")


class GitRatchet:
    """Manages isolated Git branches for accept/rollback evolution cycles."""

    def __init__(self, repo_path: str | Path, allow_dirty: bool = False) -> None:
        self.repo_path = Path(repo_path).resolve()
        self.allow_dirty = allow_dirty
        self.best_branch = self._run(["rev-parse", "--abbrev-ref", "HEAD"])
        if self.best_branch == "HEAD":
            raise GitRatchetError("Detached HEAD is not supported for GitRatchet.")
        self.best_commit = self._run(["rev-parse", "HEAD"])
        self.baseline_commit = self.best_commit
        self._active_branch: str | None = None
        if not allow_dirty and self.is_dirty():
            raise GitRatchetError(
                f"Target repository has uncommitted changes: {self.repo_path}"
            )

    def _run(self, args: list[str], check: bool = True) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=self.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if check and proc.returncode != 0:
            raise GitRatchetError(
                f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout.strip()

    def is_dirty(self) -> bool:
        return bool(self._run(["status", "--porcelain"]))

    def start_hypothesis(self, iter_id: int, label: str) -> str:
        branch_name = f"exp/iter-{iter_id:03d}-{_slugify(label)}"
        self._run(["checkout", "-B", branch_name, self.best_commit])
        self._active_branch = branch_name
        return branch_name

    def capture_diff(self) -> str:
        self._run(["add", "-N", "."], check=False)
        proc = subprocess.run(
            ["git", "diff", self.best_commit],
            cwd=self.repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise GitRatchetError(f"git diff failed: {proc.stderr.strip()}")
        return proc.stdout

    def has_changes(self) -> bool:
        return bool(self._run(["status", "--porcelain"]))

    def commit_accepted(self, message: str) -> str:
        if not self._active_branch:
            raise GitRatchetError("No active hypothesis branch to commit.")
        self._run(["add", "-A"])
        if not self.has_changes():
            raise GitRatchetError("Refusing to commit empty hypothesis changes.")
        self._run(["commit", "-m", message])
        commit_sha = self._run(["rev-parse", "HEAD"])
        self.best_branch = self._active_branch
        self.best_commit = commit_sha
        self._active_branch = None
        return commit_sha

    def rollback_to_best(self, delete_branch: bool = True) -> None:
        exp_branch = self._active_branch
        self._run(["reset", "--hard", "HEAD"], check=False)
        self._run(["clean", "-fd"], check=False)
        self._run(["checkout", self.best_branch])
        self._run(["reset", "--hard", self.best_commit])
        self._run(["clean", "-fd"])
        if delete_branch and exp_branch and exp_branch != self.best_branch:
            self._run(["branch", "-D", exp_branch], check=False)
        self._active_branch = None
