"""Cloud build / cross-compilation runner with diagnostic trimming."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import BuildConfig


@dataclass
class BuildResult:
    """Structured result of a cloud build or cross-compilation step."""

    success: bool
    returncode: int
    stdout: str
    stderr: str
    duration_s: float

    def diagnostics(self, max_chars: int = 3000) -> str:
        combined = "\n".join(part for part in (self.stderr.strip(), self.stdout.strip()) if part)
        if len(combined) <= max_chars:
            return combined
        return "...[truncated]...\n" + combined[-max_chars:]


class CloudBuilder:
    """Executes the configured build/cross-compile command."""

    def __init__(self, config: BuildConfig, repo_path: str | Path) -> None:
        self.config = config
        self.repo_path = Path(repo_path).resolve()

    def build(self) -> BuildResult:
        command = (self.config.command or "").strip()
        if not command:
            return BuildResult(
                success=True,
                returncode=0,
                stdout="(no build command configured; skipped)",
                stderr="",
                duration_s=0.0,
            )
        cwd = Path(self.config.cwd) if self.config.cwd else self.repo_path
        if not cwd.is_absolute():
            cwd = (self.repo_path / cwd).resolve()

        start = time.monotonic()
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.config.timeout_s,
            )
            return BuildResult(
                success=proc.returncode == 0,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_s=round(time.monotonic() - start, 3),
            )
        except subprocess.TimeoutExpired as exc:
            return BuildResult(
                success=False,
                returncode=-1,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=f"Build timed out after {self.config.timeout_s}s",
                duration_s=round(time.monotonic() - start, 3),
            )
