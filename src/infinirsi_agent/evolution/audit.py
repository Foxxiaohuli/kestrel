"""Reproducibility audit logger: Trajectory JSONL, patch archive, and ledger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .archive import EvolutionArchive


class AuditLogger:
    """Writes tamper-evident experiment records under `runs/<run_id>/`."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.patches_dir = self.run_dir / "patches"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.patches_dir.mkdir(parents=True, exist_ok=True)
        self.trajectory_path = self.run_dir / "trajectory.jsonl"
        self.ledger_json_path = self.run_dir / "ledger.json"
        self.ledger_md_path = self.run_dir / "ledger.md"

    def log_event(self, event_type: str, iter_id: int, payload: dict[str, Any]) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "iter_id": iter_id,
            "event": event_type,
            "payload": payload,
        }
        with self.trajectory_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def save_patch(self, iter_id: int, status: str, diff_text: str) -> str:
        rel_name = f"iter_{iter_id:03d}_{status}.patch"
        out_path = self.patches_dir / rel_name
        out_path.write_text(diff_text, encoding="utf-8")
        return f"patches/{rel_name}"

    def write_ledger(
        self,
        run_meta: dict[str, Any],
        archive: EvolutionArchive,
    ) -> None:
        payload = {
            "meta": run_meta,
            "baseline": archive.baseline.to_dict() if archive.baseline else None,
            "best": archive.best.to_dict() if archive.best else None,
            "entries": [e.to_dict() for e in archive.entries],
        }
        self.ledger_json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        lines = [
            f"# InfiniRSIAgent 自主进化实验账本 — {run_meta.get('run_name', '')}",
            "",
            f"- **模型**: `{run_meta.get('model', '')}`",
            f"- **边端 Profile**: `{run_meta.get('edge_profile', '')}`",
            f"- **起始提交**: `{run_meta.get('baseline_commit', '')}`",
            f"- **最优提交**: `{archive.best.commit_sha if archive.best else ''}`",
            "",
            "| Iter | 状态 | 假设标题 | TPOT (ms) | TTFT (ms) | 吞吐 (tok/s) | 峰值内存 (MB) | 相对收益 | 备注 / 补丁 |",
            "| :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for e in archive.entries:
            m = e.metrics
            delta = (
                f"{e.improvement_pct:+.2f}%"
                if e.iter_id > 0 and e.status in {"accepted", "rejected_perf"} and m.tpot_ms > 0
                else "—"
            )
            note = e.failure_detail.replace("\n", " ")[:60] if e.failure_detail else e.patch_file
            lines.append(
                f"| {e.iter_id} | `{e.status}` | {e.title} | {m.tpot_ms:.3f} | "
                f"{m.ttft_ms:.3f} | {m.throughput_tok_s:.2f} | {m.peak_memory_mb:.1f} | "
                f"{delta} | {note} |"
            )
        self.ledger_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
