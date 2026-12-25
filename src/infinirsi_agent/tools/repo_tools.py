"""Workspace-rooted repository inspection and editing tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .registry import ToolRegistry, ToolSpec

_IGNORED_DIRS = frozenset(
    {".git", "__pycache__", ".venv", "venv", "node_modules", "runs", ".pytest_cache"}
)


class RepoTools:
    """Provides safe, workspace-contained file tools for the coding loop."""

    def __init__(self, repo_root: str | Path) -> None:
        self.repo_root = Path(repo_root).resolve()

    def _resolve(self, relative_path: str) -> Path:
        candidate = (self.repo_root / relative_path).resolve()
        try:
            candidate.relative_to(self.repo_root)
        except ValueError as exc:
            raise PermissionError(
                f"Path escapes target repository root: {relative_path}"
            ) from exc
        return candidate

    def list_files(self, subdir: str = ".", max_results: int = 100) -> dict[str, Any]:
        base = self._resolve(subdir)
        if not base.exists():
            return {"ok": False, "error": f"Directory not found: {subdir}"}
        files: list[str] = []
        for root, dirs, names in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS)
            for name in sorted(names):
                rel = (Path(root) / name).relative_to(self.repo_root).as_posix()
                files.append(rel)
                if len(files) >= max_results:
                    return {"ok": True, "files": files, "truncated": True}
        return {"ok": True, "files": files, "truncated": False}

    def search_code(
        self, query: str, subdir: str = ".", max_matches: int = 30
    ) -> dict[str, Any]:
        base = self._resolve(subdir)
        if not query:
            return {"ok": False, "error": "query must be non-empty"}
        matches: list[dict[str, Any]] = []
        needle = query.lower()
        for root, dirs, names in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS)
            for name in sorted(names):
                path = Path(root) / name
                try:
                    content = path.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                for line_no, line in enumerate(content.splitlines(), start=1):
                    if needle in line.lower():
                        matches.append(
                            {
                                "path": path.relative_to(self.repo_root).as_posix(),
                                "line": line_no,
                                "text": line[:200],
                            }
                        )
                        if len(matches) >= max_matches:
                            return {"ok": True, "matches": matches, "truncated": True}
        return {"ok": True, "matches": matches, "truncated": False}

    def read_file_slice(
        self, path: str, start_line: int = 1, end_line: int = 200
    ) -> dict[str, Any]:
        target = self._resolve(path)
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        lines = target.read_text(encoding="utf-8").splitlines()
        start = max(1, int(start_line))
        end = min(len(lines), max(start, int(end_line)))
        numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
        return {
            "ok": True,
            "path": path,
            "start_line": start,
            "end_line": end,
            "total_lines": len(lines),
            "content": "\n".join(numbered),
        }

    def replace_in_file(self, path: str, target: str, replacement: str) -> dict[str, Any]:
        file_path = self._resolve(path)
        if not file_path.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        content = file_path.read_text(encoding="utf-8")
        count = content.count(target)
        if count == 0:
            return {"ok": False, "error": f"Target snippet not found in {path}"}
        if count > 1:
            return {
                "ok": False,
                "error": f"Target snippet appears {count} times in {path}; provide more context",
            }
        updated = content.replace(target, replacement, 1)
        file_path.write_text(updated, encoding="utf-8")
        return {"ok": True, "path": path, "replaced": True}

    def write_new_file(self, path: str, content: str) -> dict[str, Any]:
        file_path = self._resolve(path)
        if file_path.exists():
            return {"ok": False, "error": f"File already exists: {path}"}
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return {"ok": True, "path": path, "created": True}

    def register_into(self, registry: ToolRegistry) -> None:
        registry.register(
            ToolSpec(
                name="list_files",
                description="List files inside the target repository directory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "subdir": {"type": "string", "description": "Relative directory path."},
                        "max_results": {"type": "integer", "description": "Maximum files to return."},
                    },
                },
                handler=self.list_files,
            )
        )
        registry.register(
            ToolSpec(
                name="search_code",
                description="Case-insensitive substring search across repository text files.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Substring to search for."},
                        "subdir": {"type": "string", "description": "Relative subdirectory."},
                        "max_matches": {"type": "integer", "description": "Maximum hits."},
                    },
                    "required": ["query"],
                },
                handler=self.search_code,
            )
        )
        registry.register(
            ToolSpec(
                name="read_file_slice",
                description="Read a line-numbered slice from a repository file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "start_line": {"type": "integer", "description": "1-based start line."},
                        "end_line": {"type": "integer", "description": "1-based end line."},
                    },
                    "required": ["path"],
                },
                handler=self.read_file_slice,
            )
        )
        registry.register(
            ToolSpec(
                name="replace_in_file",
                description="Replace an exact, unique snippet inside a repository file.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "target": {"type": "string", "description": "Exact unique existing text."},
                        "replacement": {"type": "string", "description": "Drop-in replacement text."},
                    },
                    "required": ["path", "target", "replacement"],
                },
                handler=self.replace_in_file,
            )
        )
        registry.register(
            ToolSpec(
                name="write_new_file",
                description="Create a new file inside the repository.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "content": {"type": "string", "description": "Full file content."},
                    },
                    "required": ["path", "content"],
                },
                handler=self.write_new_file,
            )
        )
