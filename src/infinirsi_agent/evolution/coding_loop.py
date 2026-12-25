"""Inner coding loop inspired by `SWE-agent/mini-swe-agent`."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..llm import InfiniLMClient, LLMMessage
from ..tools import RepoTools, ToolRegistry, ToolSpec
from .audit import AuditLogger


@dataclass
class CodingLoopResult:
    """Summary of one hypothesis generation/editing session."""

    finished: bool
    title: str = "untitled-opt"
    rationale: str = ""
    expected_gain: str = ""
    target_area: str = ""
    steps_used: int = 0
    edited: bool = False
    messages: list[LLMMessage] = field(default_factory=list)


class InnerCodingLoop:
    """Multi-turn tool-calling loop over repository tools using InfiniLM."""

    def __init__(
        self,
        llm_client: InfiniLMClient,
        repo_tools: RepoTools,
        system_prompt: str,
        program_prompt: str,
        audit: AuditLogger,
        max_steps: int = 8,
    ) -> None:
        self.llm_client = llm_client
        self.repo_tools = repo_tools
        self.system_prompt = system_prompt
        self.program_prompt = program_prompt
        self.audit = audit
        self.max_steps = max_steps

    def _build_registry(self, state: dict[str, Any]) -> ToolRegistry:
        registry = ToolRegistry()
        self.repo_tools.register_into(registry)

        def finish_hypothesis(
            title: str,
            rationale: str = "",
            expected_gain: str = "",
            target_area: str = "",
        ) -> dict[str, Any]:
            state["finished"] = True
            state["title"] = title
            state["rationale"] = rationale
            state["expected_gain"] = expected_gain
            state["target_area"] = target_area
            return {"ok": True, "status": "hypothesis_ready", "title": title}

        registry.register(
            ToolSpec(
                name="finish_hypothesis",
                description="Signal that edits for this single hypothesis are complete and ready to build/evaluate.",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Short hypothesis title."},
                        "rationale": {"type": "string", "description": "Technical root-cause rationale."},
                        "expected_gain": {"type": "string", "description": "Expected latency or memory improvement."},
                        "target_area": {"type": "string", "description": "Target area (e.g. w4_gemv, fusion, memory)."},
                    },
                    "required": ["title"],
                },
                handler=finish_hypothesis,
            )
        )
        return registry

    def _execute_steps(
        self,
        iter_id: int,
        messages: list[LLMMessage],
        registry: ToolRegistry,
        state: dict[str, Any],
        max_steps: int,
        phase: str,
    ) -> int:
        steps = 0
        tool_schemas = registry.schemas()
        while steps < max_steps and not state["finished"]:
            steps += 1
            resp = self.llm_client.chat_completion(messages, tools=tool_schemas, tool_choice="auto")
            self.audit.log_event(
                "llm_turn",
                iter_id,
                {
                    "phase": phase,
                    "step": steps,
                    "attempts": resp.attempts,
                    "finish_reason": resp.finish_reason,
                    "content": resp.content,
                    "tool_calls": [tc.to_openai_dict() for tc in resp.tool_calls],
                    "usage": resp.usage,
                },
            )
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=resp.content or None if resp.tool_calls else resp.content,
                    tool_calls=resp.tool_calls,
                )
            )
            if not resp.tool_calls:
                messages.append(
                    LLMMessage(
                        role="user",
                        content="Continue using the available tools, or call finish_hypothesis once your minimal patch is ready.",
                    )
                )
                continue

            for tc in resp.tool_calls:
                output = registry.execute(tc.name, tc.arguments)
                if tc.name in {"replace_in_file", "write_new_file"}:
                    try:
                        parsed = json.loads(output)
                        if parsed.get("ok"):
                            state["edited"] = True
                    except json.JSONDecodeError:
                        pass
                self.audit.log_event(
                    "tool_result",
                    iter_id,
                    {"phase": phase, "step": steps, "tool": tc.name, "args": tc.arguments, "output": output[:2000]},
                )
                messages.append(
                    LLMMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=output,
                    )
                )
        return steps

    def run_hypothesis(
        self,
        iter_id: int,
        archive_context: str,
        target_files_hint: list[str] | None = None,
    ) -> CodingLoopResult:
        state: dict[str, Any] = {
            "finished": False,
            "title": f"iter-{iter_id}-hypothesis",
            "rationale": "",
            "expected_gain": "",
            "target_area": "",
            "edited": False,
        }
        registry = self._build_registry(state)
        hint_block = (
            "\nSuggested focus files: " + ", ".join(target_files_hint)
            if target_files_hint
            else ""
        )
        user_prompt = (
            f"{self.program_prompt}\n\n"
            f"## Evolution Round {iter_id}\n"
            f"{archive_context}\n"
            f"{hint_block}\n\n"
            "Inspect the relevant files, apply ONE minimal, safe optimization patch, "
            "and then call `finish_hypothesis`."
        )
        messages = [
            LLMMessage(role="system", content=self.system_prompt),
            LLMMessage(role="user", content=user_prompt),
        ]
        steps = self._execute_steps(
            iter_id, messages, registry, state, self.max_steps, phase="hypothesis"
        )
        return CodingLoopResult(
            finished=bool(state["finished"]),
            title=str(state["title"]),
            rationale=str(state["rationale"]),
            expected_gain=str(state["expected_gain"]),
            target_area=str(state["target_area"]),
            steps_used=steps,
            edited=bool(state["edited"]),
            messages=messages,
        )

    def repair_build_error(
        self,
        iter_id: int,
        messages: list[LLMMessage],
        build_diagnostics: str,
        max_steps: int = 3,
    ) -> CodingLoopResult:
        state: dict[str, Any] = {
            "finished": False,
            "title": f"iter-{iter_id}-repair",
            "rationale": "",
            "expected_gain": "",
            "target_area": "build_repair",
            "edited": False,
        }
        registry = self._build_registry(state)
        messages.append(
            LLMMessage(
                role="user",
                content=(
                    "The cloud build / cross-compilation failed with these diagnostics:\n"
                    f"```\n{build_diagnostics}\n```\n"
                    "Diagnose the root cause, fix the code minimally, and call `finish_hypothesis`."
                ),
            )
        )
        steps = self._execute_steps(
            iter_id, messages, registry, state, max_steps, phase="build_repair"
        )
        return CodingLoopResult(
            finished=bool(state["finished"]),
            title=str(state["title"]),
            rationale=str(state["rationale"]),
            expected_gain=str(state["expected_gain"]),
            target_area=str(state["target_area"]),
            steps_used=steps,
            edited=bool(state["edited"]),
            messages=messages,
        )
