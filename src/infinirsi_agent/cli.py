"""Command-line interface for InfiniRSIAgent."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

from .config import AgentConfig, BuildConfig, EdgeProfileConfig, EvaluationConfig, EvolutionConfig, LLMConfig
from .edge import create_edge_http_server
from .edge.runner_server import main as edge_runner_main
from .evolution import EvolutionOrchestrator
from .llm import InfiniLMClient, LLMMessage
from .mock import create_mock_infinilm_server, create_mock_target_repo, mock_edge_evaluator


def _cmd_validate_llm(args: argparse.Namespace) -> int:
    cfg = LLMConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        tool_mode=args.tool_mode,
        tool_call_parser=args.tool_call_parser,
        max_tokens=256,
        max_retries=1,
    )
    client = InfiniLMClient(cfg)
    health = client.health_check()
    print("[validate-llm] Health probe:", json.dumps(health, ensure_ascii=False))
    if not health.get("ok"):
        return 1

    tools = [
        {
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Connectivity check tool.",
                "parameters": {
                    "type": "object",
                    "properties": {"echo": {"type": "string"}},
                    "required": ["echo"],
                },
            },
        }
    ]
    resp = client.chat_completion(
        [
            LLMMessage(role="system", content="You are verifying tool calling."),
            LLMMessage(role="user", content="Call ping with echo='ok'."),
        ],
        tools=tools,
    )
    print(
        "[validate-llm] Chat OK:",
        json.dumps(
            {
                "attempts": resp.attempts,
                "finish_reason": resp.finish_reason,
                "tool_calls": [tc.to_openai_dict() for tc in resp.tool_calls],
                "content": resp.content,
            },
            ensure_ascii=False,
        ),
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = AgentConfig.from_file(args.config)
    profile_path = Path(cfg.edge_profile_path)
    if not profile_path.is_absolute():
        profile_path = (Path(args.config).resolve().parent.parent / profile_path).resolve()
        if not profile_path.is_file():
            profile_path = (Path.cwd() / cfg.edge_profile_path).resolve()
    profile = EdgeProfileConfig.from_file(profile_path)
    orch = EvolutionOrchestrator(
        cfg, profile, allow_dirty_repo=args.allow_dirty_repo
    )
    archive = orch.run()
    print(f"[run] Finished. Ledger: {orch.audit.ledger_md_path}")
    if archive.best:
        print(
            f"[run] Best: iter={archive.best.iter_id} ({archive.best.title}) "
            f"TPOT={archive.best.metrics.tpot_ms:.3f}ms "
            f"PeakMem={archive.best.metrics.peak_memory_mb:.1f}MB "
            f"commit={archive.best.commit_sha[:10]}"
        )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    project_root = Path(__file__).resolve().parents[2]
    profile_path = project_root / "configs" / "profiles" / "mock_edge_w4.json"
    profile = EdgeProfileConfig.from_file(profile_path)
    runs_dir = Path(args.runs_dir).resolve()

    with tempfile.TemporaryDirectory(prefix="infinirsi_demo_") as tmp:
        repo_dir = create_mock_target_repo(Path(tmp) / "target_repo")
        llm_srv = create_mock_infinilm_server(inject_transient_502=True)
        edge_srv = create_edge_http_server("127.0.0.1", 0, profile, evaluator=mock_edge_evaluator)

        llm_thread = threading.Thread(target=llm_srv.serve_forever, daemon=True)
        edge_thread = threading.Thread(target=edge_srv.serve_forever, daemon=True)
        llm_thread.start()
        edge_thread.start()

        try:
            llm_port = llm_srv.server_address[1]
            edge_port = edge_srv.server_address[1]
            cfg = AgentConfig(
                run_name="mock_demo_edge_w4",
                target_repo_path=str(repo_dir),
                program_prompt_path=str(project_root / "prompts" / "program.md"),
                system_prompt_path=str(project_root / "prompts" / "system_prompt.md"),
                runs_dir=str(runs_dir),
                llm=LLMConfig(
                    base_url=f"http://127.0.0.1:{llm_port}/v1",
                    model="Qwen3.8-27B",
                    tool_mode=args.tool_mode,
                    retry_backoff_s=0.01,
                    max_retries=2,
                ),
                build=BuildConfig(
                    command=f'"{sys.executable}" -m py_compile infinilm_w4_kernel.py',
                    cwd=str(repo_dir),
                    timeout_s=30.0,
                    max_build_retries=1,
                ),
                edge_profile_path=str(profile_path),
                edge_runner_url=f"http://127.0.0.1:{edge_port}",
                evaluation=EvaluationConfig(
                    min_improvement_pct=1.0,
                    primary_metric="tpot_ms",
                    max_peak_memory_mb=profile.memory_budget_mb,
                ),
                evolution=EvolutionConfig(
                    max_iterations=3,
                    max_steps_per_hypothesis=6,
                    target_files_hint=["infinilm_w4_kernel.py"],
                ),
            )
            run_id = f"mock_demo_{time.strftime('%Y%m%d_%H%M%S')}"
            orch = EvolutionOrchestrator(cfg, profile, run_id=run_id)
            orch.run()
            print(orch.audit.ledger_md_path.read_text(encoding="utf-8"))
            print(f"[demo] Audit directory: {orch.audit.run_dir}")
        finally:
            llm_srv.shutdown()
            edge_srv.shutdown()
            llm_srv.server_close()
            edge_srv.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="infinirsi-agent",
        description="InfiniRSIAgent — Cloud-Edge autonomous evolution agent for InfiniLM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run offline E2E Cloud-Edge evolution demo.")
    p_demo.add_argument("--runs-dir", default="runs", help="Directory for audit artifacts.")
    p_demo.add_argument(
        "--tool-mode",
        choices=["native_tools", "fenced"],
        default="native_tools",
        help="Tool-calling mode (native OpenAI tools or fenced JSON fallback).",
    )
    p_demo.set_defaults(func=_cmd_demo)

    p_run = sub.add_parser("run", help="Run autonomous evolution using a config JSON.")
    p_run.add_argument("--config", required=True, help="Path to agent config JSON.")
    p_run.add_argument("--allow-dirty-repo", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_val = sub.add_parser("validate-llm", help="Probe InfiniLM connectivity & tool calling.")
    p_val.add_argument("--base-url", required=True, help="InfiniLM base URL (e.g. http://host:8000/v1).")
    p_val.add_argument("--model", default="Qwen3.8-27B")
    p_val.add_argument("--api-key", default="EMPTY")
    p_val.add_argument("--tool-mode", choices=["native_tools", "fenced"], default="native_tools")
    p_val.add_argument("--tool-call-parser", default="qwen3_coder")
    p_val.set_defaults(func=_cmd_validate_llm)

    p_edge = sub.add_parser("serve-edge", help="Start standalone Edge Runner HTTP daemon.")
    p_edge.add_argument("--profile", required=True)
    p_edge.add_argument("--host", default="0.0.0.0")
    p_edge.add_argument("--port", type=int, default=8090)

    args = parser.parse_args(argv)
    if args.command == "serve-edge":
        return edge_runner_main(
            ["--profile", args.profile, "--host", args.host, "--port", str(args.port)]
        )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
