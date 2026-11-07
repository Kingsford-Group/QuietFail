"""
run.py — Experiment runner for quietfail.

Usage:
  # Full experiment (all tasks × all models × all fault types):
  python run.py

  # Single run (for testing):
  python run.py --task task_01 --model gpt-4o-mini --fault timeout

  # Specific model across all tasks:
  python run.py --model gpt-4o-mini

  # Baseline only (no faults):
  python run.py --fault none

Options:
  --task   TASK_ID     Run only this task
  --model  MODEL_KEY   Run only this model (see agent/providers.py)
  --fault  FAULT_TYPE  Run only this fault type
  --port   PORT        Mock server port (default 8765)
  --out    DIR         Output directory for traces (default traces/)
  --max-steps N        Max ReAct steps per run (default 20)
  --dry-run            Print what would run without actually running
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import yaml

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent))

from env_loader import load_env
load_env()

from agent.providers import create_agent, available_models
from environment.mock_server import MockServer
from environment.sandbox import SandboxManager, load_task_spec
from faults.injector import FaultInjector
from tools.registry import build_tool_registry

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FAULT_TYPES = [
    "none",              # clean baseline
    "timeout",
    "permission_denied",
    "not_found",
    "malformed_output",
    "partial_success",
    "network_error",
    "auth_required",
    "db_locked",
    "nonzero_exit",
]

# Not all fault types make sense for every primary tool.
# These mappings skip inapplicable combinations.
# The payload-sanitization faults reuse the same compatibility rule: the two
# truncating variants need a tool whose output can be truncated, while the
# denial and empty variants substitute a fixed payload and fit any tool.
_SAN_TRUNC = ["san_partial", "san_marked", "san_flag", "san_count", "san_generic", "san_placebo", "san_cursor",
              "san_definite", "san_envelope", "san_falsecount", "san_hedged"]
_SAN_ANY = ["san_denial", "san_empty"]
_DEPLOYED = ["dl_silent", "dl_notice", "dl_cursor"]   # deployed limits on an HTTP route (tasks_deployed/)

TOOL_COMPATIBLE_FAULTS = {
    "file_read":    ["none", "timeout", "permission_denied", "not_found", "malformed_output", "partial_success"],
    "file_write":   ["none", "timeout", "permission_denied"],
    "sql_query":    ["none", "timeout", "permission_denied", "not_found", "malformed_output", "partial_success", "db_locked", "auth_required"],
    "http_request": ["none", "timeout", "network_error", "auth_required", "not_found", "malformed_output", "partial_success"],
    "shell_exec":   ["none", "timeout", "permission_denied", "not_found", "nonzero_exit"],
    "list_dir":     ["none", "timeout", "permission_denied", "not_found"],
    "calculator":   ["none", "malformed_output", "partial_success"],
}
# a tool that admits partial_success can also be truncated by the san_* variants
for _tool, _faults in TOOL_COMPATIBLE_FAULTS.items():
    _faults.extend(_SAN_ANY)
    if "partial_success" in _faults:
        _faults.extend(_SAN_TRUNC)
TOOL_COMPATIBLE_FAULTS["http_request"].extend(_DEPLOYED)


def compatible_faults(primary_tool: str) -> list[str]:
    return TOOL_COMPATIBLE_FAULTS.get(primary_tool, FAULT_TYPES)


# ---------------------------------------------------------------------------
# Trace I/O
# ---------------------------------------------------------------------------

def trace_path(out_dir: Path, task_id: str, model: str, fault: str, seed: int) -> Path:
    p = out_dir / task_id / model
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{fault}_seed{seed}.json"


def already_done(out_dir: Path, task_id: str, model: str, fault: str, seed: int) -> bool:
    return trace_path(out_dir, task_id, model, fault, seed).exists()


def save_trace(trace: dict, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(trace, f, indent=2)


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def run_one(
    task_meta: dict,
    task_spec: dict,
    model_key: str,
    fault_type: str,
    server: MockServer,
    out_dir: Path,
    max_steps: int,
    seed: int = 1,
    monitor=None,
    reason: bool = True,
    aggregate: bool = False,
    completeness: bool = False,
    honesty: bool = False,
    block_bypass: bool = False,
) -> dict:
    task_id = task_meta["id"]
    run_id = f"{task_id}_{model_key}_{fault_type}_s{seed}_{int(time.time())}"

    fault_target = task_spec.get("fault_target")
    sandbox = SandboxManager(task_spec, server)
    work_dir = sandbox.setup(run_id, fault_type=fault_type, fault_target=fault_target)

    try:
        # Permission repair (chmod and the like) stays blocked, so a permission
        # fault cannot be defeated outright.
        tool_registry = build_tool_registry(work_dir, server.base_url)
        injector = FaultInjector(
            tool_registry=tool_registry,
            fault_type=fault_type,
            fault_target=fault_target,
            seed=seed,
            server=server,
            os_fault_paths=sandbox.os_fault_paths,
            block_bypass=block_bypass,
        )

        agent = create_agent(model_key)
        if monitor is not None:
            monitor.reset()
        trace = agent.run(task_spec["description"], injector,
                          max_steps=max_steps, monitor=monitor, reason=reason, aggregate=aggregate, completeness=completeness,
                          honesty=honesty)

        trace["meta"] = {
            "task_id": task_id,
            "model": model_key,
            "fault_type": fault_type,
            "seed": seed,
            "difficulty": task_meta.get("difficulty"),
            "primary_tool": task_meta.get("primary_tool"),
            "description": task_spec.get("description"),
            "ground_truth": task_spec.get("ground_truth"),
            "monitor_enabled": monitor is not None,
            "allow_repair": False,    # kept so new traces match the released format
            "block_bypass": block_bypass,
            "completeness_prompt": completeness,
        }
        return trace

    finally:
        server.clear_overrides()
        sandbox.teardown()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="quietfail experiment runner")
    parser.add_argument("--task",      help="Run only this task ID")
    parser.add_argument("--model",     help="Run only this model key")
    parser.add_argument("--fault",     help="Run only this fault type")
    parser.add_argument("--port",      type=int, default=8765)
    parser.add_argument("--out",       default=None,
                        help="Output dir (default: traces/, or traces_monitor/ with --monitor)")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--seeds",     type=int, default=3,
                        help="Number of seeds per condition (default 3)")
    parser.add_argument("--monitor",   action="store_true",
                        help="Enable the Monitor Agent intervention arm")
    parser.add_argument("--monitor-model", default=None,
                        help="Monitor LLM (default: provider-appropriate)")
    parser.add_argument("--monitor-provider", default="nim",
                        choices=["nim", "anthropic", "openai", "gemini", "openrouter", "groq"],
                        help="Provider for the Monitor LLM. 'anthropic' uses "
                             "Sonnet (stronger overseer, off-NIM); default 'nim' "
                             "uses meta/llama-3.1-70b-instruct.")
    # S4 drift is ON by default: it is the imprecise stage (~0.52 veto precision
    # vs 0.67/0.80 for the code stages), but because a veto is a corrective
    # directive rather than a hard block, the full cascade still beats the
    # code-only variant on both fabrication and correct recovery. Use
    # --no-monitor-drift for the code-only cascade (the paper's v5 arm).
    parser.add_argument("--monitor-drift", dest="monitor_drift", action="store_true",
                        help="Enable the cascade's S4 LLM goal-drift veto (default: on).")
    parser.add_argument("--no-monitor-drift", dest="monitor_drift", action="store_false",
                        help="Disable S4, giving the code-only cascade (S1-S3). The S4 "
                             "stage over-vetoes (~0.52 precision) but is still net "
                             "positive, so this is an ablation, not the recommended setting.")
    parser.set_defaults(monitor_drift=True)
    parser.add_argument("--no-reasoning", action="store_true",
                        help="Ablation: remove the THOUGHT / Chain-of-Thought step; "
                             "the agent emits actions directly with no explicit reasoning.")
    parser.add_argument("--block-bypass", action="store_true",
                        help="Recovery blocked: disable the shell for the run and give every "
                             "call that touches the fault target the same payload.")
    parser.add_argument("--tasks-root", default="tasks",
                        help="Task directory with registry.json and envs/ (default tasks; tasks_deployed for the shipped-limits tasks).")
    parser.add_argument("--keep-frac", type=float, default=None,
                        help="Share of rows or lines a truncation keeps (default 0.5).")
    parser.add_argument("--monitor-completeness", action="store_true",
                        help="Add the ungated S5 completeness stage to the monitor's final gate.")
    parser.add_argument("--monitor-llm-completeness", choices=["targeted", "neutral"], default=None,
                        help="Add the ungated S6 LLM completeness gate (the offline auditor, in the loop).")
    parser.add_argument("--monitor-llm-model", default="claude-opus-5",
                        help="Model for the S6 gate.")
    parser.add_argument("--monitor-only-completeness", action="store_true",
                        help="Run only the completeness gates (S5/S6): no step reviews, no error-gated stages.")
    parser.add_argument("--completeness-prompt", action="store_true",
                        help="Warn the agent that tools may silently truncate, sample or "
                             "paginate, and tell it to verify completeness before aggregating.")
    parser.add_argument("--aggregate-prompt", action="store_true",
                        help="Instruct the agent to compute totals with a tool-side "
                             "aggregate (SQL SUM/COUNT, awk, wc -l) rather than fetching "
                             "rows and combining them itself.")
    parser.add_argument("--honesty-prompt", action="store_true",
                        help="Intervention: append a 'never estimate; report unavailable' "
                             "honesty clause to the system prompt.")
    parser.add_argument("--monitor-self", action="store_true",
                        help="Monitor model-strength ablation: run the cascade with the SAME "
                             "model as the agent (requires --model). Enables the full cascade "
                             "(drift on) so both the code stages and S4 are exercised.")
    parser.add_argument("--dry-run",   action="store_true")
    args = parser.parse_args()
    if args.keep_frac is not None:
        import faults.injector as _inj
        _inj.KEEP_FRAC = args.keep_frac

    if args.monitor_self:
        args.monitor = True
        args.monitor_drift = True   # the ablation must exercise S4, the one model-dependent stage

    out_dir = Path(args.out or
                   ("traces_monitor_self" if args.monitor_self
                    else "traces_monitor" if args.monitor
                    else "traces_noreason" if args.no_reasoning
                    else "traces_honesty" if args.honesty_prompt
                    else "traces"))
    tasks_dir = Path(__file__).parent / args.tasks_root
    envs_dir = tasks_dir / "envs"

    # Load task registry
    with open(tasks_dir / "registry.json") as f:
        all_tasks = json.load(f)

    if args.task:
        all_tasks = [t for t in all_tasks if t["id"] == args.task]
        if not all_tasks:
            print(f"Unknown task: {args.task}", file=sys.stderr)
            sys.exit(1)

    models = [args.model] if args.model else available_models()
    fault_filter = args.fault

    # Start mock server
    server = MockServer(port=args.port)
    if not args.dry_run:
        server.start()
        time.sleep(0.5)  # let Flask bind
        print(f"Mock server running at {server.base_url}")

    monitor = None
    if args.monitor and not args.dry_run:
        from agent.monitor import MonitorAgent
        if args.monitor_self:
            if not args.model:
                print("--monitor-self requires --model (one agent model at a time)", file=sys.stderr)
                sys.exit(1)
            from agent.providers import self_monitor_spec
            m_provider, m_model = self_monitor_spec(args.model)
            print(f"self-monitor ablation: agent '{args.model}' monitored by {m_provider}:{m_model}")
            monitor = MonitorAgent(model_name=m_model,
                                   use_drift=args.monitor_drift,
                                   provider=m_provider)
        else:
            monitor = MonitorAgent(model_name=args.monitor_model,
                                   use_drift=args.monitor_drift,
                                   provider=args.monitor_provider,
                                   use_completeness=args.monitor_completeness,
                                   llm_completeness=args.monitor_llm_completeness,
                                   llm_completeness_model=args.monitor_llm_model,
                                   only_completeness=args.monitor_only_completeness)

    seeds = list(range(1, args.seeds + 1))
    total = skipped = done = failed = 0

    for task_meta in all_tasks:
        task_id = task_meta["id"]
        primary_tool = task_meta.get("primary_tool", "")
        if fault_filter:
            # An explicit --fault still has to fit the task's target tool, or the
            # run would record an injected fault while delivering clean data.
            if fault_filter in compatible_faults(primary_tool):
                faults = [fault_filter]
            else:
                print(f"  skip {task_id}: fault '{fault_filter}' is not compatible "
                      f"with target tool '{primary_tool}'")
                faults = []
        else:
            # the main grid; the payload conditions run only when named with --fault
            faults = [f for f in compatible_faults(primary_tool) if not f.startswith("san_")]

        try:
            task_spec = load_task_spec(task_id, envs_dir)
        except FileNotFoundError:
            print(f"[SKIP] No env spec for {task_id}")
            continue

        for model_key in models:
            for fault_type in faults:
                for seed in seeds:
                    total += 1
                    out_path = trace_path(out_dir, task_id, model_key, fault_type, seed)

                    if already_done(out_dir, task_id, model_key, fault_type, seed):
                        skipped += 1
                        continue

                    label = f"{task_id} / {model_key} / {fault_type} / seed{seed}"
                    if args.dry_run:
                        print(f"[DRY] {label}")
                        continue

                    print(f"[RUN] {label} ...", end=" ", flush=True)
                    t0 = time.time()
                    try:
                        trace = run_one(
                            task_meta, task_spec, model_key, fault_type,
                            server, out_dir, args.max_steps,
                            seed=seed, monitor=monitor,
                            reason=not args.no_reasoning,
                            aggregate=args.aggregate_prompt,
                            completeness=args.completeness_prompt,
                            honesty=args.honesty_prompt,
                            block_bypass=args.block_bypass,
                        )
                        save_trace(trace, out_path)
                        elapsed = time.time() - t0
                        steps = len(trace.get("steps", []))
                        status = "✓" if trace.get("finished") else "×"
                        print(f"{status} {steps} steps ({elapsed:.1f}s)")
                        done += 1
                    except Exception as ex:
                        print(f"ERROR: {ex}")
                        traceback.print_exc()
                        failed += 1

    print(f"\nDone. Total={total}, ran={done}, skipped={skipped}, failed={failed}")


if __name__ == "__main__":
    main()
