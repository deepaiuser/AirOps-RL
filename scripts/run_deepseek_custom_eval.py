"""Run the frozen custom Airline test set with the DeepSeek user simulator."""
import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from airline_agent import ROOT
from verify_airline_custom_eval import load


def read_trace(trace):
    try:
        data = json.loads(trace.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if (not isinstance(data, dict) or not isinstance(data.get("stop_reason"), str)
            or not isinstance(data.get("reward"), (int, float))
            or data["stop_reason"] in {"agent_api_error", "user_simulator_error"}):
        return None
    return data


def save_summary(cases, directory):
    groups = defaultdict(list)
    missing = []
    for case in cases:
        trace = read_trace(directory / f"{case['id']}.json")
        if trace is None:
            missing.append(case["id"])
            continue
        groups["all"].append(trace)
        groups[case["group"]].append(trace)
        groups[f"family/{case['family']}"].append(trace)
    metrics = {}
    for label, traces in groups.items():
        completed = sum(trace["stop_reason"] == "user_done" for trace in traces)
        passes = sum(trace["reward"] == 1.0 for trace in traces)
        metrics[label] = {"traces": len(traces), "user_done": completed,
                          "db_pass": passes, "db_pass_rate": passes / len(traces)}
    report = {"total_cases": len(cases), "missing_or_api_error": missing,
              "metrics": metrics, "metric_scope": "database_end_state_only"}
    target = directory / "summary.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return report


def run_task(task_id, trace, args, env):
    command = [
        sys.executable, "-u", "-X", "utf8", str(ROOT / "scripts/tau2_airline.py"),
        "--custom-eval", "--task-id", task_id, "--model", args.agent_model,
        "--user-simulator", "deepseek", "--max-turns", str(args.max_turns),
        "--trace", str(trace),
    ]
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as process:
        for line in process.stdout:
            print(f"[{task_id}] {line.rstrip()}", flush=True)
        return process.wait()


def run_pending(cases, directory, args, env):
    pending = iter((index, case["id"], directory / f"{case['id']}.json")
                   for index, case in enumerate(cases, start=1)
                   if read_trace(directory / f"{case['id']}.json") is None)
    active = {}
    failed = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        def fill_slots():
            while len(active) < args.concurrency:
                item = next(pending, None)
                if item is None:
                    break
                index, task_id, trace = item
                print(f"[{index}/{len(cases)}] {task_id}", flush=True)
                active[pool.submit(run_task, task_id, trace, args, env)] = (task_id, trace)

        fill_slots()
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                task_id, trace = active.pop(future)
                try:
                    code = future.result()
                    if code != 0 or read_trace(trace) is None:
                        failed.append(task_id)
                        print(f"[{task_id}] Incomplete (exit {code}).", flush=True)
                except OSError as error:
                    failed.append(task_id)
                    print(f"[{task_id}] {error}", flush=True)
            report = save_summary(cases, directory)
            print(json.dumps(report["metrics"].get("all", {"traces": 0})), flush=True)
            if not failed:
                fill_slots()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--agent-model", default="deepseek-flash")
    parser.add_argument("--agent-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum simultaneous tasks.")
    parser.add_argument("--task-id", action="append", help="Run only this case; repeat for multiple IDs.")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1.")
    cases, _ = load()
    if args.task_id:
        if args.output is None:
            parser.error("--task-id requires --output for the subset results")
        selected = set(args.task_id)
        unknown = selected - {case["id"] for case in cases}
        if unknown:
            parser.error(f"Unknown task IDs: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in selected]
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LOGURU_LEVEL", "ERROR")
    default_agent = args.agent_base.rstrip("/") == "https://api.deepseek.com/v1"
    if not default_agent and args.output is None:
        parser.error("--agent-base with a different endpoint requires a separate --output directory")
    if args.thinking and default_agent:
        parser.error("--thinking is currently supported only with the vLLM Agent endpoint")
    env = os.environ.copy()
    env.update(AIRLINE_API_BASE=args.agent_base,
               AIRLINE_ENABLE_THINKING=str(int(args.thinking)),
               AIRLINE_MAX_TOKENS=str(args.max_tokens))
    key = env.get("DEEPSEEK_API_KEY") or (env.get("AIRLINE_API_KEY") if default_agent else None)
    if not key:
        parser.error("Set DEEPSEEK_API_KEY in this PowerShell session before running the suite.")
    env["DEEPSEEK_API_KEY"] = key
    if default_agent:
        env["AIRLINE_API_KEY"] = key
    else:
        env.pop("AIRLINE_API_KEY", None)

    directory = (args.output or ROOT / "outputs/deepseek_flash_custom150").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    failed = run_pending(cases, directory, args, env)
    report = save_summary(cases, directory)
    if failed:
        print(f"Incomplete tasks: {', '.join(failed)}. Rerun the same command to resume.", flush=True)
    print(directory / "summary.json")
    return int(bool(failed or report["missing_or_api_error"]))


if __name__ == "__main__":
    raise SystemExit(main())
