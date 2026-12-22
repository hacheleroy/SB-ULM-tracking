#!/usr/bin/env python3
"""Run or resume the frozen WP11aq comparison on Linux, one process per job."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = "sbulm.wp11aq_bound_cohort_comparison"
THREADS = dict.fromkeys(
    ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1"
)
# Canonical --case protocol JSON at 12bf9dec. Includes schedule, gates and input pins.
PROTOCOL_SHA256 = "402f96cf867a16ea584bab9586443e93e75d50bc29c54b46be3442058b187273"
STATUS = {
    True: "frozen_24_job_cohort_gate_passed_holdout_closed",
    False: "frozen_24_job_cohort_gate_failed_stop",
}


def invoke(lock_fd: int, case: str, *args: str) -> str:
    """Keep the lock in the child, even if the launcher is killed."""
    env = {**os.environ, **THREADS, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-m", MODULE, "--case", case, *args],
        cwd=ROOT, env=env, pass_fds=(lock_fd,), check=True, text=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout.strip()


def verdict(value: bool) -> str:
    if type(value) is not bool:
        raise ValueError("invalid gate value")
    return "PASS" if value else "FAIL"


def report(data: dict, protocol: dict, status: str) -> str:
    """Display the evaluator's decisions. Never pool medians or re-score the jobs."""
    cohort = data["cohort_comparison"]
    cases = data["cases"]
    bindings = protocol["bindings"]
    if (data["experiment"] != "wp11aq_bound_wp11al_cohort_comparison"
            or data["protocol"] != protocol or set(cases) != set(bindings)
            or data["status"] != status or status != STATUS[cohort["passed"]]):
        raise ValueError("unexpected aggregate or status")
    pooled = protocol["pooled_gate"]
    lines = [
        f"# WP11aq comparison — {verdict(cohort['passed'])}", "",
        f"`{status}`", "", "24 jobs · 12 matched pairs · WP8 closed", "",
        "| Cohort criterion | Observed | Required | Result |",
        "|---|---:|---:|---|",
    ]
    n = pooled["matched_pairs"]
    for key, threshold in (("pooled_full_joint_wins", "full_joint_tv_wins_at_least"),
                           ("pooled_simultaneous_modes", "simultaneous_mode_runs_at_least")):
        lines.append(f"| {key} | {cohort[key]}/{n} | ≥ {pooled[threshold]}/{n} "
                     f"| {verdict(cohort['gates'][key])} |")
    passed = sum(row["comparison"]["passed"] for row in cases.values())
    all_cases = verdict(cohort["gates"]["all_three_cases"])
    lines.append(f"| All cases | {passed}/3 | 3/3 | {all_cases} |")

    for name, binding in bindings.items():
        row = cases[name]
        comp = row["comparison"]
        seeds = list(map(str, binding["seeds"]))
        if (row["index"] != binding["index"] or set(row["runs"]) != set(seeds)
                or any(set(pair) != {"control", "candidate"} for pair in row["runs"].values())
                or set(comp["per_seed_modes"]) != set(seeds)):
            raise ValueError(f"incomplete aggregate for {name}")
        cpu = comp["median_cpu_seconds"]
        lines.extend([
            "", f"## {name} (index {row['index']}) — {verdict(comp['passed'])}", "",
            f"Paired full-joint TV wins {comp['paired_full_joint_wins']}/4 · "
            f"simultaneous modes {sum(comp['per_seed_modes'].values())}/4 · "
            f"median CPU ratio {cpu['candidate'] / cpu['control']:.5g}", "",
            "| Criterion | Result |", "|---|---|",
        ])
        for key, value in comp["gates"].items():
            lines.append(f"| {key} | {verdict(value)} |")
        lines.extend(["", "| Median | Control | Candidate | Change |", "|---|---:|---:|---:|"])
        for key, value in comp["control_medians"].items():
            other = comp["candidate_medians"][key]
            lines.append(f"| {key} | {value:.6g} | {other:.6g} | {other - value:+.6g} |")
        lines.extend(["", "| Seed | CPU ratio | Simultaneous modes |", "|---|---:|---|"])
        for seed, ratio in zip(seeds, comp["per_seed_cpu_ratios"], strict=True):
            lines.append(f"| {seed} | {ratio:.5g} | {verdict(comp['per_seed_modes'][seed])} |")
    lines.extend(["", "## Frozen per-case limits", "", "```json",
                  json.dumps(protocol["case_gate"], indent=2), "```", "",
                  f"Protocol SHA-256 `{PROTOCOL_SHA256}`", ""])
    return "\n".join(lines)


def execute(results: Path, *, check: bool = False, max_jobs: int = 24) -> int:
    runs = results / "wp11aq_bound_cohort_runs"
    output = results / "wp11aq_bound_cohort_comparison.json"
    runs.mkdir(exist_ok=True)
    with (runs / ".launcher.lock").open("a") as lock:
        fd = lock.fileno()
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another WP11aq launcher is active") from None
        stop = runs / ".STOP"
        if stop.exists():
            raise RuntimeError(f"comparison stopped, inspect {stop} before any further work")
        protocol = json.loads(invoke(fd, "protocol"))
        canonical = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(canonical).hexdigest() != PROTOCOL_SHA256:
            raise ValueError("WP11aq protocol differs from the frozen version")
        schedule = protocol["schedule"]
        directory = ("--run-dir", str(runs))
        # 'next' validates every saved result. Check progress independently to
        # prevent a repeated, skipped or premature terminal reply.
        done = len(list(runs.glob("*.json")))
        started = done
        while True:
            job = json.loads(invoke(fd, "next", *directory))["next"]
            expected = schedule[done] if done < len(schedule) else None
            if done > len(schedule) or job != expected:
                raise ValueError(f"unexpected next job {job!r} after {done} checkpoints")
            if job is None:
                break
            if output.exists() or output.with_suffix(".md").exists():
                raise ValueError("final output exists alongside incomplete checkpoints")
            name, arm, seed = job
            print(f"{done}/24 validated. Next job {name} {arm} {seed}", flush=True)
            if check or done - started >= max_jobs:
                return 0
            try:
                # The child enforces RLIMIT_CPU. A wall-clock timeout would change the rule.
                summary = invoke(fd, "run", *directory, "--observation", name,
                                 "--arm", arm, "--seed", str(seed))
            except subprocess.CalledProcessError as exc:
                if exc.returncode not in (-signal.SIGINT, -signal.SIGTERM, -signal.SIGHUP):
                    stop.write_text(f"{job!r} failed with return code {exc.returncode}\n")
                raise
            print(summary, flush=True)
            done += 1

        print("24/24 validated.", flush=True)
        if check:
            return 0
        status = invoke(fd, "aggregate", *directory, "--output", str(output))
        data = json.loads(output.read_text(encoding="utf-8"))
        markdown = report(data, protocol, status)
        path = output.with_suffix(".md")
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text(markdown, encoding="utf-8")
        temporary.replace(path)
        print(f"{status}\n{path}")
        return 0 if data["cohort_comparison"]["passed"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate and show progress only")
    mode.add_argument("--max-jobs", type=int, default=24, choices=range(1, 25), metavar="N",
                      help="pause after N new jobs (1-24), aggregate if complete")
    args = parser.parse_args()
    try:
        return execute(ROOT / "results", check=args.check, max_jobs=args.max_jobs)
    except KeyboardInterrupt:
        print("Interrupted. Run --check before resuming.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, subprocess.CalledProcessError, ValueError,
            KeyError, TypeError, ZeroDivisionError) as exc:
        print(f"WP11aq stopped. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
