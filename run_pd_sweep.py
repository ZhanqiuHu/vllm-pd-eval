#!/usr/bin/env python3
"""PD accuracy sweep for PR validation.

Runs gsm8k accuracy tests across multiple model architectures and PD
configurations to validate KV cache transfer correctness.

Architecture coverage (ordered simplest -> hardest for fast failure isolation):
  1. Qwen3-0.6B           — standard attention, tiny
  2. Nemotron-3-Nano FP8  — HMA (Mamba+Attn), MoE, FP8
  3. granite-4.0-h-tiny   — HMA
  4. DeepSeek-V2-Lite     — MLA

PD configs (all fitting in 8 GPUs, TP sizes are powers of 2):
  Homo  TP: 1p1d (2G)  2p2d (4G)  4p4d (8G)
  Hetero TP: 2p1d (3G)  1p2d (3G)  4p1d (5G)  1p4d (5G)
             4p2d (6G)  2p4d (6G)

Per-model settings (expected score, async scheduling, conv state layout,
etc.) are defined in server_utils.py's MODELS dict — not duplicated here.

Profiles:
  --quick     Single-prompt sanity per config
  (default)   gsm8k 5-shot, homo TP only (1p1d 2p2d 4p4d)
  --full      gsm8k 5-shot, all homo + hetero TP configs

Usage:
  python run_pd_sweep.py                              # standard
  python run_pd_sweep.py --quick                      # smoke test
  python run_pd_sweep.py --full                       # thorough
  python run_pd_sweep.py --full --tag pr44455         # tag for PR
  python run_pd_sweep.py --models Qwen/Qwen3-0.6B    # single model
  python run_pd_sweep.py --configs 1p1d 2p1d 4p4d    # custom configs
  python run_pd_sweep.py --with-standalone            # add standalone baseline
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from server_utils import (
    RESET as _RESET,
    BOLD as _BOLD,
    DIM as _DIM,
    RED as _RED,
    GREEN as _GREEN,
    YELLOW as _YELLOW,
    CYAN as _CYAN,
    log,
    git_info,
    detect_total_gpus,
)

SCRIPT_DIR = Path(__file__).resolve().parent
RUN_LMEVAL = str(SCRIPT_DIR / "run_lm_eval.py")

SWEEP_MODELS = [
    ("std-attn", "Qwen/Qwen3-0.6B"),
    ("HMA",      "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8"),
    ("HMA",      "ibm-granite/granite-4.0-h-tiny"),
    ("MLA",      "deepseek-ai/DeepSeek-V2-Lite"),
]

HOMO_CONFIGS = ["1p1d", "2p2d", "4p4d"]
HETERO_CONFIGS = ["2p1d", "1p2d", "4p1d", "1p4d", "4p2d", "2p4d"]
ALL_CONFIGS = HOMO_CONFIGS + HETERO_CONFIGS


def gpu_requirement(config: str) -> int:
    if config == "standalone":
        return 1
    m = re.match(r"^(\d+)p(\d+)d$", config)
    if m:
        return int(m.group(1)) + int(m.group(2))
    return 2


@dataclass
class RunResult:
    model: str
    arch: str
    config: str
    exit_code: int
    elapsed_sec: float
    score: float | None = None
    cache_hit_rate: float | None = None
    error_count: int | None = None
    all_passed: bool | None = None
    results_dir: str | None = None

    @property
    def model_short(self) -> str:
        return self.model.split("/")[-1]

    @property
    def status(self) -> str:
        if self.exit_code != 0:
            return "CRASH"
        if self.all_passed is True:
            return "PASS"
        if self.all_passed is False:
            return "FAIL"
        return "???"


def parse_results_json(results_dir: str) -> dict:
    """Extract key metrics from a run_lm_eval results.json."""
    path = os.path.join(results_dir, "results.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}

    out: dict = {"all_passed": data.get("all_passed")}
    checks = data.get("checks", [])
    if not checks and "repeats" in data:
        for rep in data["repeats"]:
            checks.extend(rep.get("checks", []))

    for c in checks:
        name = c.get("name", "")
        if "Accuracy" in name:
            out["score"] = c.get("value")
        elif "cache hit rate" in name.lower():
            out["cache_hit_rate"] = c.get("value")
        elif "error" in name.lower():
            out["error_count"] = c.get("value")
    return out


def find_latest_results_dir() -> str | None:
    results_root = SCRIPT_DIR / "results"
    if not results_root.is_dir():
        return None
    dirs = sorted(
        (d for d in results_root.iterdir() if d.is_dir()),
        key=lambda d: d.name, reverse=True,
    )
    return str(dirs[0]) if dirs else None


def run_one(model: str, arch: str, config: str,
            quick: bool, tag: str | None,
            extra_serve_args: str | None) -> RunResult:
    """Run a single run_lm_eval.py invocation and parse results."""
    cmd = [sys.executable, RUN_LMEVAL, config, "--model", model]

    if quick:
        cmd.append("--quick")
    cmd.append("--skip-assertions")

    if tag:
        cmd.extend(["--tag", tag])
    if extra_serve_args:
        cmd.append(f"--extra-serve-args={extra_serve_args}")

    gpus_needed = gpu_requirement(config)
    short = model.split("/")[-1]
    log(f"  {short}  {config}  ({arch}, {gpus_needed} GPUs)", _CYAN)
    log(f"  cmd: {' '.join(cmd)}", _DIM)

    t0 = time.monotonic()
    result = subprocess.run(cmd)
    elapsed = time.monotonic() - t0

    rdir = find_latest_results_dir()
    metrics = parse_results_json(rdir) if rdir else {}

    return RunResult(
        model=model,
        arch=arch,
        config=config,
        exit_code=result.returncode,
        elapsed_sec=elapsed,
        score=metrics.get("score"),
        cache_hit_rate=metrics.get("cache_hit_rate"),
        error_count=metrics.get("error_count"),
        all_passed=metrics.get("all_passed"),
        results_dir=rdir,
    )


def print_sweep_summary(results: list[RunResult], sha: str, branch: str):
    W = 90
    print()
    log(f"{'=' * W}", _CYAN)
    log(f"  PD SWEEP SUMMARY  —  {branch} ({sha})")
    log(f"{'─' * W}", _CYAN)

    hdr = (f"  {'Model':<40} {'Config':>6}  {'Arch':>8}  "
           f"{'Score':>7}  {'HitRate':>7}  {'Errs':>4}  "
           f"{'Time':>6}  {'Status':>6}")
    log(hdr)
    log(f"{'─' * W}", _CYAN)

    passed = 0
    failed = 0
    for r in results:
        score_s = f"{r.score:.4f}" if r.score is not None else "  —"
        hr_s = (f"{r.cache_hit_rate:.1%}"
                if r.cache_hit_rate is not None else "  —")
        err_s = str(r.error_count) if r.error_count is not None else " —"
        mins = int(r.elapsed_sec) // 60
        secs = int(r.elapsed_sec) % 60
        time_s = f"{mins}m{secs:02d}s"

        if r.status == "PASS":
            status_s = f"{_GREEN}{_BOLD} PASS {_RESET}"
            passed += 1
        elif r.status == "CRASH":
            status_s = f"{_RED}{_BOLD}CRASH{_RESET}"
            failed += 1
        else:
            status_s = f"{_RED}{_BOLD} FAIL {_RESET}"
            failed += 1

        row = (f"  {r.model_short:<40} {r.config:>6}  {r.arch:>8}  "
               f"{score_s:>7}  {hr_s:>7}  {err_s:>4}  "
               f"{time_s:>6}  {status_s}")
        log(row)

    log(f"{'─' * W}", _CYAN)
    total = passed + failed
    color = _GREEN if failed == 0 else _RED
    log(f"  {color}{_BOLD}{passed}/{total} PASSED{_RESET}"
        f"  ({failed} failed)", color)
    log(f"{'=' * W}", _CYAN)
    print()


def build_slack_message(results: list[RunResult],
                        sha: str, branch: str, tag: str | None) -> str:
    passed = sum(1 for r in results if r.status == "PASS")
    total = len(results)
    failed = total - passed
    emoji = ":white_check_mark:" if failed == 0 else ":x:"
    tag_s = f" tag=`{tag}`" if tag else ""

    lines = [
        f"{emoji} *[PD Sweep]* `{branch}` @ `{sha}`{tag_s}",
        f"*{passed}/{total} passed* ({failed} failed)",
        "",
    ]
    for r in results:
        r_emoji = ":white_check_mark:" if r.status == "PASS" else ":x:"
        score_s = f"{r.score:.4f}" if r.score is not None else "—"
        lines.append(
            f"{r_emoji} `{r.model_short}` `{r.config}` "
            f"({r.arch}) score={score_s}"
        )
    return "\n".join(lines)


def _read_file_if_exists(path: str) -> str | None:
    try:
        with open(path) as f:
            val = f.read().strip()
        return val if val else None
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--quick", action="store_true",
        help="Single-prompt sanity per config (no gsm8k)")
    grp.add_argument(
        "--full", action="store_true",
        help="gsm8k 5-shot, all homo + hetero TP configs")

    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Override model list (default: all 4 architectures)")
    parser.add_argument(
        "--configs", nargs="+", default=None,
        help="Override PD configs (default: homo TP for standard, "
             "all homo+hetero for --full)")
    parser.add_argument(
        "--with-standalone", action="store_true",
        help="Add a standalone (non-PD) baseline for each model")
    parser.add_argument(
        "--tag", default=None,
        help="Tag appended to each run's results dir (e.g. pr44455)")
    parser.add_argument(
        "--extra-serve-args", default=None,
        help="Extra arguments forwarded to 'vllm serve'")
    parser.add_argument(
        "--slack-webhook", default=None,
        help="Slack webhook URL (also reads SLACK_WEBHOOK_URL env "
             "or ~/.slack_webhook_url)")
    args = parser.parse_args()

    sha, branch = git_info(SCRIPT_DIR)
    total_gpus = detect_total_gpus()

    # Resolve model list
    if args.models:
        arch_map = {m: a for a, m in SWEEP_MODELS}
        models = [(arch_map.get(m, "?"), m) for m in args.models]
    else:
        models = list(SWEEP_MODELS)

    # Resolve configs
    if args.configs:
        configs = args.configs
    elif args.full:
        configs = list(ALL_CONFIGS)
    else:
        configs = list(HOMO_CONFIGS)

    if args.with_standalone:
        configs = ["standalone"] + configs

    # Build run matrix, skip configs that exceed available GPUs
    matrix: list[tuple[str, str, str]] = []
    skipped: list[str] = []
    for arch, model in models:
        for config in configs:
            needed = gpu_requirement(config)
            if total_gpus > 0 and needed > total_gpus:
                skipped.append(
                    f"{model.split('/')[-1]} {config} "
                    f"(needs {needed}, have {total_gpus})")
                continue
            matrix.append((arch, model, config))

    # Banner
    mode = "quick" if args.quick else ("full" if args.full else "standard")
    log(f"{'=' * 70}")
    log(f"  PD ACCURACY SWEEP  —  {mode} mode")
    log(f"  Branch: {branch} ({sha})")
    log(f"  GPUs:   {total_gpus}x available")
    log(f"  Runs:   {len(matrix)} "
        f"({len(models)} models × {len(configs)} configs)")
    if args.tag:
        log(f"  Tag:    {args.tag}")
    log(f"{'=' * 70}")
    print()

    if skipped:
        for s in skipped:
            log(f"  SKIP: {s}", _YELLOW)
        print()

    # Execute
    results: list[RunResult] = []
    for i, (arch, model, config) in enumerate(matrix, 1):
        log(f"[{i}/{len(matrix)}]")
        r = run_one(model, arch, config,
                    quick=args.quick, tag=args.tag,
                    extra_serve_args=args.extra_serve_args)

        status_color = _GREEN if r.status == "PASS" else _RED
        log(f"  → {status_color}{_BOLD}{r.status}{_RESET} "
            f"(exit={r.exit_code}, {r.elapsed_sec:.0f}s)")
        print()
        results.append(r)

    # Summary
    print_sweep_summary(results, sha, branch)

    # Slack
    webhook = (args.slack_webhook
               or os.environ.get("SLACK_WEBHOOK_URL")
               or _read_file_if_exists(
                   os.path.expanduser("~/.slack_webhook_url")))
    if webhook:
        msg = build_slack_message(results, sha, branch, args.tag)
        try:
            from urllib.request import Request, urlopen
            payload = json.dumps({"text": msg}).encode()
            req = Request(webhook, payload,
                          {"Content-Type": "application/json"})
            urlopen(req, timeout=10)
            log("Slack summary sent.")
        except Exception as e:
            log(f"Slack notification failed: {e}", _YELLOW)

    # Write sweep-level results JSON
    results_root = SCRIPT_DIR / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    sweep_results_path = results_root / "sweep_latest.json"
    sweep_data = {
        "timestamp": datetime.now().isoformat(),
        "mode": mode,
        "branch": branch,
        "sha": sha,
        "tag": args.tag,
        "total_gpus": total_gpus,
        "passed": sum(1 for r in results if r.status == "PASS"),
        "failed": sum(1 for r in results if r.status != "PASS"),
        "runs": [
            {
                "model": r.model,
                "arch": r.arch,
                "config": r.config,
                "status": r.status,
                "exit_code": r.exit_code,
                "elapsed_sec": round(r.elapsed_sec, 1),
                "score": r.score,
                "cache_hit_rate": r.cache_hit_rate,
                "error_count": r.error_count,
                "results_dir": r.results_dir,
            }
            for r in results
        ],
    }
    with open(sweep_results_path, "w") as f:
        json.dump(sweep_data, f, indent=2)
    log(f"Sweep results: {sweep_results_path}")

    if any(r.status != "PASS" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
