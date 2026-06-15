#!/usr/bin/env python3
"""PD Disagg — lm_eval Accuracy Validation

Launches vLLM server(s) and runs lm_eval gsm8k 5-shot with automated
pass/fail assertions for accuracy, KV transfer hit rate, and error checking.

Modes:
  standalone  — Single vLLM server (no P/D)
  1p1d, 1p2d, 2p1d, 2p2d, etc. — P/D with proxy

Usage:
  python run_lm_eval.py standalone --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8
  python run_lm_eval.py 1p1d --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8
  python run_lm_eval.py 2p2d --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 --num-prefill 2 --num-decode 2
  python run_lm_eval.py 1p1d --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 --quick     # single prompt only
  python run_lm_eval.py 1p1d --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 --limit 100 # subset

Results: results/<timestamp>_<config>/
"""

import argparse
import atexit
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from server_utils import (
    MODELS,
    RESET as _RESET,
    BOLD as _BOLD,
    DIM as _DIM,
    RED as _RED,
    GREEN as _GREEN,
    YELLOW as _YELLOW,
    CYAN as _CYAN,
    log,
    git_info,
    parse_config,
    detect_total_gpus,
    reserve_gpus,
    find_free_ports,
    _kill_tree,
    _colorize,
)

# ── Constants ────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).resolve().parent


def _detect_vllm_root() -> Path | None:
    """Auto-detect vLLM source root from the installed vllm package.

    Returns the root directory if the proxy script is found there,
    otherwise None (caller should use --vllm-root).
    """
    try:
        import vllm
        root = Path(vllm.__file__).resolve().parent.parent
        proxy = root / "tests" / "v1" / "kv_connector" / "nixl_integration" / "toy_proxy_server.py"
        if proxy.exists():
            return root
    except ImportError:
        pass
    return None


TASK = "gsm8k"
NUM_FEWSHOT = 5
NUM_CONCURRENT = 100
FILTER = "exact_match,strict-match"
RTOL = 0.03
CACHE_HIT_RATE_THRESHOLD = 0.99

_child_procs: list[subprocess.Popen] = []
_server_procs: list[subprocess.Popen] = []
_reserved_gpu_ids: str | None = None
_cleanup_done = False


# ── GPU reservation (wraps server_utils.reserve_gpus with local tracking) ─

def _reserve_gpus_tracked(num_gpus: int) -> list[int]:
    """Reserve GPUs and track the reservation for cleanup."""
    global _reserved_gpu_ids
    gpu_ids = reserve_gpus(num_gpus)
    _reserved_gpu_ids = ",".join(str(g) for g in gpu_ids)
    return gpu_ids


def release_gpus():
    global _reserved_gpu_ids
    if _reserved_gpu_ids:
        log(f"Releasing GPUs: {_reserved_gpu_ids}")
        subprocess.run(["chg", "release"], capture_output=True, timeout=30)
        _reserved_gpu_ids = None


# ── Process management (uses module-level globals) ───────────────────────

def cleanup():
    global _cleanup_done
    if _cleanup_done:
        return
    _cleanup_done = True
    log("Cleaning up servers...")
    for proc in _child_procs:
        _kill_tree(proc.pid)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    _child_procs.clear()
    _server_procs.clear()
    release_gpus()
    log("Cleanup done.")


def start_process(cmd: list[str], env: dict, log_file: str,
                  label: str, is_server: bool = True) -> subprocess.Popen:
    full_env = os.environ.copy()
    full_env.update(env)
    fh = open(log_file, "w")
    proc = subprocess.Popen(
        cmd, env=full_env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def _tee(proc, fh, label):
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace")
                ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                fh.write(f"[{ts}] [{label}] {line}")
                fh.flush()
                colored = _colorize(line, label)
                if colored is not None:
                    print(colored, end="", flush=True)
        except (ValueError, OSError):
            pass
        finally:
            fh.close()

    threading.Thread(target=_tee, args=(proc, fh, label), daemon=True).start()
    _child_procs.append(proc)
    if is_server:
        _server_procs.append(proc)
    return proc


def wait_for_server(port: int, timeout: int = 2400) -> bool:
    log(f"Waiting for server on port {port}...")
    start = time.time()
    while time.time() - start < timeout:
        try:
            resp = urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            body = resp.read().decode()
            if '"id"' in body:
                elapsed = int(time.time() - start)
                log(f"Server on port {port} ready ({elapsed}s)")
                return True
        except (URLError, OSError, TimeoutError):
            pass
        time.sleep(5)
    log(f"TIMEOUT: Server on port {port} not ready after {timeout}s", _RED)
    return False


# ── Assertions / Validation ─────────────────────────────────────────────

def scrape_prometheus_metrics(port: int) -> dict[str, float]:
    """Scrape Prometheus metrics from a vLLM server's /metrics endpoint."""
    metrics = {}
    try:
        resp = urlopen(f"http://localhost:{port}/metrics", timeout=10)
        body = resp.read().decode()
        for line in body.split("\n"):
            if line.startswith("#") or not line.strip():
                continue
            match = re.match(r'^(\S+?)(?:\{[^}]*\})?\s+([\d.eE+\-]+)', line)
            if match:
                name, val = match.group(1), match.group(2)
                try:
                    fval = float(val)
                    metrics[name] = metrics.get(name, 0.0) + fval
                except ValueError:
                    pass
    except (URLError, OSError, TimeoutError) as e:
        log(f"Failed to scrape metrics from port {port}: {e}", _YELLOW)
    return metrics


def check_cache_hit_rate(decoder_ports: list[int]) -> tuple[bool, float, str]:
    """Check external KV transfer cache hit rate across all decoder instances.

    Returns (passed, hit_rate, detail_msg).
    """
    total_queries = 0.0
    total_hits = 0.0

    for port in decoder_ports:
        metrics = scrape_prometheus_metrics(port)
        queries = metrics.get("vllm:external_prefix_cache_queries_total",
                              metrics.get("vllm:external_prefix_cache_queries", 0))
        hits = metrics.get("vllm:external_prefix_cache_hits_total",
                           metrics.get("vllm:external_prefix_cache_hits", 0))
        total_queries += queries
        total_hits += hits

    if total_queries == 0:
        return False, 0.0, "No external cache queries recorded"

    hit_rate = total_hits / total_queries
    passed = hit_rate >= CACHE_HIT_RATE_THRESHOLD
    detail = (f"hits={total_hits:.0f}, queries={total_queries:.0f}, "
              f"rate={hit_rate:.4f} (threshold={CACHE_HIT_RATE_THRESHOLD})")
    return passed, hit_rate, detail


def scan_logs_for_errors(results_dir: str, log_files: list[str]) -> tuple[bool, int, list[str]]:
    """Scan server log files for errors and write consolidated errors.txt.

    Returns (passed, error_count, error_samples).
    """
    nixl_error_patterns = [
        "transfer_setup_failed",
        "NIXL_ERR_INVALID_PARAM",
        "length mismatch",
        "remote index out of range",
        "nixlInvalidParamError",
    ]
    general_error_patterns = [
        "Traceback (most recent call last)",
        "RuntimeError:",
        "AssertionError:",
        "CUDA error",
        "OutOfMemoryError",
        "NCCL error",
        "Segmentation fault",
        "Killed",
        "SIGKILL",
        "SIGABRT",
    ]
    all_patterns = nixl_error_patterns + general_error_patterns

    nixl_error_count = 0
    error_samples = []
    all_error_lines: list[str] = []
    in_traceback = False
    tb_buffer: list[str] = []
    tb_source = ""

    for log_file in log_files:
        path = os.path.join(results_dir, log_file)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                stripped = line.strip()

                if "Traceback (most recent call last)" in stripped:
                    in_traceback = True
                    tb_buffer = [f"[{log_file}] {stripped}"]
                    tb_source = log_file
                    continue

                if in_traceback:
                    tb_buffer.append(f"[{tb_source}] {stripped}")
                    if stripped and not stripped.startswith("File ") and \
                       not stripped.startswith("raise ") and \
                       not stripped.startswith("self.") and \
                       not stripped.startswith("return ") and \
                       "Traceback" not in stripped and \
                       len(tb_buffer) > 2:
                        all_error_lines.extend(tb_buffer)
                        all_error_lines.append("")
                        in_traceback = False
                        tb_buffer = []
                    continue

                for pattern in all_patterns:
                    if pattern in stripped:
                        entry = f"[{log_file}] {stripped[:300]}"
                        all_error_lines.append(entry)
                        if pattern in nixl_error_patterns:
                            nixl_error_count += 1
                        if len(error_samples) < 5:
                            error_samples.append(f"[{log_file}] {stripped[:200]}")
                        break

    if tb_buffer:
        all_error_lines.extend(tb_buffer)

    errors_path = os.path.join(results_dir, "errors.txt")
    with open(errors_path, "w") as f:
        if all_error_lines:
            f.write(f"# Errors extracted from server logs\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n")
            f.write(f"# Total error lines: {len(all_error_lines)}\n")
            f.write(f"# NIXL transfer errors: {nixl_error_count}\n\n")
            for line in all_error_lines:
                f.write(line + "\n")
        else:
            f.write("# No errors found in server logs.\n")
            f.write(f"# Scanned: {', '.join(log_files)}\n")

    total_errors = len([l for l in all_error_lines if l.strip()])
    if all_error_lines:
        log(f"Error log written: {errors_path} ({total_errors} lines)")

    passed = nixl_error_count == 0 and not any(
        any(p in l for p in general_error_patterns) for l in all_error_lines
    )
    return passed, total_errors, error_samples


def run_quick_sanity(eval_url: str, model_name: str,
                     seed: int = 42) -> tuple[bool, str]:
    """Run a single completion prompt to verify basic functionality."""
    prompt = "The capital of France is"
    payload = json.dumps({
        "model": model_name,
        "prompt": prompt,
        "max_tokens": 30,
        "temperature": 0.0,
        "seed": seed,
    }).encode()
    req = Request(
        f"{eval_url}/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        resp = urlopen(req, timeout=60)
        body = json.loads(resp.read().decode())
        text = body["choices"][0]["text"].strip()
        full_sentence = f"{prompt} {text}"
        log(f"  Prompt:     \"{prompt}\"")
        log(f"  Completion: \"{text}\"")
        log(f"  Full:       \"{full_sentence}\"")

        is_coherent = len(text) > 0 and not all(c in ' \n\t|.' for c in text)

        words = full_sentence.lower().split()
        repeated = [
            f"'{words[i]}' at pos {i}"
            for i in range(1, len(words))
            if words[i] == words[i - 1] and words[i] not in ("the", "a", "and")
        ]
        if repeated:
            log(f"  {_YELLOW}{_BOLD}WARNING: Repeated words detected: "
                f"{', '.join(repeated)}{_RESET}")
            log(f"  {_YELLOW}This may indicate Mamba state corruption "
                f"in P/D transfer{_RESET}")

        return is_coherent, text
    except Exception as e:
        log(f"Quick sanity FAILED: {e}", _RED)
        return False, str(e)


def check_server_health() -> bool:
    """Return True if all server (P/D/proxy) processes are still alive."""
    for proc in _server_procs:
        ret = proc.poll()
        if ret is not None:
            log(f"Server process pid={proc.pid} died (exit={ret})", _RED)
            return False
    return True


# ── lm_eval ──────────────────────────────────────────────────────────────

_EVAL_TIMEOUT_SEC = int(os.environ.get("EVAL_TIMEOUT_SEC", "600"))


def run_lm_eval(base_url: str, model_name: str, log_file: str,
                limit: int | None = None,
                eval_temperature: float = 0.0,
                log_samples: bool = False,
                num_concurrent: int = 100) -> float | None:
    """Run lm_eval CLI and return the strict-match score (or None)."""
    model_args = (
        f"model={model_name},"
        f"base_url={base_url}/completions,"
        f"num_concurrent={num_concurrent},"
        f"tokenized_requests=False"
    )

    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "local-completions",
        "--model_args", model_args,
        "--tasks", TASK,
        "--num_fewshot", str(NUM_FEWSHOT),
        "--output_path", log_file.replace(".log", ""),
        "--gen_kwargs", f"temperature={eval_temperature}",
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    if log_samples:
        cmd.append("--log_samples")

    log(f"Starting lm_eval: task={TASK}, fewshot={NUM_FEWSHOT}, "
        f"concurrent={num_concurrent}, limit={limit}, temp={eval_temperature}")
    log(f"Command: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    _child_procs.append(proc)

    import selectors
    deadline = time.time() + _EVAL_TIMEOUT_SEC
    output_lines = []
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    timed_out = False
    server_died = False
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            timed_out = True
            break
        events = sel.select(timeout=min(remaining, 5.0))
        if events:
            raw = proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace")
            output_lines.append(line)
            print(line, end="", flush=True)
        else:
            if not check_server_health():
                server_died = True
                break
        if proc.poll() is not None:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace")
                output_lines.append(line)
                print(line, end="", flush=True)
            break
    sel.close()

    if timed_out or server_died:
        reason = (f"timed out after {_EVAL_TIMEOUT_SEC}s"
                  if timed_out else "server process(es) died")
        log(f"lm_eval aborted: {reason} — killing", _RED)
        proc.kill()
        proc.wait()
        full_output = "".join(output_lines)
        with open(log_file, "w") as f:
            f.write(full_output)
        return None

    proc.wait()
    full_output = "".join(output_lines)

    with open(log_file, "w") as f:
        f.write(full_output)

    if proc.returncode != 0:
        log(f"lm_eval exited with code {proc.returncode}", _RED)
        return None

    for line in output_lines:
        if "strict-match" in line and "exact_match" in line:
            parts = [p.strip() for p in line.split("|")]
            for i, part in enumerate(parts):
                if part.startswith("0.") or part.startswith("1."):
                    try:
                        score = float(part)
                        if 0.0 <= score <= 1.0:
                            log(f"Parsed gsm8k strict-match score: {score}")
                            return score
                    except ValueError:
                        continue

    match = re.search(
        r"exact_match,strict-match\|.*?\|.*?([\d.]+)",
        full_output,
    )
    if match:
        return float(match.group(1))

    log("Could not parse lm_eval score from output", _YELLOW)
    return None


# ── Results ──────────────────────────────────────────────────────────────

def print_summary(checks: list[dict]) -> bool:
    """Print assertion summary table with color-coded results."""
    all_passed = True
    for c in checks:
        if not c["passed"]:
            all_passed = False

    border_color = _GREEN if all_passed else _RED
    log("")
    log(f"{border_color}{'=' * 70}{_RESET}")
    log(f"{_BOLD}  RESULTS SUMMARY{_RESET}")
    log(f"{border_color}{'-' * 70}{_RESET}")
    log(f"  {'Check':<35} {'Value':>12}   Status")
    log(f"{border_color}{'-' * 70}{_RESET}")
    for c in checks:
        if c["passed"]:
            status_str = f"{_GREEN}{_BOLD} PASS {_RESET}"
            row_color = _GREEN
        else:
            status_str = f"{_RED}{_BOLD} FAIL {_RESET}"
            row_color = _RED
        val_str = c.get("value_str", str(c.get("value", "N/A")))
        log(f"  {row_color}{c['name']:<35}{_RESET} {val_str:>12}   {status_str}")
        if c.get("detail"):
            log(f"    {_DIM}{c['detail']}{_RESET}")
    log(f"{border_color}{'=' * 70}{_RESET}")
    if all_passed:
        log(f"  {_GREEN}{_BOLD}ALL CHECKS PASSED{_RESET}")
    else:
        log(f"  {_RED}{_BOLD}SOME CHECKS FAILED{_RESET}")
    log(f"{border_color}{'=' * 70}{_RESET}")
    return all_passed


def notify_slack(webhook_url: str, message: str):
    """Send a notification to Slack via incoming webhook."""
    try:
        payload = json.dumps({"text": message}).encode()
        req = Request(
            webhook_url, payload, {"Content-Type": "application/json"}
        )
        urlopen(req, timeout=10)
    except Exception as e:
        log(f"Slack notification failed: {e}")


def get_slack_webhook(cli_arg: str | None) -> str | None:
    """Resolve webhook URL: CLI arg > env var > ~/.slack_webhook_url file."""
    if cli_arg:
        return cli_arg
    env = os.environ.get("SLACK_WEBHOOK_URL")
    if env:
        return env
    path = os.path.expanduser("~/.slack_webhook_url")
    if os.path.isfile(path):
        with open(path) as f:
            url = f.read().strip()
        if url:
            return url
    return None


def write_results_json(results_dir: str, config: dict, checks: list[dict]):
    """Write machine-parseable results JSON."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "config": config,
        "checks": [
            {
                "name": c["name"],
                "passed": c["passed"],
                "value": c.get("value"),
                "detail": c.get("detail", ""),
            }
            for c in checks
        ],
        "all_passed": all(c["passed"] for c in checks),
    }
    path = os.path.join(results_dir, "results.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    log(f"Results JSON: {path}")


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "config",
        help="'standalone' or P/D TP config: 1p1d, 1p2d, 2p1d, 2p2d")
    parser.add_argument(
        "--model", required=True,
        choices=list(MODELS.keys()),
        help="Full model name")
    parser.add_argument(
        "--vllm-root", default=None, type=Path,
        help="Path to vLLM source repo (auto-detected from 'import vllm' "
             "if not set). Needed for the P/D proxy script.")
    parser.add_argument(
        "--tp", type=int, default=None,
        help="TP size for standalone mode (default: auto)")
    parser.add_argument(
        "--num-prefill", type=int, default=1,
        help="Number of prefill instances (default: 1)")
    parser.add_argument(
        "--num-decode", type=int, default=1,
        help="Number of decode instances (default: 1)")
    parser.add_argument(
        "--gpu-ids", default=None,
        help="Comma-separated GPU IDs")
    parser.add_argument(
        "--skip-reserve", action="store_true",
        help="Use --gpu-ids without chg reservation")
    parser.add_argument(
        "--quick", action="store_true",
        help="Quick sanity only: single prompt, no lm_eval")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Run only N examples (default: full dataset)")
    parser.add_argument(
        "--eval-temperature", type=float, default=0.0,
        help="Temperature for lm_eval generation (default: 0.0 = greedy)")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for vLLM server and API requests (default: 42)")
    parser.add_argument(
        "--num-concurrent", type=int, default=100,
        help="Number of concurrent lm_eval requests (default: 100)")
    parser.add_argument(
        "--log-samples", action="store_true",
        help="Save per-sample predictions to lm_eval output dir")
    parser.add_argument(
        "--slack-webhook", default=None,
        help="Slack webhook URL for notifications (also reads "
             "SLACK_WEBHOOK_URL env or ~/.slack_webhook_url)")
    parser.add_argument(
        "--skip-assertions", action="store_true",
        help="Don't fail on assertion checks (just print results)")
    parser.add_argument(
        "--eval-repeats", type=int, default=1,
        help="Run lm_eval N times against the same server session "
             "(default: 1)")
    parser.add_argument(
        "--tag", default=None,
        help="Custom tag appended to the results directory name")
    parser.add_argument(
        "--extra-serve-args", default=None,
        help="Extra arguments to pass to 'vllm serve' "
             "(e.g. '--disable-custom-all-reduce')")
    parser.add_argument(
        "--conv-state-layout", default=None,
        choices=["SD", "DS"],
        help="Mamba conv state layout (sets VLLM_SSM_CONV_STATE_LAYOUT). "
             "SD = (state_len, dim), DS = (dim, state_len). "
             "If unset, uses vLLM default.")
    parser.add_argument(
        "--cuda-graph-mode", default=None,
        choices=["none", "piecewise", "full", "full_decode_only",
                 "full_and_piecewise"],
        help="Enable CUDA graphs with the specified mode (removes "
             "--enforce-eager and sets --compilation-config). "
             "If unset, uses --enforce-eager (no CUDA graphs).")
    parser.add_argument(
        "--use-host-buffer", action="store_true",
        help="Use CPU host buffer for NIXL KV transfer "
             "(sets kv_buffer_device='cpu'). Bypasses GPU-direct RDMA.")
    parser.add_argument(
        "--async-scheduling", action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable async scheduling. If unset, uses the "
             "model's default (off for Mamba hybrids, on for others).")
    parser.add_argument(
        "--no-prefix-caching", action="store_true",
        help="Disable prefix caching on all vLLM server instances "
             "(passes --no-enable-prefix-caching to 'vllm serve').")
    parser.add_argument(
        "--nsys-decoder", action="store_true",
        help="Wrap decoder server(s) with nsys profile to capture CUDA "
             "stream topology, memcpy, and kernel traces.")
    args = parser.parse_args()

    # ── Resolve vLLM root (needed for proxy script in P/D mode) ───────
    is_standalone = args.config.lower() == "standalone"

    if args.vllm_root:
        vllm_root = args.vllm_root.resolve()
    else:
        vllm_root = _detect_vllm_root()

    if not is_standalone and vllm_root is None:
        sys.exit(
            "ERROR: Cannot find vLLM source root (needed for the P/D proxy "
            "script).\n"
            "  Either install vllm from source (editable install) or pass "
            "--vllm-root /path/to/vllm")

    if vllm_root is not None:
        proxy_script = str(
            vllm_root / "tests" / "v1" / "kv_connector" / "nixl_integration"
            / "toy_proxy_server.py"
        )
    else:
        proxy_script = None

    # ── Resolve model ────────────────────────────────────────────────
    model_name = args.model
    model_cfg = MODELS[model_name]

    if args.conv_state_layout is None and model_cfg.get("conv_state_layout"):
        args.conv_state_layout = model_cfg["conv_state_layout"]

    use_async = (args.async_scheduling if args.async_scheduling is not None
                 else model_cfg.get("async_scheduling", False))

    # ── Determine limit ──────────────────────────────────────────────
    if args.quick:
        eval_limit = None
    elif args.limit is not None:
        eval_limit = args.limit
    else:
        eval_limit = None

    # ── Compute GPU requirements ─────────────────────────────────────
    if is_standalone:
        tp = args.tp or 1
        num_p, num_d = 0, 0
        p_tp, d_tp = None, None
        needed = tp
    else:
        p_tp, d_tp = parse_config(args.config)
        tp = None
        num_p = args.num_prefill
        num_d = args.num_decode
        needed = num_p * p_tp + num_d * d_tp

    # ── Validate GPU count against server capacity ───────────────────
    total_gpus = detect_total_gpus()
    if total_gpus > 0 and needed > total_gpus:
        sys.exit(
            f"ERROR: Test requires {needed} GPUs but server only has "
            f"{total_gpus}.\n"
            f"  Config: {args.config}, "
            + (f"TP={tp}" if is_standalone else
               f"P_TP={p_tp} x {num_p} + D_TP={d_tp} x {num_d}")
            + f"\n  Reduce TP size, instance count, or use a larger server."
        )

    # ── Reserve GPUs ─────────────────────────────────────────────────
    if args.skip_reserve:
        if not args.gpu_ids:
            sys.exit("--skip-reserve requires --gpu-ids")
        gpu_ids = [int(g) for g in args.gpu_ids.split(",")]
        if len(gpu_ids) < needed:
            sys.exit(f"Need {needed} GPUs, got {len(gpu_ids)}")
    else:
        gpu_ids = _reserve_gpus_tracked(needed)

    atexit.register(cleanup)
    signal.signal(signal.SIGINT, lambda *_: (cleanup(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *_: (cleanup(), sys.exit(143)))

    # git info from vllm repo if available, otherwise from this repo
    git_cwd = vllm_root if vllm_root else SCRIPT_DIR
    sha, branch = git_info(git_cwd)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_short = model_name.split("/")[-1]
    temp_tag = f"_t{args.eval_temperature:.1f}".replace(".", "")
    chunk_tag = ""
    conc_tag = f"_c{args.num_concurrent}" if args.num_concurrent != 100 else ""
    conv_tag = f"_conv{args.conv_state_layout}" if args.conv_state_layout else ""
    cg_tag = f"_cg{args.cuda_graph_mode}" if args.cuda_graph_mode else ""
    hostbuf_tag = "_hostbuf" if getattr(args, 'use_host_buffer', False) else ""
    async_tag = "_async" if use_async else ""
    if is_standalone:
        dir_name = (f"{timestamp}_lmeval_{model_short}_standalone"
                    f"_tp{tp}{temp_tag}{chunk_tag}{conc_tag}{conv_tag}"
                    f"{cg_tag}{hostbuf_tag}{async_tag}_{sha}")
    else:
        inst_suffix = ""
        if num_p > 1 or num_d > 1:
            inst_suffix = f"_{num_p}Px{num_d}D"
        dir_name = (f"{timestamp}_lmeval_{model_short}_{args.config}"
                    f"_ptp{p_tp}_dtp{d_tp}{inst_suffix}{temp_tag}{chunk_tag}{conc_tag}{conv_tag}"
                    f"{cg_tag}{hostbuf_tag}{async_tag}_{sha}")
    if args.tag:
        dir_name += f"_{args.tag}"
    results_dir = str(SCRIPT_DIR / "results" / dir_name)
    os.makedirs(results_dir, exist_ok=True)

    # ── Print banner ─────────────────────────────────────────────────
    log("=" * 70)
    mode_str = "quick sanity" if args.quick else (
        f"lm_eval gsm8k {NUM_FEWSHOT}-shot (N={eval_limit or 'ALL'})")
    log(f"{mode_str} — {args.config.upper()}")
    log(f"  Branch: {branch} ({sha})")
    log(f"  Model:  {model_name}")
    log(f"  HMA:    {model_cfg['hma']}")
    if args.conv_state_layout:
        log(f"  Conv:   {args.conv_state_layout} "
            f"(VLLM_SSM_CONV_STATE_LAYOUT={args.conv_state_layout})")
    if args.use_host_buffer:
        log(f"  KVBuf:  CPU host buffer (kv_buffer_device=cpu)")
    log(f"  CG:     {args.cuda_graph_mode.upper() if args.cuda_graph_mode else 'disabled (--enforce-eager)'}")
    log(f"  Async:  {'enabled' if use_async else 'disabled (--no-async-scheduling)'}")
    if is_standalone:
        log(f"  TP={tp} GPUs={gpu_ids}")
    else:
        log(f"  P_TP={p_tp} x{num_p}, D_TP={d_tp} x{num_d}, GPUs={gpu_ids}")
    log(f"  Logs:   {results_dir}")
    log("=" * 70)

    hma_flag = "--no-disable-hybrid-kv-cache-manager" if model_cfg["hma"] else ""

    decoder_ports: list[int] = []
    server_log_files: list[str] = []

    if is_standalone:
        # ── Standalone mode ──────────────────────────────────────────
        ports = find_free_ports(1)
        server_port = ports[0]

        cmd = [
            "vllm", "serve", model_name,
            "--block-size", str(model_cfg["block_size"]),
            "--gpu-memory-utilization", str(model_cfg["gpu_mem_util"]),
            "--max-model-len", str(model_cfg["max_model_len"]),
            "--trust-remote-code",
            "--port", str(server_port),
            "--tensor-parallel-size", str(tp),
            "--seed", str(args.seed),
        ]
        if args.cuda_graph_mode:
            cmd.extend(["--compilation-config",
                        json.dumps({"cudagraph_mode": args.cuda_graph_mode.upper()})])
        else:
            cmd.append("--enforce-eager")
        if not use_async:
            cmd.append("--no-async-scheduling")
        if args.no_prefix_caching:
            cmd.append("--no-enable-prefix-caching")
        if hma_flag:
            cmd.append(hma_flag)
        if args.extra_serve_args:
            import shlex
            cmd.extend(shlex.split(args.extra_serve_args))

        env = {
            "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpu_ids),
        }
        if args.conv_state_layout:
            env["VLLM_SSM_CONV_STATE_LAYOUT"] = args.conv_state_layout
        log(f"Starting standalone server on port {server_port} "
            f"(GPUs {gpu_ids}, TP={tp})")
        server_log_files.append("server.log")
        start_process(cmd, env,
                      os.path.join(results_dir, "server.log"), "S")

        if not wait_for_server(server_port):
            log("FAIL: Server did not start", _RED)
            sys.exit(1)

        eval_url = f"http://localhost:{server_port}/v1"

    else:
        # ── P/D mode (multi-instance) ────────────────────────────────
        gpu_cursor = 0

        kv_config = json.dumps({
            "kv_connector": "NixlConnector", "kv_role": "kv_both",
        })

        base_args = [
            "vllm", "serve", model_name,
            "--block-size", str(model_cfg["block_size"]),
            "--gpu-memory-utilization", str(model_cfg["gpu_mem_util"]),
            "--max-model-len", str(model_cfg["max_model_len"]),
            "--trust-remote-code",
            "--kv-transfer-config", kv_config,
            "--seed", str(args.seed),
        ]
        if args.cuda_graph_mode:
            base_args.extend(["--compilation-config",
                              json.dumps({"cudagraph_mode": args.cuda_graph_mode.upper()})])
        else:
            base_args.append("--enforce-eager")
        if not use_async:
            base_args.append("--no-async-scheduling")
        if args.no_prefix_caching:
            base_args.append("--no-enable-prefix-caching")
        if hma_flag:
            base_args.append(hma_flag)
        if args.extra_serve_args:
            import shlex
            base_args.extend(shlex.split(args.extra_serve_args))

        num_ports = num_p + num_d + 1
        ports = find_free_ports(num_ports + num_p + num_d)

        p_ports = []
        d_ports = []
        proxy_port = ports[num_p + num_d]
        sc_base = ports[num_p + num_d + 1:]

        # ── Start prefill instances ──────────────────────────────────
        for i in range(num_p):
            inst_gpus = gpu_ids[gpu_cursor:gpu_cursor + p_tp]
            gpu_cursor += p_tp
            p_port = ports[i]
            p_ports.append(p_port)
            sc_port = sc_base[i]

            p_cmd = base_args + [
                "--port", str(p_port),
                "--tensor-parallel-size", str(p_tp),
            ]
            p_env = {
                "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in inst_gpus),
                "VLLM_KV_CACHE_LAYOUT": "HND",
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(sc_port),
                "UCX_LOG_LEVEL": "info",
                "UCX_PROTO_INFO": "y",
                "UCX_TLS": "rc,tcp,cma,cuda_ipc,cuda_copy,self",
                "UCX_CUDA_IPC_ENABLE_GET_ZCOPY": "on",
            }
            if args.conv_state_layout:
                p_env["VLLM_SSM_CONV_STATE_LAYOUT"] = args.conv_state_layout
            label = f"P{i}" if num_p > 1 else "P"
            log_name = f"prefiller_{i}.log" if num_p > 1 else "prefiller.log"
            server_log_files.append(log_name)
            log(f"Starting prefiller {i} on port {p_port} "
                f"(GPUs {inst_gpus}, TP={p_tp})")
            start_process(p_cmd, p_env,
                          os.path.join(results_dir, log_name), label)

        # ── Start decode instances ───────────────────────────────────
        for i in range(num_d):
            inst_gpus = gpu_ids[gpu_cursor:gpu_cursor + d_tp]
            gpu_cursor += d_tp
            d_port = ports[num_p + i]
            d_ports.append(d_port)
            decoder_ports.append(d_port)
            sc_port = sc_base[num_p + i]

            d_cmd = base_args + [
                "--port", str(d_port),
                "--tensor-parallel-size", str(d_tp),
            ]
            d_env = {
                "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in inst_gpus),
                "VLLM_KV_CACHE_LAYOUT": "HND",
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(sc_port),
                "UCX_LOG_LEVEL": "info",
                "UCX_PROTO_INFO": "y",
                "UCX_TLS": "rc,tcp,cma,cuda_ipc,cuda_copy,self",
                "UCX_CUDA_IPC_ENABLE_GET_ZCOPY": "on",
            }
            if args.conv_state_layout:
                d_env["VLLM_SSM_CONV_STATE_LAYOUT"] = args.conv_state_layout
            label = f"D{i}" if num_d > 1 else "D"
            log_name = f"decoder_{i}.log" if num_d > 1 else "decoder.log"
            server_log_files.append(log_name)
            log(f"Starting decoder {i} on port {d_port} "
                f"(GPUs {inst_gpus}, TP={d_tp})")
            start_process(d_cmd, d_env,
                          os.path.join(results_dir, log_name), label)

        # ── Wait for all instances ───────────────────────────────────
        for i, port in enumerate(p_ports):
            if not wait_for_server(port):
                log(f"FAIL: Prefiller {i} did not start", _RED)
                sys.exit(1)
        for i, port in enumerate(d_ports):
            if not wait_for_server(port):
                log(f"FAIL: Decoder {i} did not start", _RED)
                sys.exit(1)

        # ── Start proxy ──────────────────────────────────────────────
        proxy_cmd = [
            sys.executable, proxy_script,
            "--port", str(proxy_port),
            "--prefiller-ports", *[str(p) for p in p_ports],
            "--decoder-ports", *[str(p) for p in d_ports],
        ]
        server_log_files.append("proxy.log")
        log(f"Starting proxy on port {proxy_port} "
            f"(P ports={p_ports}, D ports={d_ports})")
        start_process(proxy_cmd, {},
                      os.path.join(results_dir, "proxy.log"), "PROXY")
        time.sleep(3)

        eval_url = f"http://localhost:{proxy_port}/v1"

    # ── Eval-repeat loop ─────────────────────────────────────────────
    all_repeat_results: list[dict] = []
    any_failed = False
    slack_url = get_slack_webhook(args.slack_webhook)
    short_model = model_name.split("/")[-1]

    for eval_rep in range(1, args.eval_repeats + 1):
        rep_suffix = f"_r{eval_rep}" if args.eval_repeats > 1 else ""
        if args.eval_repeats > 1:
            log(f"\n{'=' * 70}")
            log(f"Eval repeat {eval_rep}/{args.eval_repeats}")
            log(f"{'=' * 70}")

        checks: list[dict] = []
        measured = None

        if eval_rep == 1:
            log("")
            log("=" * 70)
            log("Running quick sanity check (single prompt)...")
            log("=" * 70)
            sanity_ok, sanity_text = run_quick_sanity(eval_url, model_name,
                                                      seed=args.seed)
            checks.append({
                "name": "Quick sanity (coherent output)",
                "passed": sanity_ok,
                "value": sanity_text[:80],
                "value_str": "OK" if sanity_ok else "FAIL",
            })

        if eval_rep == 1 and not sanity_ok:
            log("Sanity check failed — server is unhealthy. "
                "Aborting all eval repeats.", _RED)
            all_repeat_results.append({
                "repeat": eval_rep,
                "checks": checks,
                "all_passed": False,
                "score": None,
            })
            any_failed = True
            break

        if args.quick:
            if eval_rep == 1:
                log("--quick mode: skipping lm_eval")
            all_repeat_results.append({
                "repeat": eval_rep,
                "checks": checks,
                "all_passed": all(c["passed"] for c in checks),
                "score": None,
            })
            break

        # ── Server health gate ─────────────────────────────────────
        if not check_server_health():
            log("Server process(es) died — aborting eval loop.", _RED)
            checks.append({
                "name": "Server health",
                "passed": False,
                "value": "dead",
                "value_str": "DEAD",
            })
            all_repeat_results.append({
                "repeat": eval_rep,
                "checks": checks,
                "all_passed": False,
                "score": None,
            })
            any_failed = True
            break

        # ── Run lm_eval ──────────────────────────────────────────────
        log("")
        log("=" * 70)
        log(f"Running lm_eval gsm8k {NUM_FEWSHOT}-shot against {eval_url}")
        log("=" * 70)

        eval_log = os.path.join(
            results_dir, f"lm_eval_output{rep_suffix}.log")
        measured = run_lm_eval(
            eval_url, model_name, eval_log,
            limit=eval_limit,
            eval_temperature=args.eval_temperature,
            log_samples=args.log_samples,
            num_concurrent=args.num_concurrent,
        )
        expected = model_cfg["expected_gsm8k"]

        if measured is not None:
            if expected is not None:
                diff = abs(measured - expected)
                acc_passed = diff <= RTOL
                checks.append({
                    "name": f"Accuracy ({FILTER})",
                    "passed": acc_passed,
                    "value": measured,
                    "value_str": f"{measured:.4f}",
                    "detail": f"expected={expected}, diff={diff:.4f}, "
                              f"rtol={RTOL}",
                })
            else:
                checks.append({
                    "name": f"Accuracy ({FILTER})",
                    "passed": True,
                    "value": measured,
                    "value_str": f"{measured:.4f}",
                    "detail": "No expected baseline (informational only)",
                })
        else:
            checks.append({
                "name": f"Accuracy ({FILTER})",
                "passed": False,
                "value": None,
                "value_str": "N/A",
                "detail": "lm_eval did not return a score",
            })

        # ── Cache hit rate check (P/D mode only) ─────────────────────
        if decoder_ports:
            hit_passed, hit_rate, hit_detail = check_cache_hit_rate(
                decoder_ports)
            checks.append({
                "name": "External KV cache hit rate",
                "passed": hit_passed,
                "value": hit_rate,
                "value_str": f"{hit_rate:.2%}" if hit_rate > 0 else "N/A",
                "detail": hit_detail,
            })

        # ── Log error scan ───────────────────────────────────────────
        err_passed, err_count, err_samples = scan_logs_for_errors(
            results_dir, server_log_files)
        checks.append({
            "name": "Transfer errors in logs",
            "passed": err_passed,
            "value": err_count,
            "value_str": str(err_count),
            "detail": "; ".join(err_samples) if err_samples else "",
        })

        # ── Print per-repeat summary ─────────────────────────────────
        if args.eval_repeats > 1:
            log(f"  [repeat {eval_rep}/{args.eval_repeats}]")
        all_passed = print_summary(checks)
        if not all_passed:
            any_failed = True

        all_repeat_results.append({
            "repeat": eval_rep,
            "checks": checks,
            "all_passed": all_passed,
            "score": measured,
        })

        if measured is None and not check_server_health():
            log("Server died during eval — aborting remaining repeats.",
                _RED)
            any_failed = True
            break

        # ── Per-repeat Slack notification ────────────────────────────
        if slack_url:
            rep_label = (f" (repeat {eval_rep}/{args.eval_repeats})"
                         if args.eval_repeats > 1 else "")
            status = "PASS" if all_passed else "FAIL"
            emoji = ":white_check_mark:" if all_passed else ":x:"
            tag_str = f" tag=`{args.tag}`" if args.tag else ""
            lines = [
                f"{emoji} *[lm_eval]* `{args.config}` "
                f"`t={args.eval_temperature}` `c={args.num_concurrent}` "
                f"@ `{sha[:9]}`{tag_str}{rep_label}",
                f"Model: `{short_model}`",
            ]
            for c in checks:
                c_emoji = (":white_check_mark:" if c["passed"]
                           else ":x:")
                lines.append(
                    f"{c_emoji} {c['name']}: *{c['value_str']}*")
            lines.append(f"*{status}*")
            notify_slack(slack_url, "\n".join(lines))

    # ── Write results ────────────────────────────────────────────────
    run_config = {
        "mode": args.config,
        "model": model_name,
        "hma": model_cfg["hma"],
        "conv_state_layout": args.conv_state_layout,
        "cuda_graph_mode": args.cuda_graph_mode,
        "use_host_buffer": args.use_host_buffer,
        "async_scheduling": use_async,
        "branch": branch,
        "sha": sha,
        "gpu_ids": gpu_ids,
        "total_gpus_on_server": total_gpus,
    }
    if is_standalone:
        run_config["tp"] = tp
    else:
        run_config.update({
            "p_tp": p_tp, "d_tp": d_tp,
            "num_prefill": num_p, "num_decode": num_d,
        })

    scores = [r["score"] for r in all_repeat_results
              if r["score"] is not None]

    if args.eval_repeats == 1 and all_repeat_results:
        write_results_json(results_dir, run_config,
                           all_repeat_results[0]["checks"])
    else:
        aggregate = None
        if len(scores) > 1:
            aggregate = {
                "scores": scores,
                "mean": statistics.mean(scores),
                "std": statistics.stdev(scores),
                "min": min(scores),
                "max": max(scores),
                "n": len(scores),
            }
        results_data = {
            "timestamp": datetime.now().isoformat(),
            "config": run_config,
            "eval_repeats": args.eval_repeats,
            "repeats": [
                {
                    "repeat": r["repeat"],
                    "checks": [
                        {"name": c["name"], "passed": c["passed"],
                         "value": c.get("value"),
                         "detail": c.get("detail", "")}
                        for c in r["checks"]
                    ],
                    "all_passed": r["all_passed"],
                    "score": r["score"],
                }
                for r in all_repeat_results
            ],
        }
        if aggregate:
            results_data["aggregate"] = aggregate
        path = os.path.join(results_dir, "results.json")
        with open(path, "w") as f:
            json.dump(results_data, f, indent=2)
        log(f"Results JSON: {path}")

    # ── Aggregate reporting (eval_repeats > 1) ───────────────────────
    if len(scores) > 1:
        mean_s = statistics.mean(scores)
        std_s = statistics.stdev(scores)
        log(f"\n{'=' * 70}")
        log(f"  EVAL REPEAT AGGREGATE ({len(scores)} repeats)")
        log(f"  Scores: {[f'{s:.4f}' for s in scores]}")
        log(f"  Mean:   {mean_s:.4f}")
        log(f"  Std:    {std_s:.4f}")
        log(f"  Range:  {min(scores):.4f} \u2013 {max(scores):.4f}")
        log(f"{'=' * 70}")

        if slack_url:
            notify_slack(
                slack_url,
                f":bar_chart: *[lm_eval] AGGREGATE* "
                f"`{args.config}` `t={args.eval_temperature}` "
                f"`c={args.num_concurrent}` @ `{sha[:9]}`"
                f"{f' tag=`{args.tag}`' if args.tag else ''}\n"
                f"Model: `{short_model}`\n"
                f"Scores: {[f'{s:.4f}' for s in scores]}\n"
                f"*Mean: {mean_s:.4f} \u00b1 {std_s:.4f}*\n"
                f"Range: {min(scores):.4f} \u2013 {max(scores):.4f}",
            )

    log(f"Results dir: {results_dir}")

    if any_failed and not args.skip_assertions:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        slack_url = get_slack_webhook(None)
        if slack_url:
            config_hint = sys.argv[1] if len(sys.argv) > 1 else "?"
            tag_hint = ""
            for i, a in enumerate(sys.argv):
                if a == "--tag" and i + 1 < len(sys.argv):
                    tag_hint = f" tag=`{sys.argv[i+1]}`"
                    break
            notify_slack(
                slack_url,
                f":boom: *[lm_eval] CRASHED* `{config_hint}`{tag_hint}\n"
                f"```{type(exc).__name__}: {exc}```",
            )
        raise
    finally:
        cleanup()
