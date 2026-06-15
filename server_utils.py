#!/usr/bin/env python3
"""Shared utilities for PD accuracy testing harness.

Provides: model configs, GPU management, terminal colors, logging,
port allocation, and process management helpers.
"""
from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Models ───────────────────────────────────────────────────────────
# Each entry defines server config, expected accuracy, and scheduling
# defaults. Mamba hybrid models (conv_state_layout) use no-async by
# default; others enable async scheduling.

MODELS = {
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.5,
        "expected_gsm8k": 0.84,
        "hma": True,
        "conv_state_layout": "DS",
        "async_scheduling": False,
    },
    "nvidia/Nemotron-H-8B-Base-8K": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.8,
        "expected_gsm8k": None,
        "hma": True,
        "conv_state_layout": "DS",
        "async_scheduling": False,
    },
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": {
        "max_model_len": 32768,
        "block_size": 128,
        "gpu_mem_util": 0.9,
        "expected_gsm8k": None,
        "hma": True,
        "conv_state_layout": "DS",
        "async_scheduling": False,
    },
    "Qwen/Qwen3-0.6B": {
        "max_model_len": 4096,
        "block_size": 128,
        "gpu_mem_util": 0.2,
        "expected_gsm8k": 0.41,
        "hma": False,
        "async_scheduling": True,
    },
    "Qwen/Qwen3.5-35B-A3B": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.8,
        "expected_gsm8k": None,
        "hma": True,
        "async_scheduling": True,
    },
    "Qwen/Qwen3.5-35B-A3B-FP8": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.8,
        "expected_gsm8k": None,
        "hma": True,
        "async_scheduling": True,
    },
    "nvidia/Qwen3.5-397B-A17B-NVFP4": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.92,
        "expected_gsm8k": None,
        "hma": True,
        "async_scheduling": True,
    },
    "google/gemma-3-4b-it": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.8,
        "expected_gsm8k": None,
        "hma": True,
        "async_scheduling": True,
    },
    "google/gemma-4-26B-A4B": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.9,
        "expected_gsm8k": 0.71,
        "hma": True,
        "async_scheduling": True,
    },
    "deepseek-ai/deepseek-vl2-tiny": {
        "max_model_len": 4096,
        "block_size": 128,
        "gpu_mem_util": 0.8,
        "expected_gsm8k": 0.19,
        "hma": False,
        "async_scheduling": True,
    },
    "deepseek-ai/DeepSeek-V2-Lite": {
        "max_model_len": 4096,
        "block_size": 128,
        "gpu_mem_util": 0.5,
        "expected_gsm8k": None,
        "hma": False,
        "async_scheduling": True,
    },
    "ibm-granite/granite-4.0-tiny-preview": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.8,
        "expected_gsm8k": None,
        "hma": True,
        "conv_state_layout": "DS",
        "async_scheduling": False,
    },
    "ibm-granite/granite-4.0-h-tiny": {
        "max_model_len": 8192,
        "block_size": 128,
        "gpu_mem_util": 0.5,
        "expected_gsm8k": 0.80,
        "hma": True,
        "conv_state_layout": "DS",
        "async_scheduling": False,
    },
    "deepseek-ai/DeepSeek-V4-Flash": {
        "max_model_len": 32768,
        "block_size": 256,
        "gpu_mem_util": 0.92,
        "expected_gsm8k": None,
        "hma": False,
        "default_extra_args": "--kv-cache-dtype fp8",
        "async_scheduling": True,
    },
}

# ── Colors ───────────────────────────────────────────────────────────

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"

_LABEL_COLORS = {
    "P": BLUE, "D": MAGENTA, "PROXY": CYAN, "S": GREEN,
}

_NOISE_PATTERNS = (
    "Route: /", "Methods: ", "Loading safetensors",
    "Autotuning process", "autotuner.py",
    "Waiting for application startup", "Application startup complete",
    "Started server process", "compilation.py",
    "Enabled custom fusions", "non-default args",
)


def log(msg: str, color: str = ""):
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    reset = RESET if color else ""
    print(f"{BOLD}[{ts}]{RESET} {color}{msg}{reset}", flush=True)


# ── Git ──────────────────────────────────────────────────────────────

def git_info(cwd: str | Path | None = None) -> tuple[str, str]:
    """Return (short_sha, branch_name) for the repo at *cwd*."""
    kw: dict = {"capture_output": True, "text": True}
    if cwd:
        kw["cwd"] = str(cwd)
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], **kw,
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], **kw,
    ).stdout.strip()
    return sha, branch


# ── Config parsing ───────────────────────────────────────────────────

def parse_config(config: str) -> tuple[int, int]:
    """Parse P/D TP config like '4p4d' -> (p_tp=4, d_tp=4)."""
    m = re.match(r"^(\d+)p(\d+)d$", config.lower())
    if not m:
        sys.exit(f"Unknown config: {config}. Use format <N>p<M>d, e.g. 1p1d, 2p4d")
    p_tp, d_tp = int(m.group(1)), int(m.group(2))
    if p_tp < 1 or d_tp < 1:
        sys.exit(f"TP sizes must be >= 1, got P_TP={p_tp}, D_TP={d_tp}")
    return p_tp, d_tp


# ── GPU detection ────────────────────────────────────────────────────

def detect_total_gpus() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return len([l for l in result.stdout.strip().split("\n") if l.strip()])
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return 0


def reserve_gpus(num_gpus: int) -> list[int]:
    """Reserve GPUs via `chg reserve --gpus N` (blocks until allocated).

    Requires the `chg` (canhazgpu) CLI tool. If your environment does
    not have chg, use --gpu-ids and --skip-reserve instead.
    """
    log(f"Reserving {num_gpus} GPUs via chg (blocking)...")
    result = subprocess.run(
        ["chg", "reserve", "--gpus", str(num_gpus)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip()
        log(f"chg reserve failed: {stderr}", RED)
        sys.exit(1)
    output = result.stdout.strip()
    gpu_ids = [int(x) for x in re.findall(r"\d+", output)]
    if not gpu_ids:
        log(f"Could not parse GPU IDs from chg output: {output}", RED)
        sys.exit(1)
    log(f"GPUs reserved: {','.join(str(g) for g in gpu_ids)}")
    return gpu_ids


# ── Port management ──────────────────────────────────────────────────

def _port_is_free(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
            return True
    except OSError:
        return False


def find_free_ports(n: int, max_retries: int = 5) -> list[int]:
    for attempt in range(max_retries):
        socks, ports = [], []
        for _ in range(n):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", 0))
            ports.append(s.getsockname()[1])
            socks.append(s)
        for s in socks:
            s.close()
        if all(_port_is_free(p) for p in ports):
            return ports
        log(f"Port conflict on attempt {attempt + 1}, retrying...")
        time.sleep(0.5)
    raise RuntimeError(f"Could not find {n} free ports after {max_retries} attempts")


# ── Process management ───────────────────────────────────────────────

def _kill_tree(pid: int):
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(0.5)
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        result = subprocess.run(
            ["ps", "--ppid", str(pid), "-o", "pid="],
            capture_output=True, text=True, timeout=5,
        )
        for line in result.stdout.strip().split("\n"):
            child = line.strip()
            if child:
                _kill_tree(int(child))
    except (subprocess.TimeoutExpired, ValueError):
        pass
    try:
        os.kill(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _colorize(line: str, label: str) -> str | None:
    lc = label.upper()
    base_lc = lc.rstrip("0123456789")
    label_color = _LABEL_COLORS.get(base_lc, _LABEL_COLORS.get(lc, ""))
    colored_prefix = f"{label_color}{BOLD}[{label}]{RESET}"

    if any(p in line for p in _NOISE_PATTERNS):
        return None
    if "ERROR" in line or "Traceback" in line:
        return f"  {colored_prefix} {RED}{BOLD}{line}{RESET}"
    if "[MAMBA-LOG]" in line:
        return f"  {colored_prefix} {CYAN}{line}{RESET}"
    if "WARNING" in line:
        return f"  {colored_prefix} {YELLOW}{line}{RESET}"
    if "ready" in line.lower() or "DONE" in line:
        return f"  {colored_prefix} {GREEN}{line}{RESET}"
    return f"  {colored_prefix} {DIM}{line}{RESET}"
