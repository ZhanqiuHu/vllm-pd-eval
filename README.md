# vllm-pd-eval

Accuracy testing harness for vLLM Prefill-Decode (P/D) disaggregation with NIXL KV cache transfer.

Launches vLLM servers in standalone or P/D mode, runs `lm_eval` gsm8k 5-shot benchmarks, and validates accuracy, KV cache hit rates, and error-free operation.

## Prerequisites

- **vLLM** installed (from source recommended for P/D mode — the proxy script lives in the vLLM repo)
- **NVIDIA GPUs** with CUDA support
- **NIXL** for P/D KV transfer
- Python 3.10+

```bash
pip install -r requirements.txt
```

### GPU reservation (optional)

The scripts use [`chg` (canhazgpu)](https://github.com/canhazgpu) by default for GPU reservation. If your environment doesn't have `chg`, use `--gpu-ids` and `--skip-reserve`:

```bash
python run_lm_eval.py 1p1d --model Qwen/Qwen3-0.6B --gpu-ids 0,1 --skip-reserve
```

## Quick start

### Single run

```bash
# Standalone (no P/D)
python run_lm_eval.py standalone --model Qwen/Qwen3-0.6B

# P/D 1p1d
python run_lm_eval.py 1p1d --model Qwen/Qwen3-0.6B

# Hetero TP: prefill TP=2, decode TP=1
python run_lm_eval.py 2p1d --model nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8

# Quick sanity (single prompt, no gsm8k)
python run_lm_eval.py 1p1d --model Qwen/Qwen3-0.6B --quick

# Subset of examples
python run_lm_eval.py 1p1d --model Qwen/Qwen3-0.6B --limit 100
```

### Sweep (multiple models x configs)

```bash
# Standard: 4 models x homo TP (1p1d, 2p2d, 4p4d)
python run_pd_sweep.py

# Smoke test: single-prompt sanity per config
python run_pd_sweep.py --quick

# Full: all homo + hetero TP configs
python run_pd_sweep.py --full

# Tag for a specific PR
python run_pd_sweep.py --full --tag pr44455

# Single model
python run_pd_sweep.py --models Qwen/Qwen3-0.6B

# Custom configs
python run_pd_sweep.py --configs 1p1d 2p1d 4p4d

# Include standalone baseline
python run_pd_sweep.py --with-standalone
```

## Model coverage

| Model | Arch | Expected gsm8k | Async scheduling | Notes |
|-------|------|---------------:|:----------------:|-------|
| `Qwen/Qwen3-0.6B` | std-attn | 0.41 | yes | Tiny, fast baseline |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | HMA | 0.84 | no | Mamba hybrid, MoE, FP8 |
| `ibm-granite/granite-4.0-h-tiny` | HMA | 0.80 | no | Mamba hybrid |
| `deepseek-ai/DeepSeek-V2-Lite` | MLA | — | yes | Multi-Layer Attention |
| `google/gemma-4-26B-A4B` | HMA | 0.71 | yes | |
| `deepseek-ai/deepseek-vl2-tiny` | std-attn | 0.19 | yes | |
| `deepseek-ai/DeepSeek-V4-Flash` | std-attn | — | yes | FP8 KV cache |
| ... and more | | | | See `MODELS` in `server_utils.py` |

## P/D configurations

All configs fit within 8 GPUs (TP sizes are powers of 2):

| Type | Config | GPUs needed |
|------|--------|:-----------:|
| Homo TP | `1p1d` | 2 |
| Homo TP | `2p2d` | 4 |
| Homo TP | `4p4d` | 8 |
| Hetero TP | `2p1d` | 3 |
| Hetero TP | `1p2d` | 3 |
| Hetero TP | `4p1d` | 5 |
| Hetero TP | `1p4d` | 5 |
| Hetero TP | `4p2d` | 6 |
| Hetero TP | `2p4d` | 6 |

## Architecture

```
run_pd_sweep.py          Sweep orchestrator: model x config matrix
    └── run_lm_eval.py   Core harness: server launch, gsm8k eval, assertions
        └── server_utils.py   Shared: MODELS dict, GPU mgmt, colors, utilities
```

### Sweep profiles

- **`--quick`** — Single-prompt sanity per config (fast smoke test)
- **(default)** — gsm8k 5-shot, homogeneous TP only (`1p1d`, `2p2d`, `4p4d`)
- **`--full`** — gsm8k 5-shot, all homogeneous + heterogeneous TP configs

### Validation checks

Each `run_lm_eval.py` run asserts:

1. **Quick sanity** — Single prompt produces coherent output (detects Mamba state corruption)
2. **Accuracy** — gsm8k strict-match score within ±0.03 of expected baseline
3. **KV cache hit rate** — ≥99% external prefix cache hits (P/D mode only)
4. **Error-free logs** — No NIXL transfer errors, tracebacks, or crashes

## Adding a new model

1. Add an entry to `MODELS` in `server_utils.py`:
```python
"org/new-model": {
    "max_model_len": 8192,
    "block_size": 128,
    "gpu_mem_util": 0.8,
    "expected_gsm8k": 0.75,   # or None if no baseline
    "hma": False,              # True for Mamba hybrid
    "async_scheduling": True,  # False for Mamba hybrids
},
```

2. Optionally add it to `SWEEP_MODELS` in `run_pd_sweep.py`.

## Results

Results are written to `results/<timestamp>_<config>/` with:
- `results.json` — Machine-parseable results
- `server.log` / `prefiller.log` / `decoder.log` / `proxy.log` — Server logs
- `errors.txt` — Consolidated error scan
- `lm_eval_output/` — Full lm_eval output

## Slack notifications

Pass `--slack-webhook URL` or set `SLACK_WEBHOOK_URL` env var or write the URL to `~/.slack_webhook_url`.
