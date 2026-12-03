# ollama-monitor

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**Real-time CPU, RAM, GPU, VRAM, and token throughput monitor for local Ollama models.**

`ollama-monitor` wraps local Ollama inference in a responsive, split-pane terminal HUD (`btop`-style) and automated benchmarking CLI. It auto-discovers models downloaded on any machine, measures true token generation speed (`tok/s`) and time-to-first-token (`TTFT`), tracks hardware utilization at 4 Hz with Unicode sparklines, and surfaces exact `GPU % / CPU %` layer offloading so you can immediately spot VRAM spillover.

---

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [CLI Reference & In-Chat Commands](#cli-reference--in-chat-commands)
- [Cross-Platform Hardware Telemetry](#cross-platform-hardware-telemetry)
- [Architecture & Project Structure](#architecture--project-structure)
- [Module & Function Reference](#module--function-reference)
  - [`ollama_monitor/stats.py`](#ollama_monitorstatspy)
  - [`ollama_monitor/client.py`](#ollama_monitorclientpy)
  - [`ollama_monitor/cli.py`](#ollama_monitorclipy)
- [Benchmark Mode & CSV Export](#benchmark-mode--csv-export)
- [Development & Testing](#development--testing)
- [License](#license)

---

## Features

- **Zero-Config Local Model Discovery:** Queries `GET /api/tags` and `GET /api/ps` to auto-detect every model downloaded on your machine—launching immediately if one model is installed or presenting an interactive numbered selector when multiple models exist.
- **4 Hz Live Split-Pane HUD:** Streams Markdown responses on the left while refreshing inference speed, TTFT, token counts, CPU/GPU progress bars, and 30-sample sparklines (`▁▂▃▄▅▆▇█`) on the right.
- **VRAM Spillover & Offload Detection:** Reads `size_vram / size` from Ollama's `/api/ps` runtime endpoint to display whether a model runs `GPU 100%` or splits across `GPU X% / CPU Y%`.
- **Multi-Vendor GPU Telemetry:** Supports **NVIDIA CUDA** (`nvidia-ml-py` / `pynvml`), **AMD ROCm** (`amdsmi` + Linux kernel `sysfs`), and **Apple Silicon** (`IOAccelerator` unified memory via `ioreg`), with automatic fallback to Ollama runtime VRAM metrics and CPU-only mode.
- **Standardized Benchmarking:** Evaluates local models across identical prompts and exports `ttft_s`, `tok_per_s`, `peak_gpu_pct`, `peak_vram_gb`, and `offload` to CSV.

---

## Installation

### From PyPI

```bash
pip install ollama-monitor
```

### From Source (Development)

```bash
git clone [https://github.com/SreeshanthReddy46/ollama-monitor.git](https://github.com/SreeshanthReddy46/ollama-monitor.git)
cd ollama-monitor
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
```

---

## Quick Start

1. Ensure [Ollama](https://ollama.com) is running locally (`ollama serve` or the desktop app) and at least one model is downloaded (`ollama pull llama3.2:3b`).
2. Launch the monitor with zero arguments:

```bash
ollama-monitor
```

### Terminal HUD Preview

```text
╭────────────────────────────────────────────────────────────────────────────────────────────────╮
│  ollama-monitor   llama3.2:3b  •  localhost:11434  •  ● GPU 100%                               │
╰────────────────────────────────────────────────────────────────────────────────────────────────╯
╭─ Session ──────────────────────────────────────────────────╮╭─ Telemetry ──────────────────────╮
│ You  Explain KV caching in one sentence.                   ││ THROUGHPUT                       │
│                                                            ││ Speed    46.8 tok/s              │
│ llama3.2:3b                                                ││ TTFT     0.19 s                  │
│ KV caching stores previously computed key and value        ││ Tokens   24                      │
│ tensors from past tokens so autoregressive decoding avoids ││                                  │
│ redundant attention projections.                           ││ ──────────────────────────────── │
│                                                            ││ CPU & MEMORY                     │
│                                                            ││ CPU      14.2%                   │
│                                                            ││ ███░░░░░░░░░░░░░░░░░░░░░         │
│                                                            ││ ················▁▂▃▄▄▃▂▁         │
│                                                            ││ RAM      9.4 / 32.0 GB (29%)     │
│                                                            ││                                  │
│                                                            ││ ──────────────────────────────── │
│                                                            ││ GPU & VRAM                       │
│                                                            ││ GPU      78%                     │
│                                                            ││ ███████████████████░░░░░         │
│                                                            ││ ················▁▂▆██▇▄▂         │
│                                                            ││ VRAM     3.1 / 6.0 GB            │
│                                                            ││ Device   NVIDIA GeForce RTX 3050 │
╰────────────────────────────────────────────────────────────╯╰──────────────────────────────────╯
You ❯
```

---

## CLI Reference & In-Chat Commands

### CLI Commands & Flags

| Command | Description |
| :--- | :--- |
| `ollama-monitor` | Auto-detect downloaded models and start interactive monitored chat. |
| `ollama-monitor run [model]` | Start chat with an optional specific model (e.g., `ollama-monitor run llama3.2:3b`). |
| `ollama-monitor bench` | Benchmark all locally downloaded models and save results to CSV. |
| `ollama-monitor bench --models m1 m2` | Benchmark specific models side by side. |
| `--host <url>` | Custom Ollama server URL (defaults to `OLLAMA_HOST` or `http://localhost:11434`). |
| `--out <path>` | Custom output CSV path for benchmark mode (default: `benchmark_results.csv`). |
| `--version` | Print installed `ollama-monitor` version. |

### In-Chat Slash Commands

| Command | Action |
| :--- | :--- |
| `/models` | List all models downloaded on your device along with parameter size, quantization, and load state. |
| `/model <name or #>` | Hot-swap to another downloaded model mid-session (e.g., `/model 2` or `/model qwen2.5:7b`). |
| `/clear` | Clear visible chat history and reset throughput counters. |
| `/exit` or `/quit` | Exit `ollama-monitor`. |

---

## Cross-Platform Hardware Telemetry

At startup, `ollama_monitor.stats` probes hardware telemetry backends in priority order without requiring `sudo` or spawning external CLI subprocesses per frame:

| Priority | Platform / Vendor | Backend Class | Telemetry Source | Memory Label |
| :--- | :--- | :--- | :--- | :--- |
| **1** | NVIDIA (Windows / Linux) | `_NvidiaBackend` | `nvidia-ml-py` (`pynvml`) NVML C-API | `VRAM` |
| **2** | AMD ROCm (Linux) | `_AmdSmiBackend` | `amdsmi` Python bindings | `VRAM` |
| **3** | AMD GPU (Linux) | `_AmdSysfsBackend` | `/sys/class/drm/card*/device/{gpu_busy_percent,mem_info_vram_*}` | `VRAM` |
| **4** | Apple Silicon (macOS) | `_AppleSiliconBackend` | `ioreg -r -d 1 -w 0 -c IOAccelerator` (rootless IOKit) | `Unified` |
| **5** | Any OS / iGPU / CPU | Fallback (`None`) | `psutil` CPU/RAM + Ollama `/api/ps` `size_vram` | `VRAM` |

---

## Architecture & Project Structure

```text
ollama-monitor/
├── .github/
│   └── workflows/
│       ├── ci.yml              # Ruff lint/format checks + pytest matrix (Python 3.9–3.12)
│       └── publish.yml         # Automated PyPI Trusted Publishing + GitHub Releases on v* tags
├── ollama_monitor/
│   ├── __init__.py             # Package version metadata (__version__)
│   ├── stats.py                # Cross-platform CPU, RAM, GPU/VRAM polling & sparkline rendering
│   ├── client.py               # Ollama REST API client (/api/tags, /api/ps, streaming /api/chat)
│   └── cli.py                  # Rich split-pane terminal UI, model resolver, and benchmark runner
├── tests/
│   └── test_monitor.py         # Hardware-independent unit tests with mocked Ollama responses
├── .gitignore
├── LICENSE
├── pyproject.toml              # PEP 621 package metadata, dependencies, CLI entrypoint, Ruff/Pytest config
└── README.md
```

---

## Module & Function Reference

### `ollama_monitor/stats.py`

Collects host CPU, system RAM, and hardware GPU telemetry, and renders fixed-width Unicode sparklines.

* **`make_sparkline(history: deque[float], width: int = 24) -> str`**
  * **Purpose:** Converts a rolling `deque` of `0–100` utilization percentages into a fixed-width Unicode bar string using `▁▂▃▄▅▆▇█`, left-padded with `·` until `width` samples accumulate.
* **`_NvidiaBackend` / `_AmdSmiBackend` / `_AmdSysfsBackend` / `_AppleSiliconBackend`**
  * **Purpose:** Encapsulate vendor-specific GPU initialization, shutdown hooks (`atexit`), and `.poll() -> tuple[float, float, float]` returning `(gpu_utilization_pct, memory_used_gb, memory_total_gb)`.
* **`_init_gpu_backend() -> Any | None`**
  * **Purpose:** Probes each GPU backend class in priority order and returns the first working instance, or `None` on CPU-only/unsupported hosts so the CLI never crashes on missing GPU drivers.
* **`get_stats() -> dict[str, Any]`**
  * **Purpose:** Returns a normalized telemetry snapshot dictionary with keys:
    * `cpu_pct` (`float`): Non-blocking system-wide CPU utilization percentage.
    * `ram_pct`, `ram_used_gb`, `ram_total_gb` (`float`): Virtual memory metrics from `psutil`.
    * `has_gpu` (`bool`), `gpu_name` (`str`), `gpu_backend` (`str`), `mem_label` (`str`): Active hardware backend metadata.
    * `gpu_pct`, `vram_used_gb`, `vram_total_gb` (`float | None`): Live GPU core load and memory usage.

---

### `ollama_monitor/client.py`

Handles all HTTP communication with the Ollama REST API (`DEFAULT_HOST` resolved from `OLLAMA_HOST` or `http://localhost:11434`).

* **`get_running_model_names(host: str = DEFAULT_HOST) -> set[str]`**
  * **Purpose:** Queries `GET /api/ps` to identify models currently resident in memory.
* **`list_local_models(host: str = DEFAULT_HOST) -> list[dict[str, Any]]`**
  * **Purpose:** Queries `GET /api/tags` to list all downloaded models on the host, enriched with `size_gb`, `param_size`, `quantization`, and `is_running` (sorted so currently loaded models appear first).
* **`get_model_runtime_info(model: str, host: str = DEFAULT_HOST) -> tuple[str, float | None]`**
  * **Purpose:** Queries `GET /api/ps`, computes `round((size_vram / size) * 100)`, and returns `(offload_label, model_vram_gb)`—for example `("GPU 100%", 3.12)` or `("GPU 60% / CPU 40%", 4.80)`.
* **`get_gpu_cpu_split(model: str, host: str = DEFAULT_HOST) -> str`**
  * **Purpose:** Convenience wrapper returning the formatted offload split string from `get_model_runtime_info`.
* **`stream_chat(model: str, messages: list[dict[str, str]], metrics: dict[str, Any], host: str = DEFAULT_HOST) -> Iterator[str]`**
  * **Purpose:** Streams newline-delimited JSON chunks from `POST /api/chat`, yielding content tokens as they arrive while updating `metrics` in-place:
    * `ttft`: Seconds elapsed from request dispatch to the first non-empty token.
    * `tok_s`: Live running token rate during streaming, overwritten on the final `done: true` chunk by Ollama's exact `eval_count / (eval_duration / 1e9)`.
    * `tokens`: Total generated token count.
    * `done` & `error`: Lifecycle completion flag and human-readable connection/HTTP error messages.

---

### `ollama_monitor/cli.py`

Implements the Rich terminal user interface, interactive chat loop, and automated benchmark runner.

* **`resolve_target_model(requested_model: str | None, host: str) -> str | None`**
  * **Purpose:** Validates an explicitly requested model against `list_local_models()`, or auto-selects / prompts with a numbered menu when `requested_model` is omitted.
* **`build_layout(...) -> Layout`**
  * **Purpose:** Constructs a responsive header + two-column (or stacked compact when terminal width is under 96 columns) Rich `Layout` containing the Markdown **Session** panel and the **Telemetry** HUD (`_make_bar`, `_kv_line`, sparklines, and offload status).
* **`_stream_worker(...)` & `_sample_hardware(...)`**
  * **Purpose:** Background daemon thread workers that decouple token streaming and 5 Hz peak hardware polling from the 4 Hz Rich `Live` render loop.
* **`run_chat(initial_model: str | None, host: str) -> None`**
  * **Purpose:** Manages multi-turn message history, slash commands (`/models`, `/model`, `/clear`, `/exit`), threaded streaming, and alternate-screen live rendering.
* **`run_benchmark(models: list[str] | None, host: str, csv_path: str = "benchmark_results.csv") -> None`**
  * **Purpose:** Executes `BENCH_PROMPTS` sequentially across target models (defaulting to all local models), records peak GPU %, peak VRAM, TTFT, and exact `tok/s`, prints per-model summaries, and writes results to CSV.
* **`main() -> None`**
  * **Purpose:** `argparse` CLI entrypoint registered as the `ollama-monitor` console script in `pyproject.toml`.

---

## Benchmark Mode & CSV Export

Run standardized benchmarks across your downloaded models:

```bash
ollama-monitor bench --models llama3.2:3b deepseek-coder-v2:16b --out benchmark_results.csv
```

### Example Terminal Output

```text
Benchmarking llama3.2:3b, deepseek-coder-v2:16b

── llama3.2:3b ──────────────────────────────────────────────────────────
  ✓ Prompt 1    45.4 tok/s   TTFT 0.18s   VRAM 3.12 GB   GPU 84%   GPU 100%
  ✓ Prompt 2    46.1 tok/s   TTFT 0.16s   VRAM 3.12 GB   GPU 86%   GPU 100%
  ✓ Prompt 3    44.9 tok/s   TTFT 0.17s   VRAM 3.12 GB   GPU 85%   GPU 100%

  Avg: 45.5 tok/s  •  TTFT: 0.17s  •  Peak VRAM: 3.12 GB  •  Offload: GPU 100%

── deepseek-coder-v2:16b ────────────────────────────────────────────────
  ✓ Prompt 1     8.3 tok/s   TTFT 0.64s   VRAM 5.88 GB   GPU 52%   GPU 60% / CPU 40%
  ✓ Prompt 2     8.5 tok/s   TTFT 0.59s   VRAM 5.88 GB   GPU 54%   GPU 60% / CPU 40%
  ✓ Prompt 3     8.2 tok/s   TTFT 0.61s   VRAM 5.88 GB   GPU 51%   GPU 60% / CPU 40%

  Avg: 8.3 tok/s  •  TTFT: 0.61s  •  Peak VRAM: 5.88 GB  •  Offload: GPU 60% / CPU 40%

✓ Saved CSV: benchmark_results.csv
```

### CSV Schema

| Column | Type | Description |
| :--- | :--- | :--- |
| `model` | `str` | Ollama model tag tested |
| `prompt_num` | `int` | Standardized prompt index (`1`–`3`) |
| `ttft_s` | `float` | Time to first token in seconds |
| `tok_per_s` | `float` | Exact generation speed (`eval_count / eval_duration`) |
| `peak_gpu_pct` | `float` | Maximum GPU core utilization sampled during generation |
| `peak_vram_gb` | `float` | Maximum VRAM (or unified memory) used in GB |
| `offload` | `str` | Final layer placement reported by `/api/ps` |

---

## Development & Testing

Run the linter, formatter check, and hardware-independent unit test suite before submitting changes:

```bash
ruff check .
ruff format --check .
python -m pytest -v
```

---

## License

Released under the [MIT License](LICENSE).