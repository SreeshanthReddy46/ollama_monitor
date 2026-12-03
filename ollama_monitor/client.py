from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from typing import Any

import requests

DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
if not DEFAULT_HOST.startswith(("http://", "https://")):
    DEFAULT_HOST = f"http://{DEFAULT_HOST}"

BYTES_PER_GB = 1024**3


def get_running_model_names(host: str = DEFAULT_HOST) -> set[str]:
    """Return the set of model names currently loaded in Ollama memory (/api/ps)."""
    url = f"{host.rstrip('/')}/api/ps"
    try:
        resp = requests.get(url, timeout=1.5)
        resp.raise_for_status()
        return {m.get("name", "") for m in resp.json().get("models", []) if m.get("name")}
    except Exception:
        return set()


def list_local_models(host: str = DEFAULT_HOST) -> list[dict[str, Any]]:
    """
    Fetch all models downloaded on the user's machine via GET /api/tags.
    Currently loaded models are surfaced first, preserving Ollama's order otherwise.
    """
    url = f"{host.rstrip('/')}/api/tags"
    resp = requests.get(url, timeout=3.0)
    resp.raise_for_status()
    raw_models = resp.json().get("models", [])
    running = get_running_model_names(host)

    parsed: list[dict[str, Any]] = []
    for item in raw_models:
        name = item.get("name", "")
        if not name:
            continue
        details = item.get("details") or {}
        size_bytes = int(item.get("size") or 0)
        parsed.append(
            {
                "name": name,
                "size_gb": round(size_bytes / BYTES_PER_GB, 2),
                "param_size": str(details.get("parameter_size") or ""),
                "quantization": str(details.get("quantization_level") or ""),
                "is_running": name in running,
            }
        )

    parsed.sort(key=lambda m: (not m["is_running"],))
    return parsed


def get_model_runtime_info(model: str, host: str = DEFAULT_HOST) -> tuple[str, float | None]:
    """
    Query /api/ps and return (offload_label, model_vram_gb).
    Works across CUDA, Metal, ROCm, Vulkan, and CPU backends.
    """
    url = f"{host.rstrip('/')}/api/ps"
    try:
        resp = requests.get(url, timeout=1.5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except Exception:
        return "Unavailable", None

    target = None
    base_query = model.split(":")[0]
    for item in models:
        name = item.get("name", "")
        if name == model:
            target = item
            break
        if name.split(":")[0] == base_query:
            target = item

    if not target:
        return "Idle / Unloaded", None

    size = int(target.get("size") or 0)
    size_vram = int(target.get("size_vram") or 0)
    vram_gb = round(size_vram / BYTES_PER_GB, 2) if size_vram > 0 else 0.0

    if size <= 0:
        return "Unknown", vram_gb

    gpu_pct = round((size_vram / size) * 100)
    if gpu_pct >= 100:
        return "GPU 100%", vram_gb
    if gpu_pct <= 0:
        return "CPU 100%", 0.0
    return f"GPU {gpu_pct}% / CPU {100 - gpu_pct}%", vram_gb


def get_gpu_cpu_split(model: str, host: str = DEFAULT_HOST) -> str:
    """Query /api/ps to determine the active model's VRAM vs. system RAM split."""
    split_label, _ = get_model_runtime_info(model, host=host)
    return split_label


def stream_chat(
    model: str,
    messages: list[dict[str, str]],
    metrics: dict[str, Any],
    host: str = DEFAULT_HOST,
) -> Iterator[str]:
    """
    Stream tokens from Ollama's POST /api/chat endpoint and update `metrics` in-place:
      - ttft: Time to first token (seconds)
      - tok_s: Live estimate during generation; exact eval_count/eval_duration on completion
      - tokens: Total generated token count
      - done: Completion boolean
      - error: Human-readable error message if the request fails
    """
    metrics.update(
        {
            "ttft": None,
            "tok_s": 0.0,
            "tokens": 0,
            "done": False,
            "error": None,
        }
    )

    url = f"{host.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
    }

    t_start = time.perf_counter()
    t_first: float | None = None

    try:
        with requests.post(url, json=payload, stream=True, timeout=180) as resp:
            if not resp.ok:
                try:
                    err_detail = resp.json().get("error", resp.text)
                except Exception:
                    err_detail = resp.text or f"HTTP {resp.status_code}"
                metrics["error"] = f"Ollama error ({resp.status_code}): {err_detail}"
                metrics["done"] = True
                return

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue

                chunk = json.loads(raw_line)
                if "error" in chunk:
                    metrics["error"] = str(chunk["error"])
                    metrics["done"] = True
                    return

                content = chunk.get("message", {}).get("content", "")
                if content:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                        metrics["ttft"] = t_first - t_start

                    metrics["tokens"] += 1
                    elapsed = now - t_first
                    if elapsed > 0:
                        metrics["tok_s"] = metrics["tokens"] / elapsed
                    yield content

                if chunk.get("done"):
                    eval_count = chunk.get("eval_count")
                    eval_duration = chunk.get("eval_duration")  # nanoseconds
                    if eval_count and eval_duration and eval_duration > 0:
                        metrics["tokens"] = int(eval_count)
                        metrics["tok_s"] = eval_count / (eval_duration / 1e9)
                    metrics["done"] = True
                    return

    except requests.exceptions.ConnectionError:
        metrics["error"] = f"Cannot connect to Ollama at {host}. Ensure `ollama serve` is running."
        metrics["done"] = True
    except requests.exceptions.Timeout:
        metrics["error"] = f"Request to {host} timed out."
        metrics["done"] = True
    except Exception as exc:
        metrics["error"] = f"Unexpected error: {exc}"
        metrics["done"] = True