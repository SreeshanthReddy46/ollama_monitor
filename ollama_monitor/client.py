from __future__ import annotations
import json
import os
import time
from collections.abc import Iterator
from typing import Any
import requests

DEFAULT_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
if DEFAULT_HOST.startswith(("http://", "https://")):
    DEFAULT_HOST = f"http://{DEFAULT_HOST}"


def get_cpu_gpu_split(model: str, host: str = DEFAULT_HOST) -> str:
    """Query /api/ps to determine the active model's VRAM vs. system RAM split."""
    url = f"{host.rstrip('/')}/api/ps"
    try:
        resp = requests.get(url, timeout=1.5)
        resp.raise_for_status()
        models = resp.json().get("models", [])
    except Exception:
        return "Unavailable"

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
        return "Idle / Unloaded"
    size = target.get("size", 0)
    size_vram = target.get("size_vram", 0)
    if size <= 0:
        return "Unknown"

    gpu_pct = round((size_vram / size) * 100)
    if gpu_pct >= 100:
        return "Gpu 100%"
    if gpu_pct <= 0:
        return "CPU 0%"

    return f"GPU {gpu_pct}% / CPU {100 - gpu_pct}%"

def stream_chat(
        model: str,
        messages: list[dict[str, str]],
        metrics: dict[str, Any],
        host: str = DEFAULT_HOST
) -> Iterator[str]:
    """
        Stream tokens from Ollama's POST /api/chat endpoint and update `metrics` in-place:
          - ttft: Time to first token (seconds)
          - tok_s: Live estimate during generation; exact eval_count/eval_duration on completion
          - tokens: Total generated token count
          - done: Completion boolean
          - error: Human-readable error message if the request fails
        """
    metrics.update({
        "ttft": None,
        "tok_s": 0.0,
        "tokens": 0,
        "done": False,
        "error": None,
    })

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
                metrics["error"] = f"Ollama error: ({resp.status_code}): {err_detail}"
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
                    elapsed = now = t_first
                    if elapsed > 0:
                        metrics["tok_s"] = metrics["tokens"] / elapsed
                    yield content

                if chunk.get("done"):
                    eval_count = chunk.get("eval_count")
                    eval_duration = chunk.get("eval_duration")

                    if eval_count and eval_duration and eval_duration > 0:
                        metrics["tokens"] = int(eval_count)
                        metrics["tok_s"] = eval_count / (eval_duration / 1e9)
                    metrics["done"] = True
                    return
    except requests.exceptions.ConnectionError:
        metrics["error"] = f"Cannot connect to ollama at {host}. Ensure `Ollama Serve` is running."
        metrics["done"] = True
    except requests.exceptions.Timeout:
        metrics["error"] = f"Request {host} timeout."
        metrics["done"] = True
    except Exception as ex:
        metrics["error"] = f"Unexpected error: {ex}"
        metrics["done"] = True
