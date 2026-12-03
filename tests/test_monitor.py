from __future__ import annotations

import json
from collections import deque
from unittest.mock import MagicMock, patch

import requests

from ollama_monitor import stats
from ollama_monitor.client import (
    get_gpu_cpu_split,
    get_model_runtime_info,
    list_local_models,
    stream_chat,
)


def test_make_sparkline_width_and_bounds() -> None:
    history = deque([0.0, 25.0, 50.0, 75.0, 100.0], maxlen=30)
    rendered = stats.make_sparkline(history, width=10)
    assert len(rendered) == 10
    assert rendered.startswith("·····")
    assert rendered[-1] == "█"


def test_get_stats_cpu_fallback(monkeypatch) -> None:
    monkeypatch.setattr(stats, "_GPU_BACKEND", None)
    data = stats.get_stats()

    assert 0.0 <= data["cpu_pct"] <= 100.0
    assert data["ram_total_gb"] > 0
    assert data["has_gpu"] is False
    assert data["gpu_name"] == "N/A"
    assert data["gpu_pct"] is None


@patch("ollama_monitor.client.requests.get")
def test_list_local_models_prioritizes_running(mock_get: MagicMock) -> None:
    ps_resp = MagicMock()
    ps_resp.raise_for_status.return_value = None
    ps_resp.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}

    tags_resp = MagicMock()
    tags_resp.raise_for_status.return_value = None
    tags_resp.json.return_value = {
        "models": [
            {
                "name": "gemma2:2b",
                "size": 1_600_000_000,
                "details": {"parameter_size": "2.6B", "quantization_level": "Q4_0"},
            },
            {
                "name": "qwen2.5:7b",
                "size": 4_700_000_000,
                "details": {"parameter_size": "7.6B", "quantization_level": "Q4_K_M"},
            },
        ]
    }

    def side_effect(url: str, timeout: float = 1.5):
        return ps_resp if url.endswith("/api/ps") else tags_resp

    mock_get.side_effect = side_effect

    models = list_local_models()
    assert [m["name"] for m in models] == ["qwen2.5:7b", "gemma2:2b"]
    assert models[0]["is_running"] is True
    assert models[1]["is_running"] is False


@patch("ollama_monitor.client.requests.get")
def test_get_gpu_cpu_split_and_vram(mock_get: MagicMock) -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "models": [
            {"name": "llama3.2:3b", "size": 3_000_000_000, "size_vram": 3_000_000_000},
            {"name": "deepseek-coder-v2:16b", "size": 10_000_000_000, "size_vram": 6_000_000_000},
        ]
    }
    mock_get.return_value = mock_resp

    assert get_gpu_cpu_split("llama3.2:3b") == "GPU 100%"
    assert get_gpu_cpu_split("deepseek-coder-v2:16b") == "GPU 60% / CPU 40%"
    assert get_gpu_cpu_split("unloaded-model:7b") == "Idle / Unloaded"

    split, vram_gb = get_model_runtime_info("deepseek-coder-v2:16b")
    assert split == "GPU 60% / CPU 40%"
    assert vram_gb == round(6_000_000_000 / (1024**3), 2)


@patch("ollama_monitor.client.requests.post")
def test_stream_chat_tokens_and_final_tok_per_sec(mock_post: MagicMock) -> None:
    lines = [
        json.dumps({"message": {"content": "Hello"}, "done": False}),
        json.dumps({"message": {"content": " world"}, "done": False}),
        json.dumps(
            {
                "message": {"content": ""},
                "done": True,
                "eval_count": 20,
                "eval_duration": 500_000_000,
            }
        ),
    ]

    mock_resp = MagicMock()
    mock_resp.ok = True
    mock_resp.iter_lines.return_value = iter(lines)
    mock_post.return_value.__enter__.return_value = mock_resp

    metrics: dict = {}
    tokens = list(stream_chat("llama3.2:3b", [{"role": "user", "content": "hi"}], metrics))

    assert "".join(tokens) == "Hello world"
    assert metrics["done"] is True
    assert metrics["error"] is None
    assert metrics["ttft"] is not None
    assert metrics["tokens"] == 20
    assert round(metrics["tok_s"], 1) == 40.0


@patch("ollama_monitor.client.requests.post", side_effect=requests.exceptions.ConnectionError)
def test_stream_chat_connection_error(mock_post: MagicMock) -> None:
    metrics: dict = {}
    tokens = list(stream_chat("llama3.2:3b", [{"role": "user", "content": "hi"}], metrics))

    assert tokens == []
    assert metrics["done"] is True
    assert "Cannot connect to Ollama" in metrics["error"]