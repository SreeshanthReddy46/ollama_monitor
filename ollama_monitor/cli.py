from __future__ import annotations

import argparse
import csv
import threading
import time
from collections import deque
from typing import Any

import requests
from rich import box
from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from ollama_monitor import __version__
from ollama_monitor.client import (
    DEFAULT_HOST,
    get_model_runtime_info,
    list_local_models,
    stream_chat,
)
from ollama_monitor.stats import get_stats, make_sparkline

console = Console()

BENCH_PROMPTS = [
    "Explain how virtual memory paging works in 4 concise bullet points.",
    "Write a Python function to find the longest palindromic substring in O(n^2) time.",
    "Compare B-Trees and LSM-Trees for write-heavy database workloads in 4 bullet points.",
]


def _make_bar(pct: float, width: int = 22, fill_style: str = "green") -> Text:
    """Render a clean, fixed-width horizontal meter without table borders."""
    clamped = max(0.0, min(100.0, float(pct)))
    filled = int(round((clamped / 100.0) * width))
    empty = max(0, width - filled)

    bar = Text()
    bar.append("█" * filled, style=fill_style)
    bar.append("░" * empty, style="bright_black")
    return bar


def _kv_line(label: str, value: str, value_style: str = "bold white", label_width: int = 9) -> Text:
    """Format a single aligned key-value telemetry line."""
    line = Text()
    line.append(f"{label:<{label_width}}", style="dim")
    line.append(value, style=value_style)
    return line


def _tail_lines(text: str, max_lines: int) -> str:
    """Keep the active tail of long responses visible inside the chat pane."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "...\n" + "\n".join(lines[-max_lines:])


def _print_local_models(models: list[dict[str, Any]]) -> None:
    """Print downloaded models as a clean numbered list (no wide ASCII tables)."""
    for idx, item in enumerate(models, start=1):
        badge = " [bold green]● loaded[/bold green]" if item["is_running"] else ""
        meta_parts = [p for p in (item["param_size"], item["quantization"], f"{item['size_gb']:.2f} GB") if p]
        meta = " • ".join(meta_parts)
        console.print(
            f"  [bold cyan]{idx:>2}.[/bold cyan] [bold white]{item['name']}[/bold white]"
            f"  [dim]({meta})[/dim]{badge}"
        )


def resolve_target_model(requested_model: str | None, host: str) -> str | None:
    """
    Resolve which model to run based on what is actually downloaded on the user's laptop.
    If no model is specified, auto-picks when 1 exists or prompts with a numbered list.
    """
    try:
        local_models = list_local_models(host)
    except requests.exceptions.ConnectionError:
        console.print(f"\n[bold red]Cannot connect to Ollama at {host}.[/bold red]")
        console.print("[dim]Start Ollama first (`ollama serve` or open the Ollama app) and retry.[/dim]\n")
        return None
    except Exception as exc:
        console.print(f"\n[bold red]Failed to query Ollama models:[/bold red] {exc}\n")
        return None

    if not local_models:
        console.print("\n[bold yellow]No downloaded models found on this device.[/bold yellow]")
        console.print(
            "[dim]Pull any model first (for example: [bold]ollama pull llama3.2:3b[/bold]).[/dim]\n"
        )
        return None

    if requested_model:
        exact = next((m["name"] for m in local_models if m["name"] == requested_model), None)
        if exact:
            return exact

        latest_match = next(
            (m["name"] for m in local_models if m["name"] == f"{requested_model}:latest"),
            None,
        )
        if latest_match:
            return latest_match

        console.print(f"\n[bold yellow]Model '{requested_model}' is not downloaded locally.[/bold yellow]")
        console.print("[dim]Available models on this device:[/dim]")
        _print_local_models(local_models)
        console.print(f"\n[dim]Run [bold]ollama pull {requested_model}[/bold] or choose one above.[/dim]\n")
        return None

    if len(local_models) == 1:
        chosen = local_models[0]["name"]
        console.print(f"[dim]Auto-selected local model:[/dim] [bold white]{chosen}[/bold white]")
        return chosen

    console.print("\n[bold cyan]Downloaded Ollama models on this device:[/bold cyan]\n")
    _print_local_models(local_models)

    while True:
        try:
            choice = console.input("\n[bold cyan]Select model [1]:[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print()
            return None

        if not choice:
            return local_models[0]["name"]

        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(local_models):
                return local_models[idx - 1]["name"]
            console.print(f"[yellow]Enter a number between 1 and {len(local_models)}.[/yellow]")
            continue

        matched = next(
            (m["name"] for m in local_models if m["name"] in {choice, f"{choice}:latest"}),
            None,
        )
        if matched:
            return matched

        console.print("[yellow]Unknown selection. Enter a number or exact model name.[/yellow]")


def build_layout(
    model: str,
    host: str,
    messages: list[dict[str, str]],
    stats: dict[str, Any],
    metrics: dict[str, Any],
    split_label: str,
    model_vram_gb: float | None,
    cpu_hist: deque[float],
    gpu_hist: deque[float],
    height: int | None = None,
) -> Layout:
    """Construct a responsive header + split-pane dashboard without tables."""
    root = Layout(name="root")
    if height is not None:
        root.size = height

    compact = console.size.width < 96
    root.split_column(
        Layout(name="header", size=3),
        Layout(name="body", ratio=1),
    )

    if compact:
        root["body"].split_column(
            Layout(name="chat", ratio=2),
            Layout(name="telemetry", size=16),
        )
    else:
        root["body"].split_row(
            Layout(name="chat", ratio=2),
            Layout(name="telemetry", ratio=1, minimum_size=36),
        )

    # --- Top Status Bar ---
    clean_host = host.replace("http://", "").replace("https://", "")
    if "GPU 100%" in split_label:
        offload_style = "bold green"
        dot = "●"
    elif "CPU" in split_label:
        offload_style = "bold yellow"
        dot = "◐"
    else:
        offload_style = "dim"
        dot = "○"

    header_text = Text()
    header_text.append(" ollama-monitor ", style="bold black on cyan")
    header_text.append(f"  {model}", style="bold white")
    header_text.append(f"  •  {clean_host}  •  ", style="dim")
    header_text.append(f"{dot} {split_label}", style=offload_style)

    root["header"].update(
        Panel(header_text, border_style="bright_black", box=box.ROUNDED, padding=(0, 1))
    )

    # --- Left / Top Pane: Conversational Stream ---
    chat_items: list[RenderableType] = []
    usable_height = (height or console.size.height) - (22 if compact else 8)
    max_msg_lines = max(6, usable_height - 4)
    visible_messages = messages[-4:] if messages else []

    if not visible_messages:
        chat_items.append(
            Text.from_markup(
                "[dim]Type a prompt below to start chatting.\n"
                "Commands: [bold]/models[/bold]  •  [bold]/model <name|#>[/bold]  •  "
                "[bold]/clear[/bold]  •  [bold]/exit[/bold][/dim]"
            )
        )
    else:
        for idx, msg in enumerate(visible_messages):
            role = msg["role"]
            content = msg["content"]
            is_last = idx == len(visible_messages) - 1

            if role == "user":
                user_line = Text()
                user_line.append("You  ", style="bold cyan")
                user_line.append(content, style="white")
                chat_items.append(user_line)
                chat_items.append(Text(""))
            else:
                assistant_header = Text(f"{model}", style="bold green")
                chat_items.append(assistant_header)
                if content:
                    clipped = _tail_lines(content, max_msg_lines if is_last else 5)
                    chat_items.append(Markdown(clipped))
                else:
                    chat_items.append(Text("▌", style="blink green"))
                if not is_last:
                    chat_items.append(Rule(style="bright_black"))

    if metrics.get("error"):
        chat_items.append(Text(""))
        chat_items.append(Text(f"Error: {metrics['error']}", style="bold red"))

    root["chat"].update(
        Panel(
            Group(*chat_items),
            title="[bold cyan]Session[/bold cyan]",
            title_align="left",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    # --- Right / Bottom Pane: Clean Telemetry HUD ---
    ttft_val = f"{metrics['ttft']:.2f} s" if metrics.get("ttft") is not None else "—"
    tok_s_val = f"{metrics['tok_s']:.1f} tok/s" if metrics.get("tok_s", 0) > 0 else "—"
    tok_cnt = f"{metrics.get('tokens', 0):,}"

    cpu_pct = stats["cpu_pct"]
    ram_val = f"{stats['ram_used_gb']:.1f} / {stats['ram_total_gb']:.1f} GB ({stats['ram_pct']:.0f}%)"

    telemetry_blocks: list[RenderableType] = [
        Text("THROUGHPUT", style="bold dim"),
        _kv_line("Speed", tok_s_val, "bold magenta"),
        _kv_line("TTFT", ttft_val, "white"),
        _kv_line("Tokens", tok_cnt, "white"),
        Text(""),
        Rule(style="bright_black"),
        Text("CPU & MEMORY", style="bold dim"),
        _kv_line("CPU", f"{cpu_pct:.1f}%", "bold blue"),
        _make_bar(cpu_pct, width=24, fill_style="blue"),
        Text(make_sparkline(cpu_hist, width=24), style="blue"),
        _kv_line("RAM", ram_val, "white"),
        Text(""),
        Rule(style="bright_black"),
        Text("GPU & VRAM", style="bold dim"),
    ]

    if stats["has_gpu"] and stats["gpu_pct"] is not None:
        gpu_pct = stats["gpu_pct"]
        vram_val = f"{stats['vram_used_gb']:.1f} / {stats['vram_total_gb']:.1f} GB"
        telemetry_blocks.extend(
            [
                _kv_line("GPU", f"{gpu_pct:.0f}%", "bold green"),
                _make_bar(gpu_pct, width=24, fill_style="green"),
                Text(make_sparkline(gpu_hist, width=24), style="green"),
                _kv_line(stats.get("mem_label", "VRAM"), vram_val, "white"),
                _kv_line("Device", stats["gpu_name"][:22], "dim"),
            ]
        )
    else:
        runtime_vram = f"{model_vram_gb:.2f} GB (Ollama)" if model_vram_gb is not None else "N/A"
        telemetry_blocks.extend(
            [
                _kv_line("GPU", split_label, "bold green" if "GPU" in split_label else "dim"),
                _kv_line("VRAM", runtime_vram, "white"),
            ]
        )

    root["telemetry"].update(
        Panel(
            Group(*telemetry_blocks),
            title="[bold green]Telemetry[/bold green]",
            title_align="left",
            border_style="green",
            box=box.ROUNDED,
            padding=(0, 1),
        )
    )

    return root


def _render_static_frame(
    model: str,
    host: str,
    messages: list[dict[str, str]],
    stats: dict[str, Any],
    metrics: dict[str, Any],
    split_label: str,
    model_vram_gb: float | None,
    cpu_hist: deque[float],
    gpu_hist: deque[float],
) -> None:
    """Render a cleanly sized frame above the interactive input prompt."""
    frame_height = max(22, console.size.height - 3)
    console.clear()
    console.print(
        build_layout(
            model,
            host,
            messages,
            stats,
            metrics,
            split_label,
            model_vram_gb,
            cpu_hist,
            gpu_hist,
            height=frame_height,
        )
    )


def _stream_worker(
    model: str,
    prompt_messages: list[dict[str, str]],
    assistant_msg: dict[str, str],
    metrics: dict[str, Any],
    host: str,
    done_event: threading.Event,
) -> None:
    """Stream tokens in a background thread and signal completion via done_event."""
    for token in stream_chat(model, prompt_messages, metrics, host=host):
        assistant_msg["content"] += token
    done_event.set()


def _sample_hardware(
    model: str,
    host: str,
    stop_event: threading.Event,
    hw_stats: dict[str, Any],
) -> None:
    """Sample peak GPU/VRAM usage and offload split while a benchmark prompt runs."""
    while not stop_event.is_set():
        st = get_stats()
        if st["gpu_pct"] is not None and st["gpu_pct"] > hw_stats["peak_gpu"]:
            hw_stats["peak_gpu"] = st["gpu_pct"]
        if st["vram_used_gb"] is not None and st["vram_used_gb"] > hw_stats["peak_vram"]:
            hw_stats["peak_vram"] = st["vram_used_gb"]

        current_split, ollama_vram = get_model_runtime_info(model, host)
        if current_split not in {"Idle / Unloaded", "Unavailable", "Unknown"}:
            hw_stats["split_label"] = current_split
        if (
            st["vram_used_gb"] is None
            and ollama_vram is not None
            and ollama_vram > hw_stats["peak_vram"]
        ):
            hw_stats["peak_vram"] = ollama_vram
        time.sleep(0.2)


def run_chat(initial_model: str | None, host: str) -> None:
    """Interactive multi-turn chat loop with a 4 Hz live telemetry sidebar."""
    model = resolve_target_model(initial_model, host)
    if not model:
        return

    messages: list[dict[str, str]] = []
    cpu_hist: deque[float] = deque(maxlen=30)
    gpu_hist: deque[float] = deque(maxlen=30)
    metrics: dict[str, Any] = {"ttft": None, "tok_s": 0.0, "tokens": 0, "error": None}

    current_stats = get_stats()
    cpu_hist.append(current_stats["cpu_pct"])
    if current_stats["gpu_pct"] is not None:
        gpu_hist.append(current_stats["gpu_pct"])
    split_label, model_vram_gb = get_model_runtime_info(model, host)

    _render_static_frame(
        model,
        host,
        messages,
        current_stats,
        metrics,
        split_label,
        model_vram_gb,
        cpu_hist,
        gpu_hist,
    )

    while True:
        try:
            user_input = console.input("[bold cyan]You ❯[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Exiting ollama-monitor.[/dim]")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "/quit"}:
            console.print("[dim]Goodbye.[/dim]")
            break

        if cmd == "/models":
            try:
                installed = list_local_models(host)
                console.print("\n[bold cyan]Downloaded models on this device:[/bold cyan]")
                _print_local_models(installed)
                console.print("[dim]Switch with /model <name> or /model <number>[/dim]")
            except Exception as exc:
                console.print(f"[red]Could not fetch models: {exc}[/red]")
            continue

        if cmd == "/clear":
            messages.clear()
            metrics = {"ttft": None, "tok_s": 0.0, "tokens": 0, "error": None}
            current_stats = get_stats()
            _render_static_frame(
                model,
                host,
                messages,
                current_stats,
                metrics,
                split_label,
                model_vram_gb,
                cpu_hist,
                gpu_hist,
            )
            continue

        if cmd.startswith("/model"):
            parts = user_input.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print("[yellow]Usage: /model <model_name_or_number> (type /models to list)[/yellow]")
                continue

            target_arg = parts[1].strip()
            if target_arg.isdigit():
                try:
                    installed = list_local_models(host)
                    idx = int(target_arg)
                    if 1 <= idx <= len(installed):
                        model = installed[idx - 1]["name"]
                    else:
                        console.print(f"[yellow]Enter a number between 1 and {len(installed)}.[/yellow]")
                        continue
                except Exception as exc:
                    console.print(f"[red]Failed to list local models: {exc}[/red]")
                    continue
            else:
                resolved = resolve_target_model(target_arg, host)
                if not resolved:
                    continue
                model = resolved

            split_label, model_vram_gb = get_model_runtime_info(model, host)
            current_stats = get_stats()
            _render_static_frame(
                model,
                host,
                messages,
                current_stats,
                metrics,
                split_label,
                model_vram_gb,
                cpu_hist,
                gpu_hist,
            )
            continue

        messages.append({"role": "user", "content": user_input})
        messages.append({"role": "assistant", "content": ""})

        done_event = threading.Event()
        worker_thread = threading.Thread(
            target=_stream_worker,
            args=(model, messages[:-1], messages[-1], metrics, host, done_event),
            daemon=True,
        )
        worker_thread.start()

        tick = 0
        with Live(
            build_layout(
                model,
                host,
                messages,
                current_stats,
                metrics,
                split_label,
                model_vram_gb,
                cpu_hist,
                gpu_hist,
            ),
            console=console,
            refresh_per_second=4,
            screen=True,
        ) as live:
            while not done_event.is_set():
                current_stats = get_stats()
                cpu_hist.append(current_stats["cpu_pct"])
                if current_stats["gpu_pct"] is not None:
                    gpu_hist.append(current_stats["gpu_pct"])

                if tick % 4 == 0:
                    split_label, model_vram_gb = get_model_runtime_info(model, host)
                tick += 1

                live.update(
                    build_layout(
                        model,
                        host,
                        messages,
                        current_stats,
                        metrics,
                        split_label,
                        model_vram_gb,
                        cpu_hist,
                        gpu_hist,
                    )
                )
                time.sleep(0.25)

            current_stats = get_stats()
            split_label, model_vram_gb = get_model_runtime_info(model, host)
            live.update(
                build_layout(
                    model,
                    host,
                    messages,
                    current_stats,
                    metrics,
                    split_label,
                    model_vram_gb,
                    cpu_hist,
                    gpu_hist,
                )
            )

        _render_static_frame(
            model,
            host,
            messages,
            current_stats,
            metrics,
            split_label,
            model_vram_gb,
            cpu_hist,
            gpu_hist,
        )


def run_benchmark(models: list[str] | None, host: str, csv_path: str = "benchmark_results.csv") -> None:
    """Benchmark specified models or auto-detect all locally downloaded models on the device."""
    target_models = models
    if not target_models:
        try:
            local = list_local_models(host)
        except Exception as exc:
            console.print(f"\n[bold red]Cannot fetch local models from {host}:[/bold red] {exc}\n")
            return

        if not local:
            console.print("\n[bold yellow]No downloaded models found on this device.[/bold yellow]")
            console.print(
                "[dim]Pull at least one model first (e.g., [bold]ollama pull llama3.2:3b[/bold]).[/dim]\n"
            )
            return

        target_models = [m["name"] for m in local]

    rows: list[dict[str, Any]] = []
    console.print(f"\n[bold cyan]Benchmarking[/bold cyan] {', '.join(target_models)}\n")

    for model in target_models:
        console.print(Rule(f"[bold white]{model}[/bold white]", align="left", style="bright_black"))
        model_rows: list[dict[str, Any]] = []

        for idx, prompt in enumerate(BENCH_PROMPTS, start=1):
            metrics: dict[str, Any] = {}
            hw_stats: dict[str, Any] = {
                "peak_gpu": 0.0,
                "peak_vram": 0.0,
                "split_label": "Unknown",
            }
            stop_sampler = threading.Event()

            sampler = threading.Thread(
                target=_sample_hardware,
                args=(model, host, stop_sampler, hw_stats),
                daemon=True,
            )
            sampler.start()

            with console.status(f"[dim]Running prompt {idx}/{len(BENCH_PROMPTS)}...[/dim]", spinner="dots"):
                deque(
                    stream_chat(model, [{"role": "user", "content": prompt}], metrics, host=host),
                    maxlen=0,
                )

            stop_sampler.set()
            sampler.join(timeout=1.0)

            if metrics.get("error"):
                console.print(f"  [bold red]✗ Aborted:[/bold red] {metrics['error']}\n")
                return

            row = {
                "model": model,
                "prompt_num": idx,
                "ttft_s": round(metrics.get("ttft") or 0.0, 3),
                "tok_per_s": round(metrics.get("tok_s") or 0.0, 2),
                "peak_gpu_pct": round(hw_stats["peak_gpu"], 1),
                "peak_vram_gb": round(hw_stats["peak_vram"], 2),
                "offload": hw_stats["split_label"],
            }
            rows.append(row)
            model_rows.append(row)

            console.print(
                f"  [green]✓[/green] Prompt {idx}   "
                f"[bold magenta]{row['tok_per_s']:>5.1f} tok/s[/bold magenta]   "
                f"[dim]TTFT[/dim] {row['ttft_s']:.2f}s   "
                f"[dim]VRAM[/dim] {row['peak_vram_gb']:.2f} GB   "
                f"[dim]GPU[/dim] {row['peak_gpu_pct']:.0f}%   "
                f"[cyan]{row['offload']}[/cyan]"
            )

        avg_tok_s = sum(r["tok_per_s"] for r in model_rows) / len(model_rows)
        avg_ttft = sum(r["ttft_s"] for r in model_rows) / len(model_rows)
        max_vram = max(r["peak_vram_gb"] for r in model_rows)
        console.print(
            f"\n  [bold]Avg:[/bold] [bold magenta]{avg_tok_s:.1f} tok/s[/bold magenta]  •  "
            f"[bold]TTFT:[/bold] {avg_ttft:.2f}s  •  "
            f"[bold]Peak VRAM:[/bold] {max_vram:.2f} GB  •  "
            f"[bold]Offload:[/bold] {model_rows[-1]['offload']}\n"
        )

    fieldnames = [
        "model",
        "prompt_num",
        "ttft_s",
        "tok_per_s",
        "peak_gpu_pct",
        "peak_vram_gb",
        "offload",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    console.print(f"[bold green]✓ Saved CSV:[/bold green] {csv_path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ollama-monitor",
        description="Real-time CPU/GPU/VRAM and token throughput monitor for local Ollama models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Ollama server URL (default: {DEFAULT_HOST})")
    parser.add_argument("--bench", action="store_true", help="Run benchmark suite and export results to CSV")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific models to benchmark (defaults to all downloaded models on this device)",
    )
    parser.add_argument(
        "--out",
        default="benchmark_results.csv",
        help="Output CSV path for benchmark mode",
    )

    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Start interactive chat with live telemetry sidebar")
    run_parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Optional model name (auto-detects downloaded models if omitted)",
    )
    run_parser.add_argument("--host", default=None, help="Ollama server URL")

    bench_parser = subparsers.add_parser(
        "bench",
        help="Benchmark downloaded models and save metrics to CSV",
    )
    bench_parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Specific models to compare (defaults to all downloaded models)",
    )
    bench_parser.add_argument("--out", default="benchmark_results.csv", help="Output CSV path")
    bench_parser.add_argument("--host", default=None, help="Ollama server URL")

    args = parser.parse_args()
    host = getattr(args, "host", None) or DEFAULT_HOST

    if args.command == "bench" or args.bench:
        run_benchmark(args.models, host=host, csv_path=args.out)
    elif args.command == "run":
        run_chat(args.model, host=host)
    else:
        run_chat(None, host=host)


if __name__ == "__main__":
    main()