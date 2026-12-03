from __future__ import annotations
import atexit
import platform
import re
import subprocess
from collections import deque
from importlib.resources import read_text
from pathlib import Path
from typing import Any, Tuple
import psutil
import sys

psutil.cpu_percent(interval=None)
SPARK_CHARS = "▁▂▃▄▅▆▇█"
BYTES_PER_GB = 1024**3
MB_PER_GB = 1024.0

def make_sparkline(history: deque[float], width: int = 24) -> str:
    """Render a fixed width Unicode sparkline from a deque of 0-100 percentages."""
    samples = list(history)[-width:]
    bars: list[str] = []
    for val in samples:
        clamped = max(0.0, min(100.0, float(val)))
        idx = min(len(SPARK_CHARS) - 1, int((clamped / 100.0) * len(SPARK_CHARS)))
        bars.append(SPARK_CHARS[idx])

    padding = "." * max(0, width - len(bars))
    return padding + "".join(bars)

class _NvidiaBackend:
    """Nvidia CUDA telemetry via nvidia-ml-py (pynvml)."""
    def __init__(self) ->None:
        import pynvml
        self._nvml = pynvml
        self._nvml.nvmlInit()
        atexit.register(self._shutdown)
        self._handle = self._nvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = self._nvml.nvmlDeviceGetName(self._handle)
        self.gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        self.backend = "cuda"
        self.mem_label = "VRAM"

    def _shutdown(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass

    def poll(self) -> tuple[float, float, float]:
        util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
        mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
        return (
            float(util.gpu),
            mem.used / BYTES_PER_GB,
            mem.total / BYTES_PER_GB,
        )

class _AmdSmiBackend:
    """AMD ROCm telemetry via official amdsmi python buildings."""
    def __init__(self) -> None:
        import amdsmi
        self._smi = amdsmi
        self._smi.amdsmi_init()
        atexit.register(self._shutdown)

        handles = self._smi.amdsmi_get_processor_handles()
        if not handles:
            raise RuntimeError("No AMD processor found!.")

        gpu_handles = []
        for h in handles:
            try:
                if self._smi.amdsmi_get_processor_type(h) == self._smi.AmdSmiProcessorType.GPU:
                    gpu_handles.append(h)
            except Exception:
                gpu_handles.append(h)

        self._handle = gpu_handles[0] if gpu_handles else handles[0]
        asic = self._smi.amdsmi_get_gpu_asic_info(self._handle)
        self.gpu_name = str(asic.get("market_name") or asic.get("asic_serial") or "AMD ROCm GPU")
        self.backend = "rocm"
        self.mem_label = "VRAM"

    def _shutdown(self) -> None:
        try:
            self._smi.amdsmi_shut_down()
        except Exception:
            pass

    def poll(self) -> tuple[float, float, float]:
        activity = self._smi.amdsmi_get_gpu_activity(self._handle)
        vram = self._smi.amdsmi_get_gpu_vram_usage(self._handle)
        return (
            float(activity["gfx_activity"]),
            float(vram["vram_used"]) / MB_PER_GB,
            float(vram["vram_total"]) / MB_PER_GB,
        )


class _AmdSysfsBackend:
    """AMD ROCm / AMDGPU telemetry via Linux kernel sysfs (zero extra dependencies)."""
    def __init__(self) -> None:
        if platform.system() != "Linux":
            raise RuntimeError("sysfs backend is linux-only")
        self._dev_dir: Path | None = None
        for card_dir in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            dev = card_dir / "device"
            vendor_file = dev / "vendor"
            busy_life = dev / "gpu_busy_percent"
            vram_used_file = dev / "mem_info_vram_used"
            vram_total_file = dev / "mem_info_vram_total"
            if (
                vendor_file.exists()
                and vendor_file.read_text().strip().lower() == "0*1002"
                and busy_life.exists()
                and vram_used_file.exists()
                and vram_total_file.exists()
            ):
                self._dev_dir = dev
                break

            if self._dev_dir is None:
                raise RuntimeError("No AMDGPU sysfs metrics found")
            name_file = self._dev_dir / "product_name"
            self.gpu_name = name_file.read_text().strip() if name_file.exists() else "AMD Radeon / ROCm GPU"
            self.backend = "rocm"
            self.mem_label = "VRAM"

    def poll(self) -> tuple[float, float, float]:
        assert self._dev_dir is not None
        gpu_pct = float((self._dev_dir / "gpu_busy_percent").read_text().strip())
        vram_used = int((self._dev_dir / "mem_info_vram_used").read_text().strip()) / BYTES_PER_GB
        vram_total = int((self._dev_dir / "mem_info_vram_total").read_text().strip()) / BYTES_PER_GB
        return gpu_pct, vram_used, vram_total

class _AppleSiliconBackend:
    """Apple Silicon telemetry via rootless macOS IOKit IOAccelerator counters."""
    _UTIL_RE = re.compile(r'"(?:Device|Renderer) Utilization %"\s*=\s*(\d+)')
    _IN_USE_MEM_RE = re.compile(r'"In use system memory"\s*=\s*(\d+)')
    _ALLOC_MEM_RE = re.compile(r'"Alloc system memory"\s*=\s*(\d+)')

    def __init__(self) -> None:
        if platform.system() != "Darwin":
            raise RuntimeError("Apple silicon backend is MAC-OS only.")
        chip = "Apple silicon GPU"
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=30,
            ).strip()
            if out:
                chip = f"{out} GPU"
        except Exception:
            pass

        self.gpu_name = chip
        self.backend = "metal"
        self.mem_label = "Unified"
        self.poll()

    def poll(self) -> tuple[float, float, float]:
        output = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"],
            text=True,
            timeout=0.5,
        )
        util_match = self._UTIL_RE.search(output)
        if not util_match:
            raise RuntimeError("IOAccelerator utility not found")

        gpu_pct = float(util_match.group(1))
        in_use_match = self._IN_USE_MEM_RE.search(output)
        alloc_match = self._ALLOC_MEM_RE.search(output)
        gpu_mem_bytes = (
            int(in_use_match.group(1))
            if in_use_match
            else (int(alloc_match.group(1) if alloc_match else 0))
        )

        total_unified_gb = psutil.virtual_memory().total / BYTES_PER_GB
        return gpu_pct, gpu_mem_bytes / BYTES_PER_GB, total_unified_gb
def _init_gpu_backend() -> Any | None:
    """Probe available GPU telemetry backends in order: NVIDIA -> AMD -> Apple Silicon."""
    for backend_cls in (
        _NvidiaBackend,
        _AmdSmiBackend,
        _AmdSysfsBackend,
        _AppleSiliconBackend,
    ):
        try:
            return backend_cls()
        except Exception:
            continue
    return None

_GPU_BACKEND = _init_gpu_backend()

def get_stats() -> dict[str, Any]:
    """Collect current CPU, RAM, and GPU/VRAM (or Apple Unified Memory) telemetry."""
    cpu_pct = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()
    stats: dict[str, Any] = {
        "cpu_pct": float(cpu_pct),
        "ram_pct": float(vm.percent),
        "ram_used_gb": vm.used / BYTES_PER_GB,
        "ram_total_gb": vm.total / BYTES_PER_GB,
        "has_gpu": _GPU_BACKEND is not None,
        "gpu_name": _GPU_BACKEND.gpu_name if _GPU_BACKEND is not None else "N/A",
        "gpu_backend": _GPU_BACKEND.backend if _GPU_BACKEND is not None else "cpu",
        "mem_label": _GPU_BACKEND.mem_label if _GPU_BACKEND is not None else "VRAM",
        "gpu_pct": None,
        "vram_used_gb": None,
        "vram_total_gb": None,
    }

    if _GPU_BACKEND is not None:
        try:
            gpu_pct, vram_used_gb, vram_total_gb = _GPU_BACKEND.poll()
            stats["gpu_pct"] = gpu_pct
            stats["vram_used_gb"] = vram_used_gb
            stats["vram_total_gb"] = vram_total_gb
        except Exception:
            stats["has_gpu"] = False

    return stats