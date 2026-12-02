"""Full-spec PC hardware detection and execution auto-tuning."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

from .models import AppSettings

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


@dataclass(frozen=True)
class HardwareProfile:
    """Detected CPU, memory, GPU, and DSP acceleration capabilities."""

    cpu_name: str
    physical_cores: int
    logical_cores: int
    cpu_max_mhz: float
    total_ram_gb: float
    available_ram_gb: float
    gpu_name: str
    gpu_vram_mb: int
    has_cuda_torch: bool
    has_numba: bool
    has_pocketfft: bool

    @property
    def recommended_batch_workers(self) -> int:
        # Leave headroom for OS/GUI while utilizing physical + SMT cores & RAM
        ram_cap = max(2, int(self.total_ram_gb * 0.75))
        core_target = max(self.physical_cores, int(self.logical_cores * 0.75))
        return max(2, min(self.logical_cores, core_target, ram_cap))

    @property
    def summary_line(self) -> str:
        gpu_txt = (
            f"{self.gpu_name} ({self.gpu_vram_mb} MB)"
            if self.gpu_name
            else "GPU: なし/内蔵"
        )
        cuda_txt = "CUDA有効" if self.has_cuda_torch else "CPU Multi-Core PocketFFT"
        return (
            f"CPU: {self.cpu_name} ({self.physical_cores}C/{self.logical_cores}T) | "
            f"RAM: {self.total_ram_gb:.1f} GB | {gpu_txt} | {cuda_txt}"
        )


def _read_cpu_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if name and str(name).strip():
                return " ".join(str(name).strip().split())
        except Exception:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def _detect_nvidia_gpu() -> Tuple[str, int]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return "", 0
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0] if parts else ""
            vram = int(float(parts[1])) if len(parts) > 1 and parts[1].isdigit() else 0
            return name, vram
    except Exception:
        pass
    return "", 0


@lru_cache(maxsize=1)
def detect_hardware_profile() -> HardwareProfile:
    """Probe CPU, RAM, GPU, and numerical acceleration backends (cached)."""
    logical = max(1, os.cpu_count() or 4)
    physical = max(1, logical // 2)
    cpu_mhz = 0.0
    total_ram_gb = 8.0
    avail_ram_gb = 4.0

    try:
        import psutil

        p_cnt = psutil.cpu_count(logical=False)
        if p_cnt:
            physical = int(p_cnt)
        freq = psutil.cpu_freq()
        if freq and freq.max:
            cpu_mhz = float(freq.max)
        elif freq and freq.current:
            cpu_mhz = float(freq.current)
        vm = psutil.virtual_memory()
        total_ram_gb = float(vm.total) / (1024.0 ** 3)
        avail_ram_gb = float(vm.available) / (1024.0 ** 3)
    except Exception:
        pass

    gpu_name, gpu_vram = _detect_nvidia_gpu()
    has_cuda = False
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        if has_cuda and not gpu_name:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        has_cuda = False

    has_numba = False
    try:
        import numba  # noqa: F401

        has_numba = True
    except Exception:
        pass

    has_pocketfft = False
    try:
        import scipy.fft  # noqa: F401

        has_pocketfft = True
    except Exception:
        pass

    return HardwareProfile(
        cpu_name=_read_cpu_name(),
        physical_cores=physical,
        logical_cores=logical,
        cpu_max_mhz=cpu_mhz,
        total_ram_gb=total_ram_gb,
        available_ram_gb=avail_ram_gb,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram,
        has_cuda_torch=has_cuda,
        has_numba=has_numba,
        has_pocketfft=has_pocketfft,
    )


def compute_execution_plan(
    num_files: int,
    settings: AppSettings,
    hw: HardwareProfile | None = None,
) -> Tuple[bool, int, int, bool]:
    """
    Compute (use_multiprocess, worker_count, fft_workers_per_worker, use_cuda_fft)
    from file count, user settings, and detected hardware.
    """
    profile = hw or detect_hardware_profile()
    use_cuda = bool(settings.use_gpu_acceleration and profile.has_cuda_torch)

    if num_files <= 1:
        fft_w = min(profile.logical_cores, 8) if settings.auto_hardware_tuning else max(1, min(4, profile.logical_cores))
        return False, 1, fft_w, use_cuda

    if settings.auto_hardware_tuning:
        workers = min(num_files, profile.recommended_batch_workers)
    else:
        workers = min(num_files, max(1, int(settings.worker_threads)))

    use_mp = bool(settings.use_multiprocess and workers >= 2)
    fft_w = max(1, profile.logical_cores // max(1, workers))
    return use_mp, max(1, workers), fft_w, use_cuda
