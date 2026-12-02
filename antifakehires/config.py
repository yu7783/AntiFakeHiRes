"""Configuration persistence and external tool discovery."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Tuple

from .models import AppSettings


APP_NAME = "AntiFakeHiRes"


def get_config_dir() -> Path:
    """Return a writable configuration directory for settings.json."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        cfg_dir = Path(appdata) / APP_NAME
    else:
        cfg_dir = Path.home() / f".{APP_NAME.lower()}"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir


def get_settings_path() -> Path:
    return get_config_dir() / "settings.json"


def resolve_ffmpeg_binaries(settings: AppSettings | None = None) -> Tuple[str, str]:
    """Find ffmpeg and ffprobe executables using settings overrides or PATH."""
    ffmpeg_cmd = ""
    ffprobe_cmd = ""
    if settings:
        if settings.ffmpeg_path and Path(settings.ffmpeg_path).is_file():
            ffmpeg_cmd = settings.ffmpeg_path
        if settings.ffprobe_path and Path(settings.ffprobe_path).is_file():
            ffprobe_cmd = settings.ffprobe_path

    if not ffmpeg_cmd:
        ffmpeg_cmd = shutil.which("ffmpeg") or ""
    if not ffprobe_cmd:
        ffprobe_cmd = shutil.which("ffprobe") or ""

    # If ffmpeg was given custom path, try sibling ffprobe
    if ffmpeg_cmd and not ffprobe_cmd:
        sibling = Path(ffmpeg_cmd).with_name(
            "ffprobe.exe" if os.name == "nt" else "ffprobe"
        )
        if sibling.is_file():
            ffprobe_cmd = str(sibling)

    return ffmpeg_cmd, ffprobe_cmd


def sanitize_settings(settings: AppSettings) -> AppSettings:
    """Clamp and validate settings values."""
    if settings.fft_size not in (2048, 4096, 8192, 16384):
        settings.fft_size = 8192
    max_workers = max(16, os.cpu_count() or 16)
    settings.worker_threads = max(1, min(max_workers, int(settings.worker_threads)))
    settings.auto_hardware_tuning = bool(settings.auto_hardware_tuning)
    settings.use_multiprocess = bool(settings.use_multiprocess)
    settings.use_gpu_acceleration = bool(settings.use_gpu_acceleration)
    settings.full_analysis_max_sec = max(30.0, min(7200.0, float(settings.full_analysis_max_sec)))
    if settings.hires_definition not in ("standard", "jas"):
        settings.hires_definition = "standard"
    settings.strict_fake_policy = bool(settings.strict_fake_policy)
    settings.suspicious_threshold = max(10, min(80, int(settings.suspicious_threshold)))
    settings.fake_threshold = max(
        settings.suspicious_threshold + 10, min(95, int(settings.fake_threshold))
    )
    settings.cutoff_floor_offset_db = max(3.0, min(30.0, float(settings.cutoff_floor_offset_db)))
    settings.default_db_floor = max(-160.0, min(-60.0, float(settings.default_db_floor)))
    if settings.default_freq_scale not in ("Linear", "Log"):
        settings.default_freq_scale = "Linear"
    if settings.default_colormap not in ("Inferno", "Magma", "Viridis", "Turbo", "Classic"):
        settings.default_colormap = "Inferno"
    if settings.ai_export_detail_level not in ("compact", "flagged_only", "full"):
        settings.ai_export_detail_level = "compact"
    try:
        max_chars = int(settings.ai_max_chars_per_file)
    except Exception:
        max_chars = 40000
    settings.ai_max_chars_per_file = 0 if max_chars <= 0 else max(4000, min(500000, max_chars))
    return settings


def load_settings(path: Path | None = None) -> AppSettings:
    """Load settings from JSON, falling back to defaults."""
    target = path or get_settings_path()
    if target.is_file():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            defaults = asdict(AppSettings())
            merged = {k: data.get(k, v) for k, v in defaults.items()}
            return sanitize_settings(AppSettings(**merged))
        except Exception:
            pass
    return sanitize_settings(AppSettings())


def save_settings(settings: AppSettings, path: Path | None = None) -> Path:
    """Persist settings to disk as JSON."""
    target = path or get_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_settings(settings)
    target.write_text(
        json.dumps(asdict(clean), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return target
