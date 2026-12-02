"""Audio metadata extraction and chunked PCM streaming via soundfile, mutagen, and ffmpeg."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf

from .config import resolve_ffmpeg_binaries
from .models import AppSettings, FileMetadata

try:
    import mutagen
except Exception:
    mutagen = None


SUPPORTED_EXTENSIONS = {
    ".wav",
    ".flac",
    ".aiff",
    ".aif",
    ".ogg",
    ".opus",
    ".mp3",
    ".m4a",
    ".aac",
    ".wma",
    ".wv",
    ".ape",
    ".dsf",
    ".dff",
    ".caf",
    ".tta",
    ".tak",
    ".mp4",
    ".mka",
}

LOSSLESS_INTEGER_CODECS = {
    "flac",
    "alac",
    "wavpack",
    "ape",
    "tta",
    "tak",
    "mlp",
    "truehd",
    "shorten",
}

UNCOMPRESSED_INT_PREFIXES = ("pcm_s", "pcm_u8")
FLOAT_PCM_PREFIXES = ("pcm_f",)

LOSSY_CODECS = {
    "mp3",
    "mp2",
    "aac",
    "vorbis",
    "opus",
    "wmav1",
    "wmav2",
    "wmapro",
    "ac3",
    "eac3",
    "dts",
    "musepack7",
    "musepack8",
}

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_SF_SUBTYPE_BITS = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}


def is_supported_audio_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def collect_audio_files(paths: List[str], recursive: bool = True) -> List[str]:
    """Expand files and directories into sorted, deduplicated audio file paths."""
    found: List[str] = []
    seen = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            if is_supported_audio_file(p):
                resolved = str(p.resolve())
                if resolved.lower() not in seen:
                    seen.add(resolved.lower())
                    found.append(resolved)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.glob("*")
            for item in sorted(iterator):
                if item.is_file() and is_supported_audio_file(item):
                    resolved = str(item.resolve())
                    if resolved.lower() not in seen:
                        seen.add(resolved.lower())
                        found.append(resolved)
    return found


def _run_ffprobe(file_path: str, ffprobe_cmd: str) -> Optional[dict]:
    if not ffprobe_cmd:
        return None
    cmd = [
        ffprobe_cmd,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        file_path,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=_CREATE_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        return None
    return None


def _extract_mutagen_tags(file_path: str) -> Tuple[Dict[str, str], str]:
    tags: Dict[str, str] = {}
    encoder = ""
    if mutagen is None:
        return tags, encoder
    try:
        audio = mutagen.File(file_path, easy=True)
        if audio and audio.tags:
            for k, v in audio.tags.items():
                val = ", ".join(str(x) for x in v) if isinstance(v, (list, tuple)) else str(v)
                tags[str(k)] = val
                if str(k).lower() in ("encoder", "encodedby", "tool", "writing_library"):
                    encoder = val
        raw = mutagen.File(file_path, easy=False)
        if raw and getattr(raw, "info", None):
            tool = getattr(raw.info, "encoder_info", "") or getattr(raw.info, "encoder_settings", "")
            if tool and not encoder:
                encoder = str(tool)
    except Exception:
        pass
    return tags, encoder


def _safe_int(val, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(float(val))
    except Exception:
        return default


def _safe_float(val, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except Exception:
        return default


def extract_metadata(file_path: str, settings: AppSettings) -> FileMetadata:
    """Inspect an audio file via ffprobe, soundfile, and mutagen."""
    p = Path(file_path)
    file_size = p.stat().st_size if p.exists() else 0
    _, ffprobe_cmd = resolve_ffmpeg_binaries(settings)

    probe = _run_ffprobe(file_path, ffprobe_cmd)
    sf_info = None
    try:
        sf_info = sf.info(file_path)
    except Exception:
        sf_info = None

    tags, mutagen_encoder = _extract_mutagen_tags(file_path)

    container_format = p.suffix.lstrip(".").upper()
    codec_name = ""
    codec_long_name = ""
    sample_rate = 0
    channels = 0
    channel_layout = ""
    duration = 0.0
    reported_bits = 0
    reported_kbps = 0.0
    encoder_tool = mutagen_encoder

    if probe:
        fmt = probe.get("format", {}) or {}
        streams = probe.get("streams", []) or []
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        fmt_name = str(fmt.get("format_name", "")).split(",")[0].upper()
        if fmt_name:
            container_format = fmt_name

        fmt_tags = fmt.get("tags", {}) or {}
        for k, v in fmt_tags.items():
            kl = str(k).lower()
            if kl not in tags:
                tags[kl] = str(v)
            if kl in ("encoder", "encoded_by", "tool", "writing_library") and not encoder_tool:
                encoder_tool = str(v)

        if audio_stream:
            codec_name = str(audio_stream.get("codec_name", "")).lower()
            codec_long_name = str(audio_stream.get("codec_long_name", ""))
            sample_rate = _safe_int(audio_stream.get("sample_rate"), 0)
            channels = _safe_int(audio_stream.get("channels"), 0)
            channel_layout = str(audio_stream.get("channel_layout", ""))
            duration = _safe_float(audio_stream.get("duration"), 0.0)
            if duration <= 0.0:
                duration = _safe_float(fmt.get("duration"), 0.0)

            reported_bits = _safe_int(audio_stream.get("bits_per_raw_sample"), 0)
            if reported_bits <= 0:
                reported_bits = _safe_int(audio_stream.get("bits_per_sample"), 0)

            stream_bps = _safe_float(audio_stream.get("bit_rate"), 0.0)
            fmt_bps = _safe_float(fmt.get("bit_rate"), 0.0)
            if stream_bps > 0:
                reported_kbps = stream_bps / 1000.0
            elif fmt_bps > 0:
                reported_kbps = fmt_bps / 1000.0

            s_tags = audio_stream.get("tags", {}) or {}
            if not encoder_tool:
                for k, v in s_tags.items():
                    if str(k).lower() in ("encoder", "encoded_by", "tool"):
                        encoder_tool = str(v)
                        break

    if sf_info is not None:
        if sample_rate <= 0:
            sample_rate = int(sf_info.samplerate)
        if channels <= 0:
            channels = int(sf_info.channels)
        if duration <= 0.0 and sf_info.samplerate > 0:
            duration = float(sf_info.frames) / float(sf_info.samplerate)
        if not codec_name:
            fmt_sf = (sf_info.format or "").lower()
            sub_sf = (sf_info.subtype or "").lower()
            if fmt_sf == "flac":
                codec_name = "flac"
            elif fmt_sf == "ogg" and "opus" in sub_sf:
                codec_name = "opus"
            elif fmt_sf == "ogg":
                codec_name = "vorbis"
            elif "pcm" in sub_sf or sub_sf in ("float", "double"):
                codec_name = f"pcm_{sub_sf}"
            else:
                codec_name = sub_sf or fmt_sf
        if reported_bits <= 0:
            reported_bits = _SF_SUBTYPE_BITS.get(sf_info.subtype or "", 0)

    is_dsd = codec_name.startswith("dsd_") or p.suffix.lower() in (".dsf", ".dff")
    is_float_pcm = codec_name.startswith(FLOAT_PCM_PREFIXES) or (
        sf_info is not None and (sf_info.subtype or "") in ("FLOAT", "DOUBLE")
    )
    is_uncompressed_pcm = codec_name.startswith(UNCOMPRESSED_INT_PREFIXES) or is_float_pcm

    if is_dsd:
        is_lossless = True
        has_exact_int_pcm = False
        if reported_bits <= 0:
            reported_bits = 1
    elif is_float_pcm:
        is_lossless = True
        has_exact_int_pcm = False
        if reported_bits <= 0:
            reported_bits = 32
    elif codec_name.startswith(UNCOMPRESSED_INT_PREFIXES) or codec_name in LOSSLESS_INTEGER_CODECS:
        is_lossless = True
        has_exact_int_pcm = True
        if reported_bits <= 0:
            reported_bits = 16
    elif codec_name in LOSSY_CODECS or p.suffix.lower() in (".mp3", ".aac", ".ogg", ".opus", ".wma"):
        is_lossless = False
        has_exact_int_pcm = False
        if reported_bits <= 0:
            reported_bits = 16
    else:
        # Fallback guess for unknown container
        is_lossless = p.suffix.lower() in (".wav", ".flac", ".aiff", ".aif", ".wv", ".ape", ".tak", ".tta")
        has_exact_int_pcm = is_lossless
        if reported_bits <= 0:
            reported_bits = 16

    if sample_rate <= 0:
        sample_rate = 44100
    if channels <= 0:
        channels = 2

    if not channel_layout:
        channel_layout = "mono" if channels == 1 else ("stereo" if channels == 2 else f"{channels}ch")

    if reported_kbps <= 0.0 and duration > 0.0 and file_size > 0:
        reported_kbps = (file_size * 8.0) / duration / 1000.0

    nominal_pcm_kbps = (sample_rate * max(1, reported_bits) * channels) / 1000.0
    if is_dsd:
        analysis_sr = 176400 if sample_rate > 384000 else max(sample_rate, 88200)
    else:
        analysis_sr = sample_rate

    return FileMetadata(
        file_path=str(p),
        file_name=p.name,
        file_size_bytes=file_size,
        container_format=container_format,
        codec_name=codec_name or "unknown",
        codec_long_name=codec_long_name or codec_name or "Unknown",
        is_lossless_codec=is_lossless,
        is_uncompressed_pcm=is_uncompressed_pcm,
        is_float_pcm=is_float_pcm,
        is_dsd=is_dsd,
        has_exact_int_pcm=has_exact_int_pcm,
        duration_sec=duration,
        sample_rate_hz=sample_rate,
        analysis_sample_rate_hz=analysis_sr,
        channels=channels,
        channel_layout=channel_layout,
        reported_bit_depth=reported_bits,
        reported_kbps=reported_kbps,
        nominal_pcm_kbps=nominal_pcm_kbps,
        encoder_tool=encoder_tool,
        tags=tags,
    )


def _can_stream_with_soundfile(metadata: FileMetadata) -> bool:
    if metadata.is_dsd:
        return False
    ext = Path(metadata.file_path).suffix.lower()
    if ext not in (".wav", ".flac", ".aiff", ".aif", ".ogg", ".opus", ".caf", ".mp3"):
        return False
    try:
        info = sf.info(metadata.file_path)
        return info.frames > 0 and info.samplerate > 0
    except Exception:
        return False


def _compute_sample_segments(
    total_duration: float, max_analyzed_sec: float, num_segments: int = 8
) -> List[Tuple[float, float]]:
    """Compute evenly spaced (start_sec, dur_sec) segments across a long file."""
    if total_duration <= max_analyzed_sec or total_duration <= 0:
        return [(0.0, total_duration)]
    seg_dur = max_analyzed_sec / float(num_segments)
    span = total_duration - seg_dur
    segments: List[Tuple[float, float]] = []
    for i in range(num_segments):
        start = (span * i) / max(1, num_segments - 1)
        segments.append((start, seg_dur))
    return segments


def iter_pcm_chunks(
    metadata: FileMetadata,
    settings: AppSettings,
    chunk_frames: int = 524288,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Iterator[Tuple[Optional[np.ndarray], np.ndarray]], bool]:
    """
    Return (chunk_iterator, used_fast_sampling).

    Each yielded tuple is (int32_msb_chunk_or_None, float64_chunk) of shape (N, channels).
    """
    use_fast = (
        settings.fast_mode_for_long_files
        and metadata.duration_sec > settings.full_analysis_max_sec
    )
    use_sf = _can_stream_with_soundfile(metadata)

    def _generator() -> Iterator[Tuple[Optional[np.ndarray], np.ndarray]]:
        if use_sf:
            with sf.SoundFile(metadata.file_path, mode="r") as f:
                sr = f.samplerate
                total_frames = f.frames
                if use_fast:
                    segments = _compute_sample_segments(
                        metadata.duration_sec, settings.full_analysis_max_sec
                    )
                else:
                    segments = [(0.0, float(total_frames) / max(1, sr))]

                for start_sec, dur_sec in segments:
                    start_frame = min(total_frames, max(0, int(start_sec * sr)))
                    remaining = (
                        total_frames - start_frame
                        if not use_fast
                        else min(total_frames - start_frame, max(1, int(dur_sec * sr)))
                    )
                    f.seek(start_frame)
                    while remaining > 0:
                        if cancel_check and cancel_check():
                            return
                        to_read = min(chunk_frames, remaining)
                        if metadata.has_exact_int_pcm and not metadata.is_float_pcm:
                            int_chunk = f.read(to_read, dtype="int32", always_2d=True)
                            if len(int_chunk) == 0:
                                break
                            flt_chunk = int_chunk.astype(np.float64) / 2147483648.0
                            yield int_chunk, flt_chunk
                            remaining -= len(int_chunk)
                        else:
                            flt_chunk = f.read(to_read, dtype="float64", always_2d=True)
                            if len(flt_chunk) == 0:
                                break
                            yield None, flt_chunk
                            remaining -= len(flt_chunk)
        else:
            ffmpeg_cmd, _ = resolve_ffmpeg_binaries(settings)
            if not ffmpeg_cmd:
                raise RuntimeError(
                    "ffmpeg が見つかりません。設定画面から ffmpeg のパスを指定するか PATH に追加してください。"
                )

            if use_fast:
                segments = _compute_sample_segments(
                    metadata.duration_sec, settings.full_analysis_max_sec
                )
            else:
                segments = [(0.0, 0.0)]

            bytes_per_frame = metadata.channels * 4
            read_bytes = chunk_frames * bytes_per_frame

            for start_sec, dur_sec in segments:
                if cancel_check and cancel_check():
                    return
                cmd = [ffmpeg_cmd, "-v", "error", "-threads", "0"]
                if use_fast and start_sec > 0.0:
                    cmd.extend(["-ss", f"{start_sec:.3f}"])
                cmd.extend(["-i", metadata.file_path])
                if use_fast and dur_sec > 0.0:
                    cmd.extend(["-t", f"{dur_sec:.3f}"])
                cmd.extend(["-vn", "-sn", "-dn"])
                if metadata.analysis_sample_rate_hz != metadata.sample_rate_hz:
                    cmd.extend(["-ar", str(metadata.analysis_sample_rate_hz)])
                cmd.extend(["-f", "s32le", "-acodec", "pcm_s32le", "pipe:1"])

                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    creationflags=_CREATE_NO_WINDOW,
                )
                leftover = b""
                try:
                    assert proc.stdout is not None
                    while True:
                        if cancel_check and cancel_check():
                            proc.kill()
                            return
                        raw = proc.stdout.read(read_bytes)
                        if not raw:
                            break
                        buf = leftover + raw
                        usable = (len(buf) // bytes_per_frame) * bytes_per_frame
                        leftover = buf[usable:]
                        if usable == 0:
                            continue
                        arr = np.frombuffer(buf[:usable], dtype="<i4").reshape(
                            -1, metadata.channels
                        )
                        flt = arr.astype(np.float64) / 2147483648.0
                        int_chunk = arr if metadata.has_exact_int_pcm else None
                        yield int_chunk, flt
                finally:
                    if proc.stdout:
                        proc.stdout.close()
                    stderr_out = b""
                    if proc.stderr:
                        stderr_out = proc.stderr.read()
                        proc.stderr.close()
                    ret = proc.wait()
                    if ret != 0 and not (cancel_check and cancel_check()):
                        msg = stderr_out.decode("utf-8", errors="replace").strip()
                        if msg:
                            raise RuntimeError(f"ffmpeg デコードエラー: {msg}")

    return _generator(), use_fast
