"""Single-pass streaming analysis pipeline."""

from __future__ import annotations

import time
from typing import Callable, Optional

from ..audio_io import extract_metadata, iter_pcm_chunks
from ..hardware import compute_execution_plan
from ..models import AnalysisReport, AppSettings
from .bitdepth import BitDepthAccumulator
from .bitrate import estimate_bitrate
from .diagnosis import diagnose
from .dynamics import DynamicsAndStereoAccumulator
from .forensics import AdvancedForensicsAccumulator
from .spectrum import SpectrumAccumulator


def analyze_file(
    file_path: str,
    settings: AppSettings,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    fft_workers: Optional[int] = None,
    use_cuda: Optional[bool] = None,
) -> AnalysisReport:
    """Run full forensic analysis on one audio file and return an AnalysisReport."""
    t0 = time.perf_counter()
    metadata = extract_metadata(file_path, settings)

    if fft_workers is None or use_cuda is None:
        _, _, auto_fft_w, auto_cuda = compute_execution_plan(1, settings)
        if fft_workers is None:
            fft_workers = auto_fft_w
        if use_cuda is None:
            use_cuda = auto_cuda

    sr = metadata.analysis_sample_rate_hz
    spec_acc = SpectrumAccumulator(
        sample_rate_hz=sr,
        settings=settings,
        fft_workers=fft_workers,
        use_cuda=use_cuda,
    )
    bit_acc = BitDepthAccumulator(
        reported_bits=metadata.reported_bit_depth,
        has_exact_int_pcm=metadata.has_exact_int_pcm,
        sample_rate_hz=sr,
    )
    dyn_acc = DynamicsAndStereoAccumulator(sample_rate_hz=sr, channels=metadata.channels)
    fore_acc = AdvancedForensicsAccumulator(
        sample_rate_hz=sr,
        channels=metadata.channels,
        fft_workers=fft_workers,
    )

    chunk_iter, used_fast = iter_pcm_chunks(
        metadata=metadata,
        settings=settings,
        cancel_check=cancel_check,
    )

    expected_sec = (
        min(metadata.duration_sec, settings.full_analysis_max_sec)
        if used_fast
        else metadata.duration_sec
    )
    expected_frames = max(1.0, expected_sec * float(sr))
    frames_seen = 0

    for int_chunk, float_chunk in chunk_iter:
        if cancel_check and cancel_check():
            raise InterruptedError("解析がキャンセルされました")
        spec_acc.update(float_chunk)
        bit_acc.update(int_chunk, float_chunk)
        dyn_acc.update(float_chunk)
        fore_acc.update(float_chunk)

        frames_seen += len(float_chunk)
        if progress_cb and expected_frames > 0:
            progress_cb(min(0.95, frames_seen / expected_frames))

    if cancel_check and cancel_check():
        raise InterruptedError("解析がキャンセルされました")

    spectrum = spec_acc.finalize(reported_sr_hz=metadata.sample_rate_hz)
    subband_stereo = spec_acc.get_subband_stereo_metrics()
    dynamics, stereo = dyn_acc.finalize(subband_stereo=subband_stereo)
    quiet_spec = fore_acc.get_quiet_spectrum_for_nfft(spectrum.freqs_hz)

    # Preliminary bitdepth pass (lossy status finalized right after)
    prelim_bitdepth = bit_acc.finalize(
        spectral_floor_db=spectrum.high_freq_floor_db,
        cutoff_hz=spectrum.cutoff_hz,
        is_lossy_source=not metadata.is_lossless_codec,
        freqs_hz=spectrum.freqs_hz,
        quiet_spec_db=quiet_spec,
    )
    forensics = fore_acc.finalize(
        metadata=metadata,
        spectrum=spectrum,
        stereo=stereo,
        bitdepth=prelim_bitdepth,
        dynamics=dynamics,
    )
    bitrate = estimate_bitrate(
        metadata=metadata,
        spectrum=spectrum,
        bitdepth=prelim_bitdepth,
        is_dual_mono=stereo.is_dual_mono,
        forensics=forensics,
        hf_stereo_collapse_db=stereo.hf_stereo_collapse_db,
    )

    if bitrate.is_lossy_source and metadata.is_lossless_codec:
        bitdepth = bit_acc.finalize(
            spectral_floor_db=spectrum.high_freq_floor_db,
            cutoff_hz=spectrum.cutoff_hz,
            is_lossy_source=True,
            freqs_hz=spectrum.freqs_hz,
            quiet_spec_db=quiet_spec,
        )
    else:
        bitdepth = prelim_bitdepth

    diagnosis = diagnose(
        metadata=metadata,
        spectrum=spectrum,
        bitdepth=bitdepth,
        bitrate=bitrate,
        dynamics=dynamics,
        stereo=stereo,
        settings=settings,
        forensics=forensics,
    )

    if progress_cb:
        progress_cb(1.0)

    elapsed = time.perf_counter() - t0
    analyzed_dur = frames_seen / float(sr) if sr > 0 else 0.0

    return AnalysisReport(
        metadata=metadata,
        spectrum=spectrum,
        bitdepth=bitdepth,
        bitrate=bitrate,
        dynamics=dynamics,
        stereo=stereo,
        diagnosis=diagnosis,
        analyzed_duration_sec=analyzed_dur,
        analysis_time_sec=elapsed,
        used_fast_sampling=used_fast,
        forensics=forensics,
    )
