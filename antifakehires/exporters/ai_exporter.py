"""AI-optimized structured JSON, JSONL, and Markdown context exporter for AntiFakeHiRes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..models import AnalysisReport, AppSettings, SpectrumMetrics, Verdict

AI_DETAIL_LEVELS = ("compact", "flagged_only", "full")

_FLAGGED_VERDICTS = (
    Verdict.FAKE_HIRES,
    Verdict.FAKE_SPEC,
    Verdict.LOSSY_TRANSCODE,
    Verdict.SUSPICIOUS,
)

_METRIC_GLOSSARY: Dict[str, str] = {
    "fake_score_0_to_100": "Composite likelihood (0-100) that the track is upsampled, zero-padded, or transcoded; >=60 indicates FAKE_HIRES/LOSSY_TRANSCODE, 30-59 SUSPICIOUS.",
    "hires_score_0_to_10000": "Strict 10,000-point Hi-Res quality & authenticity score across 6 pillars (SSS>=9500, SS>=8500, S>=7500, A>=6500, B>=5200, C>=3500, D>=2000, F<2000).",
    "cutoff_hz": "Detected highest sustained spectral boundary (Hz) above the high-frequency noise floor.",
    "effective_sr_hz": "Nearest standard sample rate corresponding to cutoff_hz (e.g., 44100 Hz if cutoff <= 22.3 kHz).",
    "brickwall_slope_db_per_khz": "Steepest spectral roll-off slope above 10 kHz; >=15 dB/kHz indicates a sharp digital lowpass filter.",
    "ultrasonic_temporal_corr": "Pearson correlation (-1..1) over time between 10-20 kHz and 22.5-44 kHz energy; >0.25 suggests real musical harmonics rather than static noise.",
    "mirror_aliasing_score": "Spectral symmetry score (0..1) around 22.05/24 kHz; >=0.55 indicates mirror imaging from naive upsampling.",
    "estimated_effective_bits": "Forensically verified bit depth combining MSB-aligned active bits, quantization-grid occupancy inversion, and noise floor.",
    "bit_deviation_bits": "estimated_effective_bits minus reported_bit_depth (negative means lower actual precision than header claims).",
    "dynamic_enob_bits": "Effective Number of Bits derived from (Peak - NoiseFloor - 1.76) / 6.02.",
    "kbps_deviation_pct": "(estimated_kbps - reported_kbps) / reported_kbps * 100 (negative indicates wasted/padded or transcoded bitrate).",
    "lossy_transcode_prob_pct": "Estimated probability (0-100%) that a lossless container originated from a lossy codec (MP3/AAC/etc.).",
    "true_peak_dbtp": "4x oversampled inter-sample true peak in dBTP.",
    "approx_lufs": "Approximate ITU-R BS.1770 K-weighted integrated loudness in LUFS.",
    "dr_score_db": "TT-DR style dynamic range (difference between peak and loudest 20% 3-second RMS blocks).",
    "lra_lu": "EBU Tech 3342 Loudness Range (P95 - P10 of gated 3s blocks in LU).",
    "swiss_cheese_score": "0-100 intensity of psychoacoustic subband time-frequency zeroing in 12-20.5 kHz.",
    "exciter_score": "0-100 likelihood of artificial ultrasonic harmonic synthesis / spectral seam.",
    "hf_stereo_collapse_db": "Excess Mid-Side ratio in 12-18 kHz vs 1-6 kHz (high positive indicates joint/intensity stereo lossy coding).",
    "cutoff_stability_hz": "Std deviation of effective cutoff across temporal segments; high values indicate spliced/partial upsampling.",
}

_COMPACT_GLOSSARY: Dict[str, str] = {
    "score/hs": "score=0-100 fake risk (>=60 FAKE); hs=strict 0-10000 HiRes Score (grade SSS..F)",
    "cutoff_hz/eff_sr": "Detected HF cutoff & nearest matching sample rate",
    "slope_db_khz": "Steepest rolloff >10kHz (>=15 indicates brickwall LPF)",
    "us_corr/alias": "Ultrasonic time corr (>0.25 real) / mirror aliasing (>=0.55 fake)",
    "bit.est/dev/zpad": "Verified effective bits, deviation vs header, zero-padded LSBs",
    "kbps.dev_pct/lossy_prob": "Effective bitrate deviation% & lossy-transcode probability%",
    "dyn.tp/lufs/lra/dr": "TruePeak(dBTP), K-weighted LUFS, LoudnessRange(LU), TT-DR(dB)",
    "forensics": "Codec fingerprint, Swiss-Cheese, exciter seam, HF collapse & segment variance",
}

_LANDMARK_FREQS_HZ = [
    60, 125, 250, 500, 1000, 2000, 4000, 8000, 12000, 14000, 16000, 18000,
    19500, 20500, 21500, 22050, 24000, 28000, 32000, 40000, 48000, 64000, 80000, 92000,
]

_COMPACT_LANDMARK_FREQS_HZ = [
    1000, 4000, 8000, 12000, 16000, 18000, 20000, 22050, 24000, 32000, 44000, 64000, 88000,
]


@dataclass
class AiExportResult:
    """Metadata and file list produced by export_for_ai_bundle."""

    files: List[Path]
    detail_level: str
    format_ext: str
    total_chars: int
    estimated_tokens: int
    total_tracks: int
    included_tracks: int
    was_split: bool


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count for mixed ASCII and Japanese/UTF-8 text."""
    if not text:
        return 0
    ascii_count = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_count = len(text) - ascii_count
    return max(1, round(ascii_count * 0.28 + non_ascii_count * 0.85))


def _clean_float(val: Any, digits: int = 3, default: float = 0.0) -> float:
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return round(f, digits)
    except Exception:
        return default


def _is_flagged(report: AnalysisReport) -> bool:
    return report.diagnosis.verdict in _FLAGGED_VERDICTS


def _sample_spectral_profile(spec: SpectrumMetrics) -> List[Dict[str, float]]:
    if len(spec.freqs_hz) == 0:
        return []
    nyq = float(spec.nyquist_hz)
    targets = [float(f) for f in _LANDMARK_FREQS_HZ if f <= nyq * 0.98]
    if nyq > 2000.0 and (not targets or targets[-1] < nyq * 0.90):
        targets.append(round(nyq * 0.95, 1))

    avg_vals = np.interp(targets, spec.freqs_hz, spec.avg_db)
    p95_vals = np.interp(targets, spec.freqs_hz, spec.p95_db)
    peak_vals = np.interp(targets, spec.freqs_hz, spec.peak_db)

    profile: List[Dict[str, float]] = []
    for f, a, p95, pk in zip(targets, avg_vals, p95_vals, peak_vals):
        profile.append(
            {
                "freq_hz": round(float(f), 1),
                "avg_db": _clean_float(a, 2),
                "p95_db": _clean_float(p95, 2),
                "peak_db": _clean_float(pk, 2),
            }
        )
    return profile


def _sample_compact_p95_khz(spec: SpectrumMetrics) -> List[List[float]]:
    if len(spec.freqs_hz) == 0:
        return []
    nyq = float(spec.nyquist_hz)
    targets = [float(f) for f in _COMPACT_LANDMARK_FREQS_HZ if f <= nyq * 0.98]
    if nyq > 2000.0 and (not targets or targets[-1] < nyq * 0.90):
        targets.append(round(nyq * 0.95, 1))
    if not targets:
        return []
    p95_vals = np.interp(targets, spec.freqs_hz, spec.p95_db)
    return [[round(f / 1000.0, 2), _clean_float(p95, 1)] for f, p95 in zip(targets, p95_vals)]


def _build_batch_summary(
    reports: List[AnalysisReport],
    included_count: int,
) -> Dict[str, Any]:
    verdict_counts: Dict[str, int] = {v.value: 0 for v in Verdict}
    flagged_files: List[str] = []
    for r in reports:
        verdict_counts[r.diagnosis.verdict.value] = (
            verdict_counts.get(r.diagnosis.verdict.value, 0) + 1
        )
        if _is_flagged(r):
            flagged_files.append(r.metadata.file_name)

    n = len(reports)
    avg_score = _clean_float(sum(r.diagnosis.fake_score for r in reports) / n, 1) if n else 0.0
    max_score = max((r.diagnosis.fake_score for r in reports), default=0)
    avg_hs = _clean_float(sum(r.diagnosis.hires_score for r in reports) / n, 1) if n else 0.0
    max_hs = max((r.diagnosis.hires_score for r in reports), default=0)
    worst_kbps_track = (
        min(reports, key=lambda r: r.bitrate.kbps_deviation_pct).metadata.file_name
        if reports
        else None
    )
    worst_bit_track = (
        min(reports, key=lambda r: r.bitdepth.bit_deviation).metadata.file_name
        if reports
        else None
    )
    return {
        "total_tracks": n,
        "included_tracks": included_count,
        "omitted_clean_tracks": max(0, n - included_count),
        "verdict_counts": verdict_counts,
        "flagged_files": flagged_files,
        "avg_fake_score": avg_score,
        "max_fake_score": int(max_score),
        "avg_hires_score": avg_hs,
        "max_hires_score": int(max_hs),
        "worst_kbps_deviation_track": worst_kbps_track,
        "worst_bit_deviation_track": worst_bit_track,
    }


def _build_compact_batch_summary(
    reports: List[AnalysisReport],
    included_count: int,
) -> Dict[str, Any]:
    verdict_counts: Dict[str, int] = {}
    flagged_files: List[str] = []
    for r in reports:
        key = r.diagnosis.verdict.value
        verdict_counts[key] = verdict_counts.get(key, 0) + 1
        if _is_flagged(r):
            flagged_files.append(r.metadata.file_name)

    n = len(reports)
    avg_score = _clean_float(sum(r.diagnosis.fake_score for r in reports) / n, 1) if n else 0.0
    max_score = max((r.diagnosis.fake_score for r in reports), default=0)
    avg_hs = _clean_float(sum(r.diagnosis.hires_score for r in reports) / n, 1) if n else 0.0
    max_hs = max((r.diagnosis.hires_score for r in reports), default=0)
    summary: Dict[str, Any] = {
        "total_tracks": n,
        "included_tracks": included_count,
        "flagged_count": len(flagged_files),
        "verdict_counts": verdict_counts,
        "avg_score": avg_score,
        "max_score": int(max_score),
        "avg_hires_score": avg_hs,
        "max_hires_score": int(max_hs),
        "flagged_files": flagged_files,
    }
    if n > included_count:
        summary["omitted_clean_tracks"] = n - included_count
    if n > 0:
        summary["worst_kbps_track"] = min(
            reports, key=lambda r: r.bitrate.kbps_deviation_pct
        ).metadata.file_name
        summary["worst_bit_track"] = min(
            reports, key=lambda r: r.bitdepth.bit_deviation
        ).metadata.file_name
    return summary


def _build_full_track_dict(r: AnalysisReport) -> Dict[str, Any]:
    m = r.metadata
    s = r.spectrum
    b = r.bitdepth
    br = r.bitrate
    d = r.dynamics
    st = r.stereo
    dg = r.diagnosis
    fore = r.forensics

    dead_bits = []
    if b.has_exact_int_pcm and b.reported_bits > 0 and b.active_bits < b.reported_bits:
        dead_bits = list(range(b.active_bits + 1, b.reported_bits + 1))

    return {
        "file_info": {
            "file_name": m.file_name,
            "file_path": m.file_path,
            "container_format": m.container_format,
            "codec_name": m.codec_name,
            "codec_long_name": m.codec_long_name,
            "duration_sec": _clean_float(m.duration_sec, 3),
            "analyzed_duration_sec": _clean_float(r.analyzed_duration_sec, 3),
            "used_fast_sampling": bool(r.used_fast_sampling),
            "file_size_bytes": int(m.file_size_bytes),
            "sample_rate_hz": int(m.sample_rate_hz),
            "reported_bit_depth_bits": int(m.reported_bit_depth),
            "channels": int(m.channels),
            "channel_layout": m.channel_layout,
            "reported_kbps": _clean_float(m.reported_kbps, 2),
            "nominal_pcm_kbps": _clean_float(m.nominal_pcm_kbps, 2),
            "encoder_tool": m.encoder_tool,
            "tags": m.tags,
        },
        "diagnosis": {
            "verdict_code": dg.verdict.value,
            "verdict_ja": dg.verdict.label_ja,
            "fake_score_0_to_100": int(dg.fake_score),
            "hires_score_0_to_10000": int(dg.hires_score),
            "hires_grade": dg.hires_grade,
            "hires_score_breakdown": dict(dg.hires_score_breakdown),
            "confidence": dg.confidence,
            "claims_hires": bool(dg.claims_hires),
            "summary": dg.summary,
            "key_anomalies": [
                f.title for f in dg.findings if f.severity in ("ALERT", "WARN")
            ],
            "flags": {
                "is_fake_or_transcode": _is_flagged(r) and dg.verdict != Verdict.SUSPICIOUS,
                "is_zero_padded": b.zero_padded_lsb_count > 0,
                "is_scaled_quantized": bool(b.scaled_quantization_detected),
                "is_dithered_16bit_suspected": bool(b.dithered_16bit_suspected),
                "is_lossy_source": bool(br.is_lossy_source),
                "is_dual_mono": bool(st.is_dual_mono),
                "is_clipped": d.clipped_runs >= 5 or d.clipped_ratio_pct >= 0.05,
                "is_silent": bool(d.is_silent),
            },
            "findings": [
                {
                    "severity": f.severity,
                    "category": f.category,
                    "title": f.title,
                    "detail": f.detail,
                }
                for f in dg.findings
            ],
        },
        "spectrum": {
            "fft_size": int(s.fft_size),
            "nyquist_hz": _clean_float(s.nyquist_hz, 1),
            "audible_ref_db": _clean_float(s.audible_ref_db, 2),
            "high_freq_floor_db": _clean_float(s.high_freq_floor_db, 2),
            "cutoff_hz": _clean_float(s.cutoff_hz, 1),
            "effective_sr_hz": int(s.effective_sr_hz),
            "sr_deviation_pct": _clean_float(s.sr_deviation_pct, 2),
            "brickwall_slope_db_per_khz": _clean_float(s.brickwall_slope_db_per_khz, 2),
            "has_sharp_brickwall": bool(s.has_sharp_brickwall),
            "ultrasonic_energy_dbfs": _clean_float(s.ultrasonic_energy_dbfs, 2),
            "ultrasonic_p95_dbfs": _clean_float(s.ultrasonic_p95_dbfs, 2),
            "ultrasonic_snr_db": _clean_float(s.ultrasonic_snr_db, 2),
            "ultrasonic_temporal_corr": _clean_float(s.ultrasonic_temporal_corr, 3),
            "mirror_aliasing_score": _clean_float(s.mirror_aliasing_score, 3),
            "ultrasonic_noise_shaping_slope_db_per_oct": _clean_float(
                s.ultrasonic_noise_shaping_slope_db_per_oct, 2
            ),
            "spectral_hole_ratio": _clean_float(s.spectral_hole_ratio, 4),
            "sfb21_drop_db": _clean_float(s.sfb21_drop_db, 2),
            "band_energy_dbfs": {
                k: _clean_float(v, 2) for k, v in s.band_energy_dbfs.items()
            },
            "spectral_profile_sampled": _sample_spectral_profile(s),
        },
        "bitdepth": {
            "reported_bits": int(b.reported_bits),
            "has_exact_int_pcm": bool(b.has_exact_int_pcm),
            "active_bits": int(b.active_bits),
            "zero_padded_lsb_count": int(b.zero_padded_lsb_count),
            "dead_bit_positions_1based": dead_bits,
            "grid_bits_fs": _clean_float(b.grid_bits_fs, 2)
            if b.grid_bits_fs is not None
            else None,
            "grid_bits_rel": _clean_float(b.grid_bits_rel, 2)
            if b.grid_bits_rel is not None
            else None,
            "scaled_quantization_detected": bool(b.scaled_quantization_detected),
            "dithered_16bit_suspected": bool(b.dithered_16bit_suspected),
            "noise_floor_dbfs": _clean_float(b.noise_floor_dbfs, 2),
            "dynamic_enob_bits": _clean_float(b.dynamic_enob, 2),
            "estimated_effective_bits": _clean_float(b.estimated_effective_bits, 2),
            "bit_deviation_bits": _clean_float(b.bit_deviation, 2),
            "bit_deviation_pct": _clean_float(b.bit_deviation_pct, 2),
            "mode_step_bits": _clean_float(b.mode_step_bits, 2)
            if b.mode_step_bits is not None
            else None,
            "dither_type": b.dither_type,
            "summary": b.bit_depth_summary,
        },
        "bitrate": {
            "reported_kbps": _clean_float(br.reported_kbps, 2),
            "nominal_pcm_kbps": _clean_float(br.nominal_pcm_kbps, 2),
            "effective_pcm_kbps": _clean_float(br.effective_pcm_kbps, 2),
            "estimated_kbps": _clean_float(br.estimated_kbps, 2),
            "kbps_deviation_kbps": _clean_float(br.kbps_deviation, 2),
            "kbps_deviation_pct": _clean_float(br.kbps_deviation_pct, 2),
            "is_lossy_source": bool(br.is_lossy_source),
            "lossy_transcode_prob_pct": _clean_float(br.lossy_transcode_prob, 1),
            "estimated_lossy_tier_kbps": _clean_float(br.estimated_lossy_tier_kbps, 1)
            if br.estimated_lossy_tier_kbps is not None
            else None,
            "basis": br.bitrate_basis,
        },
        "dynamics_and_stereo": {
            "sample_peak_dbfs": _clean_float(d.sample_peak_dbfs, 2),
            "true_peak_dbtp": _clean_float(d.true_peak_dbtp, 2),
            "integrated_rms_dbfs": _clean_float(d.integrated_rms_dbfs, 2),
            "approx_lufs": _clean_float(d.approx_lufs, 2),
            "crest_factor_db": _clean_float(d.crest_factor_db, 2),
            "dr_score_db": _clean_float(d.dr_score_db, 2),
            "clipped_samples": int(d.clipped_samples),
            "clipped_runs": int(d.clipped_runs),
            "clipped_ratio_pct": _clean_float(d.clipped_ratio_pct, 4),
            "dc_offset_pct": [_clean_float(x, 4) for x in d.dc_offset_pct],
            "stereo_correlation": _clean_float(st.correlation, 4),
            "mid_rms_dbfs": _clean_float(st.mid_rms_dbfs, 2),
            "side_rms_dbfs": _clean_float(st.side_rms_dbfs, 2),
            "mid_side_diff_db": _clean_float(st.mid_side_diff_db, 2),
            "lr_balance_db": _clean_float(st.lr_balance_db, 2),
            "stereo_width": _clean_float(st.stereo_width, 3),
            "is_dual_mono": bool(st.is_dual_mono),
            "momentary_max_lufs": _clean_float(d.momentary_max_lufs, 2),
            "short_term_max_lufs": _clean_float(d.short_term_max_lufs, 2),
            "lra_lu": _clean_float(d.lra_lu, 2),
            "isp_overshoot_db": _clean_float(d.isp_overshoot_db, 2),
            "low_corr": _clean_float(st.low_corr, 4),
            "mid_corr": _clean_float(st.mid_corr, 4),
            "high_corr": _clean_float(st.high_corr, 4),
            "hf_stereo_collapse_db": _clean_float(st.hf_stereo_collapse_db, 2),
        },
        "advanced_forensics": {
            "suspected_codec": fore.suspected_codec,
            "lossy_fingerprint_score": _clean_float(fore.lossy_fingerprint_score, 1),
            "swiss_cheese_score": _clean_float(fore.swiss_cheese_score, 1),
            "passband_edge_hz": _clean_float(fore.passband_edge_hz, 1),
            "stopband_start_hz": _clean_float(fore.stopband_start_hz, 1),
            "transition_width_hz": _clean_float(fore.transition_width_hz, 1),
            "seam_discontinuity_db": _clean_float(fore.seam_discontinuity_db, 2),
            "audible_spectral_flatness": _clean_float(fore.audible_spectral_flatness, 4),
            "ultrasonic_spectral_flatness": _clean_float(fore.ultrasonic_spectral_flatness, 4),
            "ultrasonic_flatness_jump": _clean_float(fore.ultrasonic_flatness_jump, 4),
            "exciter_score": _clean_float(fore.exciter_score, 1),
            "exciter_suspected": bool(fore.exciter_suspected),
            "spectral_centroid_hz": _clean_float(fore.spectral_centroid_hz, 1),
            "spectral_rolloff_85_hz": _clean_float(fore.spectral_rolloff_85_hz, 1),
            "spectral_rolloff_95_hz": _clean_float(fore.spectral_rolloff_95_hz, 1),
            "transient_pre_ring_ratio": _clean_float(fore.transient_pre_ring_ratio, 3),
            "cutoff_stability_hz": _clean_float(fore.cutoff_stability_hz, 1),
            "ultrasonic_active_ratio_pct": _clean_float(fore.ultrasonic_active_ratio_pct, 1),
            "temporal_inconsistency_detected": bool(fore.temporal_inconsistency_detected),
            "opus_20k_cliff_db": _clean_float(fore.opus_20k_cliff_db, 2),
            "cd44_22k_cliff_db": _clean_float(fore.cd44_22k_cliff_db, 2),
            "resampled_44k_to_48k_detected": bool(fore.resampled_44k_to_48k_detected),
            "is_soft_acoustic_profile": bool(fore.is_soft_acoustic_profile),
            "temporal_segments": [
                {
                    "time_sec": _clean_float(t_s, 2),
                    "cutoff_hz": _clean_float(c_hz, 1),
                    "ultrasonic_db": _clean_float(u_db, 2),
                    "rms_db": _clean_float(r_db, 2),
                }
                for t_s, c_hz, u_db, r_db in zip(
                    fore.segment_times_sec,
                    fore.segment_cutoffs_hz,
                    fore.segment_ultrasonic_db,
                    fore.segment_rms_db,
                )
            ],
        },
    }


def _build_compact_track_dict(
    r: AnalysisReport,
    *,
    include_p95_profile: bool,
) -> Dict[str, Any]:
    m = r.metadata
    s = r.spectrum
    b = r.bitdepth
    br = r.bitrate
    d = r.dynamics
    st = r.stereo
    dg = r.diagnosis
    fore = r.forensics

    flagged = _is_flagged(r)

    file_dict: Dict[str, Any] = {
        "name": m.file_name,
        "fmt": m.container_format,
        "codec": m.codec_name,
        "dur_s": _clean_float(m.duration_sec, 2),
        "sr": int(m.sample_rate_hz),
        "bit": int(m.reported_bit_depth),
        "ch": int(m.channels),
        "kbps": _clean_float(m.reported_kbps, 1),
    }
    if m.encoder_tool:
        file_dict["enc"] = m.encoder_tool
    if r.used_fast_sampling:
        file_dict["fast"] = True

    flag_map = {
        "is_fake_or_transcode": dg.verdict in (Verdict.FAKE_HIRES, Verdict.FAKE_SPEC, Verdict.LOSSY_TRANSCODE),
        "is_zero_padded": b.zero_padded_lsb_count > 0,
        "is_scaled_quantized": bool(b.scaled_quantization_detected),
        "is_dithered_16bit": bool(b.dithered_16bit_suspected),
        "is_lossy_source": bool(br.is_lossy_source),
        "is_dual_mono": bool(st.is_dual_mono),
        "is_clipped": d.clipped_runs >= 5 or d.clipped_ratio_pct >= 0.05,
        "is_silent": bool(d.is_silent),
    }
    active_flags = [k for k, v in flag_map.items() if v]
    issues = [
        f"[{f.severity}] {f.title}: {f.detail}"
        for f in dg.findings
        if f.severity in ("ALERT", "WARN")
    ]
    brk = dg.hires_score_breakdown
    diag_dict: Dict[str, Any] = {
        "verdict": dg.verdict.value,
        "verdict_ja": dg.verdict.label_ja,
        "score": int(dg.fake_score),
        "hs": int(dg.hires_score),
        "grade": dg.hires_grade,
        "hs_brk": {
            "bw": int(brk.get("bandwidth_ultrasonic", 0)),
            "bit": int(brk.get("bitdepth_precision", 0)),
            "dyn": int(brk.get("dynamics_mastering", 0)),
            "kbps": int(brk.get("bitrate_efficiency", 0)),
            "sp": int(brk.get("spatial_phase", 0)),
            "integ": int(brk.get("forensic_integrity", 0)),
        },
        "conf": dg.confidence,
        "hires": bool(dg.claims_hires),
        "flags": active_flags,
    }
    if issues:
        diag_dict["issues"] = issues

    spec_dict: Dict[str, Any] = {
        "cutoff_hz": _clean_float(s.cutoff_hz, 0),
        "eff_sr": int(s.effective_sr_hz),
        "sr_dev_pct": _clean_float(s.sr_deviation_pct, 1),
        "slope_db_khz": _clean_float(s.brickwall_slope_db_per_khz, 1),
        "us_snr_db": _clean_float(s.ultrasonic_snr_db, 1),
        "us_corr": _clean_float(s.ultrasonic_temporal_corr, 3),
        "alias": _clean_float(s.mirror_aliasing_score, 3),
        "sfb21_db": _clean_float(s.sfb21_drop_db, 2),
        "hole_ratio": _clean_float(s.spectral_hole_ratio, 3),
    }
    if s.has_sharp_brickwall:
        spec_dict["sharp_bw"] = True
    us_shaping = _clean_float(s.ultrasonic_noise_shaping_slope_db_per_oct, 2)
    if us_shaping != 0.0:
        spec_dict["us_shaping"] = us_shaping
    if include_p95_profile:
        pts = _sample_compact_p95_khz(s)
        if pts:
            spec_dict["p95_khz_db"] = pts

    dead_bits: List[int] = []
    if b.has_exact_int_pcm and b.reported_bits > 0 and b.active_bits < b.reported_bits:
        dead_bits = list(range(b.active_bits + 1, b.reported_bits + 1))

    bit_dict: Dict[str, Any] = {
        "rep": int(b.reported_bits),
        "active": int(b.active_bits),
        "zpad": int(b.zero_padded_lsb_count),
        "enob": _clean_float(b.dynamic_enob, 2),
        "est": _clean_float(b.estimated_effective_bits, 2),
        "dev": _clean_float(b.bit_deviation, 2),
        "dev_pct": _clean_float(b.bit_deviation_pct, 1),
        "noise_db": _clean_float(b.noise_floor_dbfs, 1),
    }
    if dead_bits:
        bit_dict["dead_bits"] = dead_bits
    if b.dither_type and b.dither_type != "None":
        bit_dict["dither"] = b.dither_type
    if b.mode_step_bits is not None:
        bit_dict["mode_step"] = _clean_float(b.mode_step_bits, 2)
    if b.scaled_quantization_detected:
        bit_dict["scaled_q"] = True
    if b.dithered_16bit_suspected:
        bit_dict["dither16"] = True

    kbps_dict: Dict[str, Any] = {
        "rep": _clean_float(br.reported_kbps, 1),
        "est": _clean_float(br.estimated_kbps, 1),
        "dev_kbps": _clean_float(br.kbps_deviation, 1),
        "dev_pct": _clean_float(br.kbps_deviation_pct, 1),
        "lossy_prob": _clean_float(br.lossy_transcode_prob, 1),
    }
    if br.estimated_lossy_tier_kbps is not None:
        kbps_dict["lossy_tier"] = _clean_float(br.estimated_lossy_tier_kbps, 1)

    dyn_dict: Dict[str, Any] = {
        "peak": _clean_float(d.sample_peak_dbfs, 2),
        "tp": _clean_float(d.true_peak_dbtp, 2),
        "isp": _clean_float(d.isp_overshoot_db, 2),
        "lufs": _clean_float(d.approx_lufs, 2),
        "lra": _clean_float(d.lra_lu, 2),
        "dr": _clean_float(d.dr_score_db, 2),
        "corr": _clean_float(st.correlation, 3),
        "hf_collapse_db": _clean_float(st.hf_stereo_collapse_db, 2),
    }
    if st.is_dual_mono:
        dyn_dict["dual_mono"] = True
    clip_pct = _clean_float(d.clipped_ratio_pct, 4)
    if clip_pct > 0.0:
        dyn_dict["clipped_pct"] = clip_pct
    if d.is_silent:
        dyn_dict["silent"] = True

    fore_dict: Dict[str, Any] = {}
    if fore.suspected_codec and fore.suspected_codec != "None (Lossless)":
        fore_dict["codec"] = fore.suspected_codec
    fp_score = _clean_float(fore.lossy_fingerprint_score, 1)
    if fp_score > 0.0:
        fore_dict["fp_score"] = fp_score
    sc_score = _clean_float(fore.swiss_cheese_score, 1)
    if sc_score > 0.0:
        fore_dict["swiss_cheese"] = sc_score
    trans_hz = _clean_float(fore.transition_width_hz, 0)
    if trans_hz > 0.0:
        fore_dict["trans_hz"] = trans_hz
    seam_db = _clean_float(fore.seam_discontinuity_db, 2)
    if seam_db != 0.0:
        fore_dict["seam_db"] = seam_db
    ex_score = _clean_float(fore.exciter_score, 1)
    if ex_score > 0.0:
        fore_dict["exciter"] = ex_score
    if fore.exciter_suspected:
        fore_dict["exciter_suspected"] = True
    pre_ring = _clean_float(fore.transient_pre_ring_ratio, 3)
    if pre_ring > 0.0:
        fore_dict["pre_ring"] = pre_ring
    cut_std = _clean_float(fore.cutoff_stability_hz, 0)
    if cut_std > 0.0:
        fore_dict["cut_std_hz"] = cut_std
    us_active = _clean_float(fore.ultrasonic_active_ratio_pct, 1)
    if us_active > 0.0:
        fore_dict["us_active_pct"] = us_active
    if fore.resampled_44k_to_48k_detected:
        fore_dict["resampled_44k_to_48k"] = True
    if fore.is_soft_acoustic_profile:
        fore_dict["soft_acoustic"] = True
    if fore.temporal_inconsistency_detected:
        fore_dict["temporal_inconsistent"] = True
        fore_dict["segs"] = [
            [_clean_float(t_s, 1), _clean_float(c_hz / 1000.0, 2), _clean_float(u_db, 1)]
            for t_s, c_hz, u_db in zip(
                fore.segment_times_sec,
                fore.segment_cutoffs_hz,
                fore.segment_ultrasonic_db,
            )
        ]

    # Mark flagged boolean explicitly for downstream parsers if helpful, keep clean
    entry: Dict[str, Any] = {
        "file": file_dict,
        "diag": diag_dict,
        "spec": spec_dict,
        "bit": bit_dict,
        "kbps": kbps_dict,
        "dyn": dyn_dict,
        "forensics": fore_dict,
    }
    if flagged:
        entry["diag"]["is_flagged"] = True
    return entry


def _build_ai_payload(
    reports: List[AnalysisReport],
    settings: Optional[AppSettings] = None,
    *,
    detail_level: str = "full",
) -> Dict[str, Any]:
    """Build an in-memory structured payload (legacy helper and full-schema builder)."""
    cfg = settings or AppSettings()
    selected = (
        [r for r in reports if _is_flagged(r)] if detail_level == "flagged_only" else list(reports)
    )
    if detail_level == "full":
        tracks = [_build_full_track_dict(r) for r in selected]
        return {
            "schema_version": "antifakehires-ai/1.0",
            "generated_at_iso": datetime.now(timezone.utc).isoformat(),
            "analysis_context": {
                "hires_definition": cfg.hires_definition,
                "strict_fake_policy": bool(cfg.strict_fake_policy),
                "fake_threshold": cfg.fake_threshold,
                "suspicious_threshold": cfg.suspicious_threshold,
                "fft_size_default": cfg.fft_size,
                "cutoff_floor_offset_db": cfg.cutoff_floor_offset_db,
            },
            "metric_glossary": _METRIC_GLOSSARY,
            "batch_summary": _build_batch_summary(reports, len(selected)),
            "tracks": tracks,
        }

    total_n = len(reports)
    tracks = [
        _build_compact_track_dict(r, include_p95_profile=(_is_flagged(r) or total_n <= 5))
        for r in selected
    ]
    return {
        "schema_version": "antifakehires-ai/2.0",
        "detail_level": detail_level,
        "generated_at_iso": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "analysis_context": {
            "hires_def": cfg.hires_definition,
            "strict": bool(cfg.strict_fake_policy),
            "fake_th": cfg.fake_threshold,
            "susp_th": cfg.suspicious_threshold,
        },
        "metric_glossary": _COMPACT_GLOSSARY,
        "batch_summary": _build_compact_batch_summary(reports, len(selected)),
        "tracks": tracks,
    }


def _render_full_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    bs = payload["batch_summary"]
    lines.append("# AntiFakeHiRes AI Forensic Context Report")
    lines.append("")
    lines.append(f"- **Schema**: `{payload['schema_version']}`")
    lines.append(f"- **Generated (UTC)**: `{payload['generated_at_iso']}`")
    if "part_info" in payload:
        pi = payload["part_info"]
        lines.append(
            f"- **Part**: `{pi['part_index']}/{pi['total_parts']}` "
            f"(Tracks `{pi['track_range'][0]}..{pi['track_range'][1]}` of `{pi['total_tracks_in_batch']}`)"
        )
    lines.append(
        f"- **Total Tracks**: `{bs['total_tracks']}` | **Avg Fake Score**: `{bs['avg_fake_score']}/100` | "
        f"**Max Fake Score**: `{bs['max_fake_score']}/100` | **Avg HiRes Score**: `{bs['avg_hires_score']}/10000` (Max `{bs['max_hires_score']}`)"
    )
    lines.append(
        f"- **Flagged Files**: `{', '.join(bs['flagged_files']) if bs['flagged_files'] else 'None'}`"
    )
    if "metric_glossary" in payload:
        lines.append("")
        lines.append("## Metric Interpretation Guide")
        for k, desc in payload["metric_glossary"].items():
            lines.append(f"- `{k}`: {desc}")
    lines.append("")
    lines.append("## Batch Comparison Matrix")
    lines.append("")
    lines.append(
        "| File | Verdict | HiRes Score | Fake | Reported Spec | Effective SR / Cutoff | Est. Bit (Dev) | Est. kbps (Dev%) | Flags |"
    )
    lines.append("|---|---|---:|---:|---|---|---|---|---|")
    for t in payload["tracks"]:
        fi = t["file_info"]
        dg = t["diagnosis"]
        sp = t["spectrum"]
        bd = t["bitdepth"]
        br = t["bitrate"]
        active_flags = [k for k, v in dg["flags"].items() if v]
        lines.append(
            f"| `{fi['file_name']}` | `{dg['verdict_code']}` ({dg['verdict_ja']}) | {dg['hires_score_0_to_10000']} [{dg['hires_grade']}] | {dg['fake_score_0_to_100']} | "
            f"{fi['sample_rate_hz']}Hz / {fi['reported_bit_depth_bits']}bit / {fi['channels']}ch | "
            f"{sp['effective_sr_hz']}Hz / {sp['cutoff_hz']}Hz | "
            f"{bd['estimated_effective_bits']}bit ({bd['bit_deviation_bits']:+.1f}) | "
            f"{br['estimated_kbps']}kbps ({br['kbps_deviation_pct']:+.1f}%) | "
            f"{', '.join(active_flags) if active_flags else 'clean'} |"
        )
    lines.append("")
    lines.append("## Per-Track Forensic Details")
    start_idx = payload.get("part_info", {}).get("track_range", [1])[0]
    for offset, t in enumerate(payload["tracks"]):
        idx = start_idx + offset
        fi = t["file_info"]
        dg = t["diagnosis"]
        sp = t["spectrum"]
        bd = t["bitdepth"]
        br = t["bitrate"]
        ds = t["dynamics_and_stereo"]
        lines.append("")
        lines.append(f"### {idx}. {fi['file_name']}")
        lines.append(
            f"- **Verdict**: `{dg['verdict_code']}` ({dg['verdict_ja']}), **HiRes Score**: `{dg['hires_score_0_to_10000']}/10000 [{dg['hires_grade']}]`, "
            f"**Fake Score**: `{dg['fake_score_0_to_100']}/100`, **Confidence**: `{dg['confidence']}`"
        )
        lines.append(f"- **Summary**: {dg['summary']}")
        lines.append(
            f"- **Format**: `{fi['container_format']}` / `{fi['codec_name']}`, `{fi['duration_sec']}s`, `{fi['sample_rate_hz']}Hz`, `{fi['reported_bit_depth_bits']}bit`, `{fi['channels']}ch`, `{fi['reported_kbps']} kbps`"
        )
        lines.append(
            f"- **Spectrum**: cutoff `{sp['cutoff_hz']} Hz` (eff SR `{sp['effective_sr_hz']} Hz`, dev `{sp['sr_deviation_pct']:+.1f}%`), "
            f"brickwall `{sp['brickwall_slope_db_per_khz']} dB/kHz`, ultrasonic SNR `{sp['ultrasonic_snr_db']} dB`, "
            f"ultrasonic temporal corr `{sp['ultrasonic_temporal_corr']}`, mirror aliasing `{sp['mirror_aliasing_score']}`"
        )
        lines.append(
            f"- **Bit Depth**: active `{bd['active_bits']} bit` (zero-pad `{bd['zero_padded_lsb_count']} bit`), "
            f"ENOB `{bd['dynamic_enob_bits']} bit`, effective `{bd['estimated_effective_bits']} bit` (dev `{bd['bit_deviation_bits']:+.1f} bit` / `{bd['bit_deviation_pct']:+.1f}%`)"
        )
        lines.append(
            f"- **Bitrate**: reported `{br['reported_kbps']} kbps`, estimated `{br['estimated_kbps']} kbps` "
            f"(dev `{br['kbps_deviation_kbps']:+.1f} kbps` / `{br['kbps_deviation_pct']:+.1f}%`), lossy prob `{br['lossy_transcode_prob_pct']}%`"
        )
        lines.append(
            f"- **Dynamics & Stereo**: Peak `{ds['sample_peak_dbfs']} dBFS`, TruePeak `{ds['true_peak_dbtp']} dBTP` (ISP `+{ds['isp_overshoot_db']} dB`), "
            f"RMS `{ds['integrated_rms_dbfs']} dBFS`, LUFS `{ds['approx_lufs']}` (LRA `{ds['lra_lu']} LU`), DR `{ds['dr_score_db']} dB`, "
            f"L/R corr `{ds['stereo_correlation']}`, HF collapse `{ds['hf_stereo_collapse_db']} dB`, dual_mono `{ds['is_dual_mono']}`"
        )
        af = t.get("advanced_forensics", {})
        if af:
            lines.append(
                f"- **Advanced Forensics**: codec `{af.get('suspected_codec')}` (fp `{af.get('lossy_fingerprint_score')}`), "
                f"Swiss-Cheese `{af.get('swiss_cheese_score')}`, dither `{bd.get('dither_type')}`, "
                f"transition `{af.get('transition_width_hz')} Hz`, exciter `{af.get('exciter_score')}` (seam `{af.get('seam_discontinuity_db')} dB`), "
                f"temporal stability `{af.get('cutoff_stability_hz')} Hz` (inconsistent `{af.get('temporal_inconsistency_detected')}`)"
            )
        if dg["findings"]:
            lines.append("- **Findings**:")
            for f in dg["findings"]:
                lines.append(f"  - `[{f['severity']}]` **{f['category']} - {f['title']}**: {f['detail']}")
        if sp["spectral_profile_sampled"]:
            pts = ", ".join(
                f"{p['freq_hz']:.0f}Hz:{p['p95_db']:.1f}dB" for p in sp["spectral_profile_sampled"]
            )
            lines.append(f"- **Sampled P95 Spectrum**: {pts}")

    return "\n".join(lines) + "\n"


def _render_compact_markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    bs = payload["batch_summary"]
    detail_level = payload.get("detail_level", "compact")
    part_info = payload.get("part_info")

    title = "# AntiFakeHiRes AI Forensic Report"
    if part_info:
        r0, r1 = part_info["track_range"]
        title += f" (Part {part_info['part_index']}/{part_info['total_parts']}: Tracks {r0}-{r1}/{part_info['total_tracks_in_batch']})"
    lines.append(title)

    vc_str = ", ".join(f"{k}:{v}" for k, v in bs["verdict_counts"].items())
    lines.append(
        f"- Mode: `{detail_level}` | Batch Total: `{bs['total_tracks']}` "
        f"(Flagged: `{bs['flagged_count']}`, Included: `{bs['included_tracks']}`) | "
        f"HiRes Avg/Max: `{bs['avg_hires_score']}/{bs['max_hires_score']}` | "
        f"Fake Avg/Max: `{bs['avg_score']}/{bs['max_score']}` | Verdicts: `{vc_str}`"
    )
    flagged_str = ", ".join(bs["flagged_files"]) if bs["flagged_files"] else "None"
    lines.append(f"- Flagged: `{flagged_str}`")

    if "metric_glossary" in payload:
        glossary_items = "; ".join(f"`{k}`={v}" for k, v in payload["metric_glossary"].items())
        lines.append(f"- Glossary: {glossary_items}")

    tracks = payload["tracks"]
    if not tracks:
        lines.append("")
        lines.append(f"_All {bs['total_tracks']} tracks passed inspection with no fake or suspicious flags._")
        return "\n".join(lines) + "\n"

    lines.append("")
    lines.append("## Summary Matrix")
    lines.append("| File | Verdict | HiRes Score | Fake | Spec | Cutoff / EffSR | Est.Bit (Dev) | Est.kbps (Dev%) | Flags |")
    lines.append("|---|---|---:|---:|---|---|---|---|---|")
    for t in tracks:
        fi = t["file"]
        dg = t["diag"]
        sp = t["spec"]
        bd = t["bit"]
        br = t["kbps"]
        flags_txt = ",".join(dg["flags"]) if dg["flags"] else "clean"
        lines.append(
            f"| `{fi['name']}` | `{dg['verdict']}` | {dg['hs']}[{dg['grade']}] | {dg['score']} | "
            f"{fi['sr']}Hz/{fi['bit']}b/{fi['ch']}ch | "
            f"{sp['cutoff_hz']:.0f}Hz/{sp['eff_sr']}Hz | "
            f"{bd['est']:.1f}b({bd['dev']:+.1f}) | "
            f"{br['est']:.0f}({br['dev_pct']:+.1f}%) | {flags_txt} |"
        )

    total_batch = bs["total_tracks"]
    detail_tracks: List[Tuple[int, Dict[str, Any]]] = []
    omitted_clean_in_part = 0
    start_idx = part_info["track_range"][0] if part_info else 1

    for offset, t in enumerate(tracks):
        idx = start_idx + offset
        if total_batch <= 5 or t["diag"].get("is_flagged"):
            detail_tracks.append((idx, t))
        else:
            omitted_clean_in_part += 1

    if detail_tracks:
        lines.append("")
        lines.append("## Forensic Details (Flagged / Key Tracks)")
        for idx, t in detail_tracks:
            fi = t["file"]
            dg = t["diag"]
            sp = t["spec"]
            bd = t["bit"]
            br = t["kbps"]
            ds = t["dyn"]
            af = t.get("forensics", {})
            lines.append("")
            lines.append(
                f"### {idx}. {fi['name']} — `{dg['verdict']}` ({dg['verdict_ja']}, HiRes {dg['hs']}/10000 [{dg['grade']}], Fake {dg['score']}/100, {dg['conf']})"
            )
            lines.append(
                f"- Spec: `{fi['fmt']}/{fi['codec']}` {fi['dur_s']}s {fi['sr']}Hz/{fi['bit']}b/{fi['ch']}ch {fi['kbps']}kbps | "
                f"Cutoff `{sp['cutoff_hz']:.0f}Hz` (eff `{sp['eff_sr']}Hz`, {sp['sr_dev_pct']:+.1f}%), "
                f"Slope `{sp['slope_db_khz']}dB/kHz`, US_SNR `{sp['us_snr_db']}dB`, US_Corr `{sp['us_corr']}`, "
                f"Alias `{sp['alias']}`, SFB21 `{sp['sfb21_db']}dB`"
            )
            lines.append(
                f"- Bit/kbps: Bit eff `{bd['est']}b` (active {bd['active']}, zpad {bd['zpad']}, ENOB {bd['enob']}, dev {bd['dev']:+.1f}b) | "
                f"kbps eff `{br['est']}` ({br['dev_pct']:+.1f}%), lossy_prob `{br['lossy_prob']}%`"
            )
            lines.append(
                f"- Dyn/Stereo: Peak `{ds['peak']}dBFS`, TP `{ds['tp']}dBTP` (ISP +{ds['isp']}), "
                f"LUFS `{ds['lufs']}` (LRA `{ds['lra']}LU`), DR `{ds['dr']}dB`, corr `{ds['corr']}`, HF_collapse `{ds['hf_collapse_db']}dB`"
            )
            if af:
                af_parts = [f"{k}={v}" for k, v in af.items() if k != "segs"]
                if "segs" in af:
                    af_parts.append(f"segs={len(af['segs'])}")
                if af_parts:
                    lines.append(f"- Forensics: {', '.join(af_parts)}")
            if dg.get("issues"):
                lines.append(f"- Issues: {' | '.join(dg['issues'])}")
            if sp.get("p95_khz_db"):
                pts = ", ".join(f"{k:g}k:{v}" for k, v in sp["p95_khz_db"])
                lines.append(f"- Sampled P95 Spectrum (kHz:dB): {pts}")

    if omitted_clean_in_part > 0:
        lines.append("")
        lines.append(
            f"_({omitted_clean_in_part} clean tracks in this part omitted from detailed blocks; see Summary Matrix above.)_"
        )

    return "\n".join(lines) + "\n"


def _render_ai_markdown(payload: Dict[str, Any]) -> str:
    if payload.get("schema_version") == "antifakehires-ai/1.0":
        return _render_full_markdown(payload)
    return _render_compact_markdown(payload)


def _format_part_text(
    *,
    format_ext: str,
    detail_level: str,
    reports: List[AnalysisReport],
    track_items: List[Dict[str, Any]],
    start_idx: int,
    end_idx: int,
    cfg: AppSettings,
    generated_iso: str,
    part_index: Optional[int],
    total_parts: Optional[int],
    include_glossary: bool,
) -> str:
    slice_items = track_items[start_idx:end_idx]
    is_full = detail_level == "full"

    if is_full:
        payload: Dict[str, Any] = {
            "schema_version": "antifakehires-ai/1.0",
            "generated_at_iso": generated_iso,
            "analysis_context": {
                "hires_definition": cfg.hires_definition,
                "strict_fake_policy": bool(cfg.strict_fake_policy),
                "fake_threshold": cfg.fake_threshold,
                "suspicious_threshold": cfg.suspicious_threshold,
                "fft_size_default": cfg.fft_size,
                "cutoff_floor_offset_db": cfg.cutoff_floor_offset_db,
            },
            "batch_summary": _build_batch_summary(reports, len(track_items)),
        }
        if include_glossary:
            payload["metric_glossary"] = _METRIC_GLOSSARY
    else:
        payload = {
            "schema_version": "antifakehires-ai/2.0",
            "detail_level": detail_level,
            "generated_at_iso": generated_iso,
            "analysis_context": {
                "hires_def": cfg.hires_definition,
                "strict": bool(cfg.strict_fake_policy),
                "fake_th": cfg.fake_threshold,
                "susp_th": cfg.suspicious_threshold,
            },
            "batch_summary": _build_compact_batch_summary(reports, len(track_items)),
        }
        if include_glossary:
            payload["metric_glossary"] = _COMPACT_GLOSSARY

    if part_index is not None and total_parts is not None and total_parts > 1:
        payload["part_info"] = {
            "part_index": part_index,
            "total_parts": total_parts,
            "track_range": [start_idx + 1, end_idx],
            "total_tracks_in_batch": len(track_items),
        }

    if format_ext == ".jsonl":
        meta_obj = {"type": "batch_meta", **payload}
        lines = [json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)]
        for item in slice_items:
            row_obj = {"type": "track", **item}
            lines.append(
                json.dumps(row_obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            )
        return "\n".join(lines) + "\n"

    payload["tracks"] = slice_items
    if format_ext == ".md":
        return _render_ai_markdown(payload)

    if is_full:
        return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def render_ai_export_chunks(
    reports: List[AnalysisReport],
    format_ext: str,
    settings: Optional[AppSettings] = None,
    *,
    detail_level: Optional[str] = None,
    max_chars_per_file: Optional[int] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Render AI export text chunks without touching disk.

    Automatically packs tracks into multiple parts when `max_chars_per_file > 0`
    and the single-file output exceeds the budget.
    """
    cfg = settings or AppSettings()
    fmt = format_ext.lower()
    if fmt not in (".json", ".md", ".jsonl"):
        fmt = ".json"

    level = detail_level if detail_level in AI_DETAIL_LEVELS else cfg.ai_export_detail_level
    if level not in AI_DETAIL_LEVELS:
        level = "compact"

    max_chars = cfg.ai_max_chars_per_file if max_chars_per_file is None else int(max_chars_per_file)
    if max_chars < 0:
        max_chars = 0

    selected = [r for r in reports if _is_flagged(r)] if level == "flagged_only" else list(reports)
    total_n = len(reports)
    if level == "full":
        track_items = [_build_full_track_dict(r) for r in selected]
        generated_iso = datetime.now(timezone.utc).isoformat()
    else:
        track_items = [
            _build_compact_track_dict(r, include_p95_profile=(_is_flagged(r) or total_n <= 5))
            for r in selected
        ]
        generated_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    single_text = _format_part_text(
        format_ext=fmt,
        detail_level=level,
        reports=reports,
        track_items=track_items,
        start_idx=0,
        end_idx=len(track_items),
        cfg=cfg,
        generated_iso=generated_iso,
        part_index=None,
        total_parts=None,
        include_glossary=True,
    )

    if max_chars == 0 or len(single_text) <= max_chars or len(track_items) <= 1:
        meta = {
            "detail_level": level,
            "format_ext": fmt,
            "total_tracks": total_n,
            "included_tracks": len(track_items),
            "was_split": False,
        }
        return [single_text], meta

    # Greedy chunk packing with exponential probe + binary search per chunk
    def _fits(start_idx: int, end_idx: int, part_idx: int) -> bool:
        candidate = _format_part_text(
            format_ext=fmt,
            detail_level=level,
            reports=reports,
            track_items=track_items,
            start_idx=start_idx,
            end_idx=end_idx,
            cfg=cfg,
            generated_iso=generated_iso,
            part_index=part_idx,
            total_parts=999,
            include_glossary=(part_idx == 1),
        )
        return len(candidate) <= max_chars

    slices: List[Tuple[int, int]] = []
    pos = 0
    n_items = len(track_items)
    part_idx = 1

    while pos < n_items:
        # At least 1 track per part even if a single verbose track exceeds budget
        if not _fits(pos, pos + 1, part_idx):
            slices.append((pos, pos + 1))
            pos += 1
            part_idx += 1
            continue

        # Exponentially find an upper bound that does NOT fit
        lo = pos + 1
        step = 1
        hi = min(n_items, pos + step)
        while hi < n_items and _fits(pos, hi, part_idx):
            lo = hi
            step *= 2
            hi = min(n_items, pos + step)
        if hi == n_items and _fits(pos, n_items, part_idx):
            slices.append((pos, n_items))
            break

        # Binary search in (lo, hi)
        best = lo
        left = lo + 1
        right = hi - 1 if not _fits(pos, hi, part_idx) else hi
        while left <= right:
            mid = (left + right) // 2
            if _fits(pos, mid, part_idx):
                best = mid
                left = mid + 1
            else:
                right = mid - 1
        slices.append((pos, best))
        pos = best
        part_idx += 1

    total_parts = len(slices)
    chunks: List[str] = []
    for idx, (s_i, e_i) in enumerate(slices, start=1):
        chunks.append(
            _format_part_text(
                format_ext=fmt,
                detail_level=level,
                reports=reports,
                track_items=track_items,
                start_idx=s_i,
                end_idx=e_i,
                cfg=cfg,
                generated_iso=generated_iso,
                part_index=idx,
                total_parts=total_parts,
                include_glossary=(idx == 1),
            )
        )

    meta = {
        "detail_level": level,
        "format_ext": fmt,
        "total_tracks": total_n,
        "included_tracks": len(track_items),
        "was_split": total_parts > 1,
    }
    return chunks, meta


def preview_ai_export(
    reports: List[AnalysisReport],
    format_ext: str = ".md",
    settings: Optional[AppSettings] = None,
    *,
    detail_level: Optional[str] = None,
    max_chars_per_file: Optional[int] = None,
) -> Tuple[List[str], int, int]:
    """Return `(chunks, total_chars, estimated_tokens)` for live GUI preview & clipboard copy."""
    chunks, _ = render_ai_export_chunks(
        reports,
        format_ext,
        settings=settings,
        detail_level=detail_level,
        max_chars_per_file=max_chars_per_file,
    )
    total_chars = sum(len(c) for c in chunks)
    total_tokens = sum(estimate_tokens(c) for c in chunks)
    return chunks, total_chars, total_tokens


def export_for_ai_bundle(
    reports: List[AnalysisReport],
    output_path: str | Path,
    settings: Optional[AppSettings] = None,
    *,
    detail_level: Optional[str] = None,
    max_chars_per_file: Optional[int] = None,
) -> AiExportResult:
    """
    Export analysis reports in an AI/LLM-optimized format, splitting across multiple files
    automatically if the rendered output exceeds `max_chars_per_file`.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fmt = target.suffix.lower()
    if fmt not in (".json", ".md", ".jsonl"):
        fmt = ".json"

    chunks, meta = render_ai_export_chunks(
        reports,
        fmt,
        settings=settings,
        detail_level=detail_level,
        max_chars_per_file=max_chars_per_file,
    )

    written_files: List[Path] = []
    if len(chunks) == 1:
        target.write_text(chunks[0], encoding="utf-8")
        written_files.append(target)
    else:
        n_parts = len(chunks)
        for i, chunk_text in enumerate(chunks, start=1):
            part_path = target.with_name(f"{target.stem}_part{i}_of_{n_parts}{target.suffix}")
            part_path.write_text(chunk_text, encoding="utf-8")
            written_files.append(part_path)

    total_chars = sum(len(c) for c in chunks)
    total_tokens = sum(estimate_tokens(c) for c in chunks)
    return AiExportResult(
        files=written_files,
        detail_level=str(meta["detail_level"]),
        format_ext=str(meta["format_ext"]),
        total_chars=total_chars,
        estimated_tokens=total_tokens,
        total_tracks=int(meta["total_tracks"]),
        included_tracks=int(meta["included_tracks"]),
        was_split=len(chunks) > 1,
    )


def export_for_ai(
    reports: List[AnalysisReport],
    output_path: str | Path,
    settings: Optional[AppSettings] = None,
    *,
    detail_level: Optional[str] = None,
    max_chars_per_file: Optional[int] = None,
) -> Path:
    """
    Backward-compatible single-Path wrapper around `export_for_ai_bundle`.

    Supports `.json`, `.md`, and `.jsonl` with configurable `detail_level`
    (`"compact"`, `"flagged_only"`, `"full"`) and automatic splitting.
    """
    res = export_for_ai_bundle(
        reports,
        output_path,
        settings=settings,
        detail_level=detail_level,
        max_chars_per_file=max_chars_per_file,
    )
    return res.files[0]
