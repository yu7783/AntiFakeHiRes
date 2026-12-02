"""Strict 10,000-point HiRes Score evaluation engine across 6 forensic pillars."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..models import (
    AdvancedForensicsMetrics,
    BitDepthMetrics,
    BitrateMetrics,
    DiagnosticFinding,
    DynamicsMetrics,
    FileMetadata,
    SpectrumMetrics,
    StereoMetrics,
    Verdict,
)

HIRES_SCORE_MAX = 10000

HIRES_PILLAR_MAX: Dict[str, int] = {
    "bandwidth_ultrasonic": 3000,
    "bitdepth_precision": 2500,
    "dynamics_mastering": 1800,
    "bitrate_efficiency": 1000,
    "spatial_phase": 900,
    "forensic_integrity": 800,
}

HIRES_PILLAR_LABELS_JA: Dict[str, str] = {
    "bandwidth_ultrasonic": "帯域・超高域実在性",
    "bitdepth_precision": "ビット深度・ENOB",
    "dynamics_mastering": "ダイナミクス・マスタリング",
    "bitrate_efficiency": "情報密度・圧縮純度",
    "spatial_phase": "空間表現・位相整合",
    "forensic_integrity": "フォレンジック完全性",
}


def hires_grade_for_score(score: int) -> str:
    """Map 0..10000 HiRes Score to strict rank SSS..F."""
    s = int(score)
    if s >= 9500:
        return "SSS"
    if s >= 8500:
        return "SS"
    if s >= 7500:
        return "S"
    if s >= 6500:
        return "A"
    if s >= 5200:
        return "B"
    if s >= 3500:
        return "C"
    if s >= 2000:
        return "D"
    return "F"


def hires_grade_color(grade: str) -> str:
    return {
        "SSS": "#facc15",
        "SS": "#38bdf8",
        "S": "#22c55e",
        "A": "#84cc16",
        "B": "#60a5fa",
        "C": "#94a3b8",
        "D": "#f59e0b",
        "F": "#ef4444",
    }.get(grade, "#ef4444")


def _pw(val: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    return float(np.interp(float(val), xs, ys))


def compute_hires_score(
    metadata: FileMetadata,
    spectrum: SpectrumMetrics,
    bitdepth: BitDepthMetrics,
    bitrate: BitrateMetrics,
    dynamics: DynamicsMetrics,
    stereo: StereoMetrics,
    forensics: Optional[AdvancedForensicsMetrics],
    verdict: Verdict,
    fake_score: int,
    findings: List[DiagnosticFinding],
) -> Tuple[int, str, Dict[str, int]]:
    """
    Compute strict 0..10000 HiRes Score, rank (SSS..F), and 6-pillar breakdown.

    Designed so genuine CD (~3000-5200), genuine 24/96 (~6500-9100), and only ultra-clean
    192kHz+/DSD masters with high ENOB, wide dynamic range, and zero defects exceed 9000-9500+.
    """
    zero_breakdown = {k: 0 for k in HIRES_PILLAR_MAX}
    if dynamics.is_silent:
        return 0, "F", zero_breakdown

    fore = forensics or AdvancedForensicsMetrics()

    # 1. Bandwidth & Ultrasonic Authenticity (max 3000)
    cutoff_pts = _pw(
        spectrum.cutoff_hz,
        [0.0, 16000.0, 22000.0, 24000.0, 36000.0, 46000.0, 65000.0, 85000.0],
        [0.0, 250.0, 500.0, 620.0, 980.0, 1220.0, 1390.0, 1500.0],
    )
    if fore.is_soft_acoustic_profile:
        if metadata.sample_rate_hz > 48000 or metadata.reported_bit_depth >= 24:
            cutoff_pts = max(cutoff_pts, 650.0)
        else:
            cutoff_pts = max(cutoff_pts, 450.0)

    us_auth_pts = 0.0
    if (
        spectrum.cutoff_hz > 22500.0
        and not fore.exciter_suspected
        and spectrum.mirror_aliasing_score < 0.45
    ):
        snr_pts = _pw(
            spectrum.ultrasonic_snr_db,
            [0.0, 6.0, 12.0, 20.0, 32.0],
            [0.0, 90.0, 210.0, 350.0, 450.0],
        )
        # Flat-envelope test tones have near-zero temporal variance; stay conservative rather than giving full credit
        if spectrum.ultrasonic_temporal_corr == 0.0 and spectrum.ultrasonic_snr_db >= 18.0:
            corr_pts = 120.0
        else:
            corr_pts = _pw(
                spectrum.ultrasonic_temporal_corr,
                [0.05, 0.20, 0.40, 0.65, 0.82],
                [0.0, 110.0, 230.0, 340.0, 400.0],
            )
        if fore.temporal_inconsistency_detected:
            act_pts = 0.0
        else:
            act_pts = _pw(
                fore.ultrasonic_active_ratio_pct,
                [0.0, 20.0, 50.0, 80.0, 95.0],
                [0.0, 40.0, 130.0, 215.0, 250.0],
            )
        us_auth_pts = snr_pts + corr_pts + act_pts
        if spectrum.ultrasonic_noise_shaping_slope_db_per_oct > 6.0 and not metadata.is_dsd:
            us_auth_pts *= 0.25

    filter_pts = 400.0
    if spectrum.nyquist_hz > 0 and spectrum.cutoff_hz < 0.90 * spectrum.nyquist_hz:
        if spectrum.brickwall_slope_db_per_khz > 12.0:
            filter_pts -= min(180.0, (spectrum.brickwall_slope_db_per_khz - 12.0) * 7.5)
    if spectrum.mirror_aliasing_score > 0.20:
        filter_pts -= min(180.0, (spectrum.mirror_aliasing_score - 0.20) * 400.0)
    if fore.seam_discontinuity_db > 3.0:
        filter_pts -= min(140.0, (fore.seam_discontinuity_db - 3.0) * 12.0)
    if fore.exciter_score > 10.0:
        filter_pts -= min(180.0, (fore.exciter_score - 10.0) * 3.0)
    if spectrum.sr_deviation_pct < -5.0 and not fore.is_soft_acoustic_profile:
        filter_pts -= min(150.0, abs(spectrum.sr_deviation_pct + 5.0) * 3.0)
    filter_pts = max(0.0, filter_pts)

    bw_score = int(round(min(HIRES_PILLAR_MAX["bandwidth_ultrasonic"], cutoff_pts + us_auth_pts + filter_pts)))

    # 2. Bit Depth & Precision (max 2500)
    eff_bits = float(bitdepth.estimated_effective_bits)
    bit_eff_pts = _pw(
        eff_bits,
        [8.0, 12.0, 16.0, 20.0, 24.0, 32.0],
        [40.0, 150.0, 420.0, 700.0, 940.0, 1000.0],
    )
    # 32-bit float/PCM can exceed 24-bit tier credit only if noise floor / ENOB genuinely exceeds 20.5 bits
    if eff_bits > 24.0 and bitdepth.dynamic_enob < 20.5:
        bit_eff_pts = min(bit_eff_pts, 940.0)
    if bitdepth.zero_padded_lsb_count > 0:
        bit_eff_pts *= max(0.35, 1.0 - bitdepth.zero_padded_lsb_count * 0.08)
    if bitdepth.scaled_quantization_detected:
        bit_eff_pts *= 0.50
    if bitdepth.dithered_16bit_suspected:
        bit_eff_pts *= 0.55
    if bitdepth.sparse_lsb_detected:
        bit_eff_pts *= 0.45

    enob_pts = _pw(
        bitdepth.dynamic_enob,
        [6.0, 10.0, 14.0, 16.0, 18.0, 20.0, 22.5],
        [30.0, 150.0, 360.0, 520.0, 740.0, 940.0, 1100.0],
    )

    purity_pts = 400.0
    if bitdepth.bit_deviation < -0.5:
        purity_pts -= min(220.0, abs(bitdepth.bit_deviation + 0.5) * 40.0)
    if metadata.reported_bit_depth >= 20 and bitdepth.dithered_16bit_suspected:
        purity_pts -= 220.0
    if bitdepth.sparse_lsb_detected or (bitdepth.has_exact_int_pcm and bitdepth.lsb_mean_entropy < 0.85):
        entropy_gap = max(0.0, 0.85 - bitdepth.lsb_mean_entropy)
        purity_pts -= min(200.0, entropy_gap * 240.0)
        if bitdepth.sparse_lsb_detected:
            purity_pts -= 120.0
    if bitdepth.zero_padded_lsb_count > 0 or bitdepth.scaled_quantization_detected:
        purity_pts -= 180.0
    purity_pts = max(0.0, purity_pts)

    bit_score = int(round(min(HIRES_PILLAR_MAX["bitdepth_precision"], bit_eff_pts + enob_pts + purity_pts)))

    # 3. Dynamics & Mastering Quality (max 1800)
    dr_pts = _pw(
        dynamics.dr_score_db,
        [2.0, 4.0, 8.0, 12.0, 16.0],
        [0.0, 60.0, 280.0, 500.0, 700.0],
    )
    lra_pts = _pw(
        dynamics.lra_lu,
        [0.0, 3.0, 7.0, 12.0],
        [0.0, 90.0, 220.0, 350.0],
    )

    tp = float(dynamics.true_peak_dbtp)
    isp = max(0.0, float(dynamics.isp_overshoot_db))
    if tp <= -1.0:
        tp_pts = 450.0
    elif tp <= -0.3:
        tp_pts = _pw(tp, [-1.0, -0.3], [430.0, 330.0])
    elif tp <= 0.0:
        tp_pts = _pw(tp, [-0.3, 0.0], [330.0, 220.0])
    else:
        tp_pts = _pw(tp, [0.0, 0.5, 1.5, 3.0], [220.0, 120.0, 30.0, 0.0])
    if isp > 0.15:
        tp_pts -= min(180.0, (isp - 0.15) * 90.0)
    tp_pts = max(0.0, tp_pts)

    wf_pts = 300.0
    if dynamics.clipped_runs > 0 or dynamics.clipped_samples > 0:
        wf_pts -= min(180.0, dynamics.clipped_runs * 20.0 + dynamics.clipped_ratio_pct * 450.0)
    max_dc = max((abs(x) for x in dynamics.dc_offset_pct), default=0.0)
    if max_dc > 0.02:
        wf_pts -= min(100.0, (max_dc - 0.02) * 180.0)
    wf_pts = max(0.0, wf_pts)

    dyn_score = int(round(min(HIRES_PILLAR_MAX["dynamics_mastering"], dr_pts + lra_pts + tp_pts + wf_pts)))

    # 4. Bitrate Efficiency & Lossless Purity (max 1000)
    if not metadata.is_lossless_codec:
        spec_align_pts = min(220.0, _pw(bitrate.kbps_deviation_pct, [-50.0, -10.0, 0.0], [20.0, 180.0, 220.0]))
        lossy_pure_pts = 0.0
    else:
        spec_align_pts = _pw(
            bitrate.kbps_deviation_pct,
            [-55.0, -25.0, -10.0, -3.0, 0.0],
            [0.0, 180.0, 380.0, 500.0, 500.0],
        )
        lossy_pure_pts = 500.0
        lossy_pure_pts -= bitrate.lossy_transcode_prob * 3.5
        lossy_pure_pts -= max(0.0, fore.lossy_fingerprint_score - 10.0) * 2.5
        lossy_pure_pts -= fore.swiss_cheese_score * 3.0
        if spectrum.spectral_hole_ratio > 0.10:
            lossy_pure_pts -= (spectrum.spectral_hole_ratio - 0.10) * 500.0
        if spectrum.sfb21_drop_db > 6.0:
            lossy_pure_pts -= (spectrum.sfb21_drop_db - 6.0) * 15.0
        lossy_pure_pts = max(0.0, lossy_pure_pts)

    br_score = int(round(min(HIRES_PILLAR_MAX["bitrate_efficiency"], spec_align_pts + lossy_pure_pts)))

    # 5. Spatial & Phase Integrity (max 900)
    if stereo.channels <= 1:
        stereo_pts = 250.0
    elif stereo.is_dual_mono:
        stereo_pts = 0.0
    else:
        stereo_pts = 450.0
        if stereo.correlation > 0.985:
            stereo_pts -= min(300.0, (stereo.correlation - 0.985) * 20000.0)
        elif stereo.correlation < -0.10:
            stereo_pts -= min(280.0, abs(stereo.correlation + 0.10) * 350.0)
        if abs(stereo.lr_balance_db) > 0.4:
            stereo_pts -= min(140.0, (abs(stereo.lr_balance_db) - 0.4) * 45.0)
        stereo_pts = max(0.0, stereo_pts)

    if stereo.channels <= 1 or stereo.is_dual_mono:
        hf_st_pts = 0.0 if stereo.is_dual_mono else 150.0
    else:
        hf_st_pts = _pw(
            stereo.hf_stereo_collapse_db,
            [0.0, 1.5, 5.0, 10.5],
            [300.0, 300.0, 170.0, 0.0],
        )

    trans_pts = _pw(
        fore.transient_pre_ring_ratio,
        [0.0, 0.35, 0.70, 1.15],
        [150.0, 150.0, 70.0, 0.0],
    )

    sp_score = int(round(min(HIRES_PILLAR_MAX["spatial_phase"], stereo_pts + hf_st_pts + trans_pts)))

    # 6. Forensic Integrity (max 800)
    if fore.temporal_inconsistency_detected:
        temp_pts = 0.0
    elif metadata.sample_rate_hz > 48000 and spectrum.cutoff_hz > 24500.0:
        temp_pts = _pw(
            fore.cutoff_stability_hz,
            [0.0, 800.0, 2500.0, 5000.0],
            [450.0, 450.0, 280.0, 120.0],
        )
    else:
        temp_pts = 320.0 if not fore.temporal_inconsistency_detected else 0.0

    n_alerts = sum(1 for f in findings if f.severity == "ALERT")
    n_warns = sum(1 for f in findings if f.severity == "WARN")
    defect_pts = max(0.0, 350.0 - n_alerts * 200.0 - n_warns * 75.0 - fake_score * 4.0)
    if spectrum.non_silent_frames < 15:
        defect_pts *= max(0.3, spectrum.non_silent_frames / 15.0)

    integ_score = int(round(min(HIRES_PILLAR_MAX["forensic_integrity"], temp_pts + defect_pts)))

    breakdown: Dict[str, int] = {
        "bandwidth_ultrasonic": bw_score,
        "bitdepth_precision": bit_score,
        "dynamics_mastering": dyn_score,
        "bitrate_efficiency": br_score,
        "spatial_phase": sp_score,
        "forensic_integrity": integ_score,
    }
    raw_total = sum(breakdown.values())

    # Apply strict verdict caps and top-end mastery compression
    if verdict == Verdict.LOSSY_TRANSCODE:
        cap = int(1800 * max(0.15, 1.0 - fake_score / 125.0))
        final_score = min(raw_total, cap)
    elif verdict == Verdict.FAKE_HIRES:
        cap = int(2800 * max(0.20, 1.0 - fake_score / 135.0))
        final_score = min(raw_total, cap)
    elif verdict == Verdict.FAKE_SPEC:
        cap = int(2600 * max(0.20, 1.0 - fake_score / 135.0))
        final_score = min(raw_total, cap)
    elif verdict == Verdict.LOSSY_NATIVE:
        final_score = min(raw_total, 2400)
    elif verdict == Verdict.SUSPICIOUS:
        cap = int(4800 * max(0.45, 1.0 - fake_score / 160.0))
        final_score = min(raw_total, cap)
    elif verdict == Verdict.AUTHENTIC_CD:
        final_score = min(raw_total, 5200)
    elif verdict == Verdict.LIKELY_HIRES:
        final_score = min(raw_total, 8200)
    else:
        # AUTHENTIC_HIRES: nonlinear strict compression above 8800 so 9500+/10000 is genuinely rare
        if raw_total > 8800:
            frac = min(1.0, (raw_total - 8800) / 1200.0)
            final_score = 8800 + int(round(1200.0 * (frac ** 1.25)))
        else:
            final_score = raw_total

    final_score = max(0, min(HIRES_SCORE_MAX, int(final_score)))
    grade = hires_grade_for_score(final_score)
    return final_score, grade, breakdown
