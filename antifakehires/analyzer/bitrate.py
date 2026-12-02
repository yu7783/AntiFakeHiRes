"""Effective bitrate (kbps) estimation, lossy-transcode detection, and deviation calculation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..models import (
    AdvancedForensicsMetrics,
    BitDepthMetrics,
    BitrateMetrics,
    FileMetadata,
    SpectrumMetrics,
)


def _estimate_lossy_tier_kbps(
    cutoff_hz: float,
    hf_density: float,
    hole_ratio: float,
    sfb21_drop: float,
    effective_channels: int,
) -> float:
    """Map cutoff and high-frequency density to an equivalent stereo lossy kbps tier."""
    if cutoff_hz <= 0.0:
        stereo_kbps = 64.0
    elif cutoff_hz < 11200.0:
        stereo_kbps = float(np.interp(cutoff_hz, [5000.0, 11200.0], [48.0, 96.0]))
    elif cutoff_hz < 14500.0:
        stereo_kbps = float(np.interp(cutoff_hz, [11200.0, 14500.0], [96.0, 128.0]))
    elif cutoff_hz < 16300.0:
        # Classic 128-160 kbps MP3/AAC zone
        base = float(np.interp(cutoff_hz, [14500.0, 16300.0], [128.0, 160.0]))
        if sfb21_drop >= 14.0 or hole_ratio >= 0.35:
            base = min(base, 144.0)
        stereo_kbps = base
    elif cutoff_hz < 18400.0:
        base = float(np.interp(cutoff_hz, [16300.0, 18400.0], [160.0, 208.0]))
        if sfb21_drop >= 20.0:
            base = min(base, 148.0)
        elif hole_ratio >= 0.30:
            base -= 16.0
        stereo_kbps = base
    elif cutoff_hz < 19700.0:
        base = float(np.interp(cutoff_hz, [18400.0, 19700.0], [208.0, 256.0]))
        if hf_density < 0.45:
            base -= 16.0
        stereo_kbps = base
    elif cutoff_hz < 20850.0:
        base = float(np.interp(cutoff_hz, [19700.0, 20850.0], [256.0, 320.0]))
        if hole_ratio >= 0.25:
            base = min(base, 272.0)
        stereo_kbps = base
    else:
        stereo_kbps = 320.0

    ch_scale = 0.55 if effective_channels == 1 else (effective_channels / 2.0)
    return float(max(32.0, round(stereo_kbps * ch_scale, 1)))


def estimate_bitrate(
    metadata: FileMetadata,
    spectrum: SpectrumMetrics,
    bitdepth: BitDepthMetrics,
    is_dual_mono: bool = False,
    forensics: Optional[AdvancedForensicsMetrics] = None,
    hf_stereo_collapse_db: float = 0.0,
) -> BitrateMetrics:
    """Estimate actual effective bitrate and compute deviation from reported bitrate."""
    reported_kbps = float(metadata.reported_kbps)
    nominal_pcm = float(metadata.nominal_pcm_kbps)
    eff_channels = 1 if (metadata.channels >= 2 and is_dual_mono) else metadata.channels

    soft_acoustic = forensics.is_soft_acoustic_profile if forensics is not None else False
    resamp_44_48 = forensics.resampled_44k_to_48k_detected if forensics is not None else False

    eff_sr_for_pcm = (
        float(metadata.sample_rate_hz) if soft_acoustic else float(spectrum.effective_sr_hz)
    )
    effective_pcm = (
        eff_sr_for_pcm
        * max(1.0, float(bitdepth.estimated_effective_bits))
        * float(eff_channels)
        / 1000.0
    )

    # Compute probability that audio passed through a lossy codec
    prob = 0.0
    if not metadata.is_lossless_codec:
        prob = 100.0
    elif not metadata.is_dsd and spectrum.non_silent_frames > 0:
        # Sharp lowpass strictly below 19.4 kHz is classic lossy signature (CD extends to ~20-22.05 kHz)
        if 8000.0 <= spectrum.cutoff_hz < 19400.0 and spectrum.has_sharp_brickwall:
            if forensics is None or forensics.transition_width_hz <= 2000.0:
                prob += 62.0 if spectrum.brickwall_slope_db_per_khz >= 25.0 else 55.0
            else:
                prob += 22.0
        elif 19400.0 <= spectrum.cutoff_hz < 20900.0 and spectrum.has_sharp_brickwall:
            if forensics is not None:
                if (
                    metadata.sample_rate_hz >= 48000
                    and not resamp_44_48
                    and forensics.opus_20k_cliff_db >= 20.0
                    and forensics.stopband_start_hz <= 20850.0
                    and forensics.transition_width_hz <= 1650.0
                ):
                    prob += 62.0
                elif metadata.sample_rate_hz < 48000 and spectrum.cutoff_hz < 20500.0 and forensics.transition_width_hz <= 1100.0:
                    prob += 36.0
            elif metadata.sample_rate_hz >= 48000 and spectrum.cutoff_hz < 20500.0:
                prob += 36.0
        elif 8000.0 <= spectrum.cutoff_hz < 19200.0 and not soft_acoustic:
            prob += 40.0

        # Spectral holes in HF active regions
        if spectrum.spectral_hole_ratio >= 0.38:
            prob += 32.0
        elif spectrum.spectral_hole_ratio >= 0.22:
            prob += 18.0

        # SFB21 16kHz cliff
        if spectrum.sfb21_drop_db >= 14.0:
            prob += 25.0
        elif spectrum.sfb21_drop_db >= 9.0:
            prob += 12.0

        # Swiss-cheese subband zeroing & HF intensity-stereo collapse
        if forensics is not None:
            if forensics.swiss_cheese_score >= 28.0:
                prob += 30.0
            elif forensics.swiss_cheese_score >= 15.0:
                prob += 18.0
            if forensics.lossy_fingerprint_score >= 55.0:
                prob = max(prob, forensics.lossy_fingerprint_score)
        if hf_stereo_collapse_db >= 10.0:
            prob += 20.0

        # Guard: if genuine ultrasonic energy exists above 23 kHz cutoff (and not synthetic exciter), not lossy
        exciter_flag = forensics.exciter_suspected if forensics is not None else False
        if (
            spectrum.cutoff_hz >= 23000.0
            and spectrum.ultrasonic_snr_db >= 12.0
            and spectrum.ultrasonic_temporal_corr >= 0.25
            and not exciter_flag
        ):
            prob = max(0.0, prob - 50.0)

        if soft_acoustic:
            prob = min(prob, 35.0)
        if resamp_44_48 and (
            forensics is None
            or (forensics.swiss_cheese_score < 15.0 and spectrum.sfb21_drop_db < 14.0)
        ):
            prob = min(prob, 25.0)

    prob = float(np.clip(prob, 0.0, 100.0))
    is_lossy_source = (not metadata.is_lossless_codec) or (prob >= 55.0)

    lossy_tier: Optional[float] = None
    if is_lossy_source:
        lossy_tier = _estimate_lossy_tier_kbps(
            cutoff_hz=spectrum.cutoff_hz,
            hf_density=spectrum.hf_active_density,
            hole_ratio=spectrum.spectral_hole_ratio,
            sfb21_drop=spectrum.sfb21_drop_db,
            effective_channels=eff_channels,
        )
        if not metadata.is_lossless_codec:
            # Native lossy: if spectral cutoff matches reported bitrate within tolerance,
            # report close to nominal unless clearly bloated (e.g. 128k->320k re-encode)
            if reported_kbps > 0 and lossy_tier >= reported_kbps * 0.78:
                estimated_kbps = min(reported_kbps, max(lossy_tier, reported_kbps * 0.92))
                basis = f"ネイティブ不可逆圧縮 ({metadata.codec_name.upper()}, 帯域整合)"
            else:
                estimated_kbps = lossy_tier
                basis = f"不可逆圧縮実効帯域推定 (カットオフ {spectrum.cutoff_hz/1000.0:.1f} kHz)"
        else:
            estimated_kbps = lossy_tier
            basis = (
                f"ロスレス内の不可逆圧縮痕跡検出 "
                f"(カットオフ {spectrum.cutoff_hz/1000.0:.1f} kHz, 確率 {prob:.0f}%)"
            )
    else:
        # Lossless source (genuine or PCM-upsampled)
        capacity_ratio = (
            min(1.0, effective_pcm / nominal_pcm) if nominal_pcm > 0 else 1.0
        )
        if metadata.is_uncompressed_pcm:
            estimated_kbps = effective_pcm
            basis = "非圧縮PCMの実効サンプルレート×実効ビット深度から算出"
        else:
            if capacity_ratio >= 0.94:
                estimated_kbps = reported_kbps
                basis = (
                    "ロスレス圧縮 (静かなアコースティック楽曲の自然な高域減衰を補正)"
                    if soft_acoustic
                    else "ロスレス圧縮 (実効仕様とヘッダ仕様が一致)"
                )
            else:
                estimated_kbps = reported_kbps * capacity_ratio
                basis = (
                    f"ロスレス圧縮内の実効容量比 ({capacity_ratio*100:.0f}%) に基づく"
                    "実効ビットレート推定"
                )

    if reported_kbps > 0:
        kbps_dev = estimated_kbps - reported_kbps
        kbps_dev_pct = (kbps_dev / reported_kbps) * 100.0
    else:
        kbps_dev = 0.0
        kbps_dev_pct = 0.0

    return BitrateMetrics(
        reported_kbps=reported_kbps,
        nominal_pcm_kbps=nominal_pcm,
        effective_pcm_kbps=effective_pcm,
        estimated_kbps=float(estimated_kbps),
        kbps_deviation=float(kbps_dev),
        kbps_deviation_pct=float(kbps_dev_pct),
        is_lossy_source=is_lossy_source,
        lossy_transcode_prob=prob,
        estimated_lossy_tier_kbps=lossy_tier,
        bitrate_basis=basis,
    )
