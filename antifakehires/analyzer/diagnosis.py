"""Fake Hi-Res diagnosis engine combining spectral, bit-depth, bitrate, and waveform forensics."""

from __future__ import annotations

from typing import List, Optional

from ..models import (
    AdvancedForensicsMetrics,
    AppSettings,
    BitDepthMetrics,
    BitrateMetrics,
    DiagnosisResult,
    DiagnosticFinding,
    DynamicsMetrics,
    FileMetadata,
    SpectrumMetrics,
    StereoMetrics,
    Verdict,
)
from .hires_score import compute_hires_score


def _claims_hires(metadata: FileMetadata, settings: AppSettings) -> bool:
    if metadata.is_dsd:
        return True
    if not metadata.is_lossless_codec:
        return False
    if settings.hires_definition == "jas":
        return metadata.sample_rate_hz >= 96000 and metadata.reported_bit_depth >= 24
    return metadata.sample_rate_hz > 48000 or metadata.reported_bit_depth > 16


def _compute_confidence(
    fake_score: int,
    verdict: Verdict,
    spectrum: SpectrumMetrics,
    metadata: FileMetadata,
    findings: List[DiagnosticFinding],
) -> str:
    n_alerts = sum(1 for f in findings if f.severity == "ALERT")
    n_warns = sum(1 for f in findings if f.severity == "WARN")
    if spectrum.non_silent_frames < 8 or metadata.duration_sec < 0.4:
        return "Low"
    if verdict in (Verdict.LOSSY_TRANSCODE, Verdict.LOSSY_NATIVE):
        return "High" if spectrum.non_silent_frames >= 12 else "Medium"
    if n_alerts >= 2 or fake_score >= 70:
        return "High"
    if verdict in (Verdict.AUTHENTIC_HIRES, Verdict.AUTHENTIC_CD) and n_warns == 0 and spectrum.non_silent_frames >= 15:
        return "High"
    if 15 <= fake_score < 60 or n_warns > 0:
        return "Medium"
    return "High"


def _finalize_diagnosis(
    *,
    metadata: FileMetadata,
    spectrum: SpectrumMetrics,
    bitdepth: BitDepthMetrics,
    bitrate: BitrateMetrics,
    dynamics: DynamicsMetrics,
    stereo: StereoMetrics,
    forensics: AdvancedForensicsMetrics,
    verdict: Verdict,
    fake_score: int,
    claims_hires: bool,
    summary: str,
    findings: List[DiagnosticFinding],
    confidence: Optional[str] = None,
) -> DiagnosisResult:
    clamped_fake = int(max(0, min(100, fake_score)))
    conf = confidence or _compute_confidence(clamped_fake, verdict, spectrum, metadata, findings)
    hs, grade, breakdown = compute_hires_score(
        metadata=metadata,
        spectrum=spectrum,
        bitdepth=bitdepth,
        bitrate=bitrate,
        dynamics=dynamics,
        stereo=stereo,
        forensics=forensics,
        verdict=verdict,
        fake_score=clamped_fake,
        findings=findings,
    )
    return DiagnosisResult(
        verdict=verdict,
        fake_score=clamped_fake,
        confidence=conf,
        claims_hires=claims_hires,
        summary=summary,
        findings=findings,
        hires_score=hs,
        hires_grade=grade,
        hires_score_breakdown=breakdown,
    )


def _append_supplemental_findings(
    findings: List[DiagnosticFinding],
    metadata: FileMetadata,
    dynamics: DynamicsMetrics,
    stereo: StereoMetrics,
    *,
    strict: bool,
    include_dual_mono: bool,
) -> None:
    if include_dual_mono and stereo.is_dual_mono:
        findings.append(
            DiagnosticFinding(
                severity="ALERT" if strict else "WARN",
                category="ステレオ位相",
                title="デュアルモノ（擬似ステレオ）を検出",
                detail=(
                    f"公称 {metadata.channels}ch ステレオですが L/R相関係数 {stereo.correlation:.5f}、"
                    f"Side成分 {stereo.side_rms_dbfs:.1f} dBFS で実質モノラル信号です。"
                ),
            )
        )
    if dynamics.clipped_runs >= 5 or dynamics.clipped_ratio_pct >= 0.05:
        findings.append(
            DiagnosticFinding(
                severity="WARN",
                category="波形整合性",
                title="デジタルクリッピングを検出",
                detail=(
                    f"連続クリップ {dynamics.clipped_runs} 箇所（クリップ率 {dynamics.clipped_ratio_pct:.3f}%、"
                    f"True Peak {dynamics.true_peak_dbtp:.2f} dBTP）。"
                ),
            )
        )
    if dynamics.isp_overshoot_db >= 1.0:
        findings.append(
            DiagnosticFinding(
                severity="INFO",
                category="ラウドネス/TP",
                title=f"インターサンプルピーク (ISP) 超過 +{dynamics.isp_overshoot_db:.2f} dB",
                detail=(
                    f"Sample Peak {dynamics.sample_peak_dbfs:.2f} dBFS に対し 4x True Peak は "
                    f"{dynamics.true_peak_dbtp:.2f} dBTP です（DAC再生時に歪みが生じる可能性があります）。"
                ),
            )
        )
    if stereo.hf_stereo_collapse_db >= 10.0:
        findings.append(
            DiagnosticFinding(
                severity="WARN",
                category="ステレオ位相",
                title=f"高域 (12-18kHz) ステレオ分離度の顕著な低下 (+{stereo.hf_stereo_collapse_db:.1f} dB)",
                detail="可聴中域に比べ高域のみモノラル化（Intensity/Joint Stereo 痕跡）が見られます。",
            )
        )


def diagnose(
    metadata: FileMetadata,
    spectrum: SpectrumMetrics,
    bitdepth: BitDepthMetrics,
    bitrate: BitrateMetrics,
    dynamics: DynamicsMetrics,
    stereo: StereoMetrics,
    settings: AppSettings,
    forensics: Optional[AdvancedForensicsMetrics] = None,
) -> DiagnosisResult:
    findings: List[DiagnosticFinding] = []
    claims_hires = _claims_hires(metadata, settings)
    fore = forensics or AdvancedForensicsMetrics()
    strict = bool(settings.strict_fake_policy)

    if dynamics.is_silent:
        findings.append(
            DiagnosticFinding(
                severity="WARN",
                category="信号整合性",
                title="無音または極小信号",
                detail="有効な音声信号が検出されなかったため、アップコンバート判定を確定できません。",
            )
        )
        return _finalize_diagnosis(
            metadata=metadata,
            spectrum=spectrum,
            bitdepth=bitdepth,
            bitrate=bitrate,
            dynamics=dynamics,
            stereo=stereo,
            forensics=fore,
            verdict=Verdict.SUSPICIOUS,
            fake_score=0,
            claims_hires=claims_hires,
            summary="無音ファイルのため判定不能です。",
            findings=findings,
            confidence="Low",
        )

    score = 0
    bit_suspicious = False
    spec_discrepancy = False

    # 1. Lossy transcode inside lossless container
    if metadata.is_lossless_codec and bitrate.is_lossy_source:
        lossy_est = bitrate.estimated_lossy_tier_kbps or bitrate.estimated_kbps
        codec_hint = (
            fore.suspected_codec if fore.suspected_codec != "None (Lossless)" else "MP3/AAC等"
        )
        opus_note = (
            f" Opus 20kHz崖 {fore.opus_20k_cliff_db:.1f} dB (stopband {fore.stopband_start_hz:,.0f} Hz)、"
            if "Opus" in codec_hint
            else ""
        )
        findings.append(
            DiagnosticFinding(
                severity="ALERT",
                category="不可逆圧縮痕跡",
                title=f"ロスレス形式内への不可逆圧縮トランスコードを検出 ({codec_hint})",
                detail=(
                    f"推定元コーデック: {codec_hint}。カットオフ {spectrum.cutoff_hz/1000.0:.1f} kHz、"
                    f"{opus_note}"
                    f"Swiss-Cheese欠損スコア {fore.swiss_cheese_score:.1f}/100、SFB21段差 {spectrum.sfb21_drop_db:.1f} dB、"
                    f"高域ステレオ崩壊 {stereo.hf_stereo_collapse_db:.1f} dB から、約 {lossy_est:.0f} kbps 相当と推定されます"
                    f"（検出確率 {bitrate.lossy_transcode_prob:.0f}%）。"
                ),
            )
        )
        _append_supplemental_findings(
            findings, metadata, dynamics, stereo, strict=strict, include_dual_mono=True
        )
        fake_score = max(85, int(round(bitrate.lossy_transcode_prob)))
        return _finalize_diagnosis(
            metadata=metadata,
            spectrum=spectrum,
            bitdepth=bitdepth,
            bitrate=bitrate,
            dynamics=dynamics,
            stereo=stereo,
            forensics=fore,
            verdict=Verdict.LOSSY_TRANSCODE,
            fake_score=min(100, fake_score),
            claims_hires=claims_hires,
            summary=(
                f"不可逆圧縮（{codec_hint} / 約 {lossy_est:.0f} kbps 相当）から {metadata.container_format} "
                "へデコード／再エンコードされたトランスコード音源と判定されました。"
            ),
            findings=findings,
        )

    # 2. Native lossy re-encode bloat check + supplemental findings
    if not metadata.is_lossless_codec:
        bloat_limit = -25.0 if strict else -35.0
        if bitrate.kbps_deviation_pct <= bloat_limit:
            findings.append(
                DiagnosticFinding(
                    severity="ALERT",
                    category="ビットレート乖離",
                    title="低ビットレート音源からの再エンコード膨張疑い",
                    detail=(
                        f"公称 {bitrate.reported_kbps:.0f} kbps に対し、実効帯域から推定される情報量は "
                        f"{bitrate.estimated_kbps:.0f} kbps ({bitrate.kbps_deviation_pct:+.1f}%) です。"
                    ),
                )
            )
            _append_supplemental_findings(
                findings, metadata, dynamics, stereo, strict=strict, include_dual_mono=True
            )
            fake_score = min(95, int(65 + abs(bitrate.kbps_deviation_pct) * 0.45))
            return _finalize_diagnosis(
                metadata=metadata,
                spectrum=spectrum,
                bitdepth=bitdepth,
                bitrate=bitrate,
                dynamics=dynamics,
                stereo=stereo,
                forensics=fore,
                verdict=Verdict.LOSSY_TRANSCODE,
                fake_score=fake_score,
                claims_hires=False,
                summary=(
                    f"低ビットレート不可逆圧縮（約 {bitrate.estimated_kbps:.0f} kbps 相当）から "
                    f"{bitrate.reported_kbps:.0f} kbps へ再エンコードされたフェイク音源です。"
                ),
                findings=findings,
            )

        findings.append(
            DiagnosticFinding(
                severity="INFO",
                category="形式",
                title="ネイティブ不可逆圧縮音源",
                detail=(
                    f"{metadata.codec_name.upper()} ({bitrate.reported_kbps:.0f} kbps) の実効帯域 "
                    f"{spectrum.cutoff_hz/1000.0:.1f} kHz は仕様相応です。"
                ),
            )
        )
        _append_supplemental_findings(
            findings, metadata, dynamics, stereo, strict=strict, include_dual_mono=True
        )
        return _finalize_diagnosis(
            metadata=metadata,
            spectrum=spectrum,
            bitdepth=bitdepth,
            bitrate=bitrate,
            dynamics=dynamics,
            stereo=stereo,
            forensics=fore,
            verdict=Verdict.LOSSY_NATIVE,
            fake_score=0,
            claims_hires=False,
            summary="通常の不可逆圧縮音源です（ヘッダ仕様と実測帯域は整合しています）。",
            findings=findings,
        )

    # 3. Bit-depth forensics (Lossless)
    if (
        bitdepth.has_exact_int_pcm
        and metadata.reported_bit_depth >= 20
        and 0 < bitdepth.active_bits <= 16
    ):
        score += min(78, 56 + bitdepth.zero_padded_lsb_count * 3)
        bit_suspicious = True
        spec_discrepancy = True
        findings.append(
            DiagnosticFinding(
                severity="ALERT",
                category="ビット深度",
                title="下位ビットのゼロパディングを検出",
                detail=(
                    f"公称 {metadata.reported_bit_depth} bit に対し、実際に信号が存在するのは上位 "
                    f"{bitdepth.active_bits} bit のみで、下位 {bitdepth.zero_padded_lsb_count} bit が完全に 0 です。"
                ),
            )
        )
    elif bitdepth.scaled_quantization_detected:
        sev = min(78, 56 + int(max(0.0, abs(bitdepth.bit_deviation)) * 3.0))
        score += sev
        bit_suspicious = True
        spec_discrepancy = True
        findings.append(
            DiagnosticFinding(
                severity="ALERT",
                category="ビット深度",
                title="ゲイン変更を伴う低ビット再量子化グリッドを検出",
                detail=(
                    f"全ビット平面に値は入っていますが、サンプル値の離散格子密度から実効量子化精度は約 "
                    f"{bitdepth.estimated_effective_bits:.1f} bit（FS換算 {bitdepth.grid_bits_fs:.1f} bit）と推定されます。"
                ),
            )
        )
    elif bitdepth.sparse_lsb_detected:
        score += 68 if strict else 52
        bit_suspicious = True
        spec_discrepancy = True
        findings.append(
            DiagnosticFinding(
                severity="ALERT",
                category="ビット深度",
                title="下位ビットのエントロピー極小（擬似24bit / スパースパディング）",
                detail=(
                    f"公称 {metadata.reported_bit_depth} bit で下位ビットに孤立した 1 ビットが存在しますが、"
                    f"下位ビット平均エントロピーが {bitdepth.lsb_mean_entropy:.3f} と極端に低く、実質16bitデータの拡張です。"
                ),
            )
        )
    elif bitdepth.dithered_16bit_suspected:
        if bitdepth.dither_type == "16-bit Noise-Shaped":
            score += 68 if strict else 48
            bit_suspicious = True
            spec_discrepancy = True
            findings.append(
                DiagnosticFinding(
                    severity="ALERT",
                    category="ビット深度",
                    title="16bit ノイズシェーピング・ディザの痕跡を検出",
                    detail=(
                        "24bit 形式ですが 17〜21.5 kHz 帯域に特徴的なノイズシェーピングの盛り上がりがあり、"
                        "実質16bitマスタリング済みロスレス音源の拡張です。"
                    ),
                )
            )
        else:
            score += 62 if strict else 38
            bit_suspicious = True
            spec_discrepancy = True
            findings.append(
                DiagnosticFinding(
                    severity="ALERT" if strict else "WARN",
                    category="ビット深度",
                    title="16bit TPDFディザ相当のノイズフロア",
                    detail=(
                        f"24bit 形式ですがノイズフロアが {bitdepth.noise_floor_dbfs:.1f} dBFS 付近で平坦であり、"
                        "実質16bitロスレス音源の拡張です。"
                    ),
                )
            )
    elif metadata.reported_bit_depth >= 20 and bitdepth.bit_deviation <= -1.5:
        pts = int(min(72, 34 + abs(bitdepth.bit_deviation) * 5.0))
        score += max(60, pts) if strict else pts
        bit_suspicious = True
        spec_discrepancy = True
        findings.append(
            DiagnosticFinding(
                severity="ALERT" if strict else "WARN",
                category="ビット深度",
                title=f"ビット深度の仕様乖離を検出 ({bitdepth.bit_deviation:+.1f} bit)",
                detail=bitdepth.bit_depth_summary,
            )
        )
    else:
        findings.append(
            DiagnosticFinding(
                severity="OK",
                category="ビット深度",
                title=f"ビット平面・量子化精度は正常 ({bitdepth.estimated_effective_bits:.1f} bit)",
                detail=bitdepth.bit_depth_summary,
            )
        )

    # 4. Sample-rate / Ultrasonic forensics
    sr = metadata.analysis_sample_rate_hz
    soft_rescued = bool(fore.is_soft_acoustic_profile and not bit_suspicious)
    if soft_rescued:
        findings.append(
            DiagnosticFinding(
                severity="INFO",
                category="アコースティック救済",
                title="静かな曲（ピアノソロ等）の自然な高域減衰を検出 — フェイク誤判定を救済",
                detail=(
                    f"急峻なブリックウォール制限・不可逆圧縮痕跡・ビット深度異常がいずれも検出されず、"
                    f"楽器固有の自然な高域減衰（{fore.soft_acoustic_reason}）と判定されたため、"
                    f"高域エネルギー低下によるアップコンバート誤判定を抑止しました。"
                ),
            )
        )
    elif sr > 48000:
        if spectrum.cutoff_hz <= 24500.0 or spectrum.effective_sr_hz <= 48000:
            spec_discrepancy = True
            if (
                spectrum.ultrasonic_noise_shaping_slope_db_per_oct > 6.0
                and spectrum.ultrasonic_temporal_corr < 0.18
                and not metadata.is_dsd
            ):
                score += 64 if strict else 22
                findings.append(
                    DiagnosticFinding(
                        severity="ALERT" if strict else "INFO",
                        category="超高域特性",
                        title="実効音楽帯域がCD/48kHz相当（ΔΣノイズシェーピング床のみ）",
                        detail=(
                            f"24 kHz以上に +{spectrum.ultrasonic_noise_shaping_slope_db_per_oct:.1f} dB/oct の"
                            "ノイズシェーピング上昇が見られますが、可聴域連動の音楽倍音が存在せず実質44.1/48kHz相当です。"
                        ),
                    )
                )
            elif spectrum.has_sharp_brickwall and (
                spectrum.ultrasonic_snr_db < 8.0 or spectrum.ultrasonic_temporal_corr < 0.22
            ):
                slope_bonus = min(15, int(max(0.0, spectrum.brickwall_slope_db_per_khz - 15.0) * 0.6))
                score += 60 + slope_bonus
                findings.append(
                    DiagnosticFinding(
                        severity="ALERT",
                        category="周波数帯域",
                        title="CD/48kHz相当の急峻なブリックウォール・カットオフを検出",
                        detail=(
                            f"公称サンプリングレート {metadata.sample_rate_hz/1000.0:.1f} kHz に対し、"
                            f"{spectrum.cutoff_hz/1000.0:.2f} kHz に {spectrum.brickwall_slope_db_per_khz:.1f} dB/kHz "
                            "の急落があり、実質 44.1/48 kHz ロスレスからのアップサンプリングです。"
                        ),
                    )
                )
            elif spectrum.cutoff_hz <= 22500.0:
                score += 65 if strict else (55 if bit_suspicious else 40)
                findings.append(
                    DiagnosticFinding(
                        severity="ALERT" if (strict or bit_suspicious) else "WARN",
                        category="周波数帯域",
                        title="自称ハイレゾですが中身はCD相当以下の帯域（22.5kHz以上欠如）",
                        detail=(
                            f"実測カットオフは {spectrum.cutoff_hz/1000.0:.2f} kHz（相当SR {spectrum.effective_sr_hz/1000.0:.1f} kHz）"
                            "であり、ハイレゾ帯域に有意な音楽倍音が見られません。"
                        ),
                    )
                )
            else:
                score += 60 if strict else 30
                findings.append(
                    DiagnosticFinding(
                        severity="ALERT" if strict else "WARN",
                        category="周波数帯域",
                        title="自称ハイレゾですが実効帯域が48kHz上限相当",
                        detail=(
                            f"実測カットオフは {spectrum.cutoff_hz/1000.0:.2f} kHz（相当SR {spectrum.effective_sr_hz/1000.0:.1f} kHz）であり、"
                            "48 kHz 相当ロスレス音源からのアップサンプリングが疑われます。"
                        ),
                    )
                )
        elif sr > 96000 and spectrum.cutoff_hz <= 49000.0:
            spec_discrepancy = True
            score += 62 if (strict or spectrum.has_sharp_brickwall) else 42
            findings.append(
                DiagnosticFinding(
                    severity="ALERT" if (strict or spectrum.has_sharp_brickwall) else "WARN",
                    category="周波数帯域",
                    title="88.2/96 kHz 相当までの帯域制限を検出",
                    detail=(
                        f"公称 {metadata.sample_rate_hz/1000.0:.1f} kHz に対し、"
                        f"実測カットオフは {spectrum.cutoff_hz/1000.0:.2f} kHz（相当SR {spectrum.effective_sr_hz/1000.0:.1f} kHz）で96kHz音源からの再サンプリング疑いがあります。"
                    ),
                )
            )
        elif (
            not metadata.is_dsd
            and (
                spectrum.ultrasonic_snr_db < 5.0
                or (
                    spectrum.ultrasonic_temporal_corr < 0.08
                    and (
                        (spectrum.ultrasonic_p95_dbfs < -90.0 and spectrum.ultrasonic_snr_db < 14.0)
                        or (
                            spectrum.ultrasonic_p95_dbfs < -75.0
                            and fore.ultrasonic_spectral_flatness >= 0.40
                        )
                    )
                )
            )
        ):
            spec_discrepancy = True
            score += 48 if strict else 28
            findings.append(
                DiagnosticFinding(
                    severity="ALERT" if strict else "WARN",
                    category="超高域特性",
                    title="超高域に音楽連動の倍音エネルギーが確認できない（静的ノイズ床のみ）",
                    detail=(
                        f"カットオフ指標は {spectrum.cutoff_hz/1000.0:.1f} kHz ですが、22.5kHz以上の"
                        f"SNR ({spectrum.ultrasonic_snr_db:.1f} dB) および可聴域時間相関 (r={spectrum.ultrasonic_temporal_corr:.2f}) "
                        "が乏しく、アップサンプリング時の残留ノイズ床のみが検出されています。"
                    ),
                )
            )
        elif (
            spectrum.cutoff_hz > 25000.0
            and spectrum.ultrasonic_snr_db >= 10.0
            and spectrum.ultrasonic_temporal_corr >= 0.20
        ):
            findings.append(
                DiagnosticFinding(
                    severity="OK",
                    category="超高域特性",
                    title="可聴域と連動する実音楽の超高域倍音を確認",
                    detail=(
                        f"実測帯域 {spectrum.cutoff_hz/1000.0:.1f} kHz、22.5kHz以上のSNR {spectrum.ultrasonic_snr_db:.1f} dB、"
                        f"可聴高域との時間相関係数 r={spectrum.ultrasonic_temporal_corr:.2f}。"
                    ),
                )
            )
    else:
        # <= 48kHz lossless (CD or 24/48)
        if fore.resampled_44k_to_48k_detected:
            if strict:
                spec_discrepancy = True
                score += 42
            else:
                score += 18
            findings.append(
                DiagnosticFinding(
                    severity="ALERT" if strict else "WARN",
                    category="帯域・SRリサンプル",
                    title="44.1kHzマスターの48kHzリサンプルを検出（Opusトランスコードではありません）",
                    detail=(
                        f"20.2〜21.5 kHz 帯域が生きている一方で（20kHz崖 {fore.opus_20k_cliff_db:.1f} dB）、"
                        f"22.2〜23.7 kHz へ向けて {fore.cd44_22k_cliff_db:.1f} dB の急峻な段差"
                        f"（{fore.passband_edge_hz:,.0f}→{fore.stopband_start_hz:,.0f} Hz）が見られ、"
                        "Opus等の不可逆圧縮ではなく 44.1 kHz ロスレスマスターの 48 kHz 変換と判定されます。"
                    ),
                )
            )
        elif spectrum.cutoff_hz < 18500.0 and spectrum.has_sharp_brickwall and fore.transition_width_hz <= 2000.0:
            spec_discrepancy = True
            score += 60 if strict else 36
            findings.append(
                DiagnosticFinding(
                    severity="ALERT" if strict else "WARN",
                    category="周波数帯域",
                    title="公称仕様より低い急峻な帯域制限を検出",
                    detail=f"実測カットオフは {spectrum.cutoff_hz/1000.0:.1f} kHz です（公称帯域と乖離しています）。",
                )
            )
        else:
            findings.append(
                DiagnosticFinding(
                    severity="OK",
                    category="周波数帯域",
                    title="帯域は仕様と整合",
                    detail=f"実測カットオフ {spectrum.cutoff_hz/1000.0:.2f} kHz（相当SR {spectrum.effective_sr_hz/1000.0:.1f} kHz）。",
                )
            )

    # 5. Mirror aliasing & cross-metric synergies
    alias_thresh = 0.50 if strict else 0.55
    if spectrum.mirror_aliasing_score >= alias_thresh:
        spec_discrepancy = True
        alias_pts = int(min(78, 52 + (spectrum.mirror_aliasing_score - alias_thresh) * 60.0))
        score += max(62, alias_pts) if strict else max(54, alias_pts)
        findings.append(
            DiagnosticFinding(
                severity="ALERT",
                category="折り返し歪み",
                title="アップサンプリング時の折り返しエイリアシングを検出",
                detail=(
                    f"22.05/24 kHz 付近で対称な鏡像スペクトルが観測されました（一致スコア "
                    f"{spectrum.mirror_aliasing_score:.2f}）。線形補間や非フィルタ型アップサンプラの典型痕跡です。"
                ),
            )
        )
    elif spectrum.mirror_aliasing_score >= 0.38 and spectrum.cutoff_hz <= 24500.0:
        spec_discrepancy = True
        score += 18
        findings.append(
            DiagnosticFinding(
                severity="WARN",
                category="折り返し歪み",
                title="軽度のミラーエイリアシング傾向を検出",
                detail=f"折り返し一致スコア {spectrum.mirror_aliasing_score:.2f} が見られます。",
            )
        )

    # 5.5. Artificial ultrasonic exciter & temporal consistency checks
    if fore.exciter_suspected:
        spec_discrepancy = True
        score += max(62, int(fore.exciter_score * 0.78)) if strict else 46
        findings.append(
            DiagnosticFinding(
                severity="ALERT",
                category="超高域合成",
                title="人工的な超高域エキサイタ / 倍音合成の疑い",
                detail=(
                    f"22kHz付近のスペクトルシーム段差 ({fore.seam_discontinuity_db:.1f} dB) および "
                    f"超高域フラットネス急変 ({fore.ultrasonic_flatness_jump:+.2f}) を検出しました"
                    f"（エキサイタスコア {fore.exciter_score:.0f}/100）。CD帯域へ人工的に高域付加された可能性があります。"
                ),
            )
        )
    elif 38.0 <= fore.exciter_score < 60.0 and spectrum.ultrasonic_temporal_corr < 0.15:
        spec_discrepancy = True
        score += 34 if strict else 24
        findings.append(
            DiagnosticFinding(
                severity="WARN",
                category="超高域合成",
                title="中程度の超高域シーム不連続と無相関帯域を検出",
                detail=(
                    f"エキサイタスコア {fore.exciter_score:.0f}/100（シーム段差 {fore.seam_discontinuity_db:.1f} dB）"
                    f"かつ時間相関 r={spectrum.ultrasonic_temporal_corr:.2f} で不自然な帯域結合が疑われます。"
                ),
            )
        )

    if fore.temporal_inconsistency_detected:
        spec_discrepancy = True
        score += 60 if strict else 32
        findings.append(
            DiagnosticFinding(
                severity="ALERT" if strict else "WARN",
                category="時間一貫性",
                title="トラック途中で実効周波数帯域が急変（部分アップサンプリング疑い）",
                detail=(
                    f"時間セグメント間のカットオフ標準偏差が {fore.cutoff_stability_hz:,.0f} Hz と大きく、"
                    f"超高域アクティブ率は {fore.ultrasonic_active_ratio_pct:.0f}% です。"
                    "一部セクションのみ低SR素材が混在している可能性があります。"
                ),
            )
        )

    if (
        not metadata.is_dsd
        and fore.swiss_cheese_score >= 12.0
        and stereo.hf_stereo_collapse_db >= 7.0
        and spectrum.cutoff_hz < 19800.0
    ):
        spec_discrepancy = True
        score += 35 if strict else 25
        findings.append(
            DiagnosticFinding(
                severity="WARN",
                category="不可逆圧縮痕跡",
                title="複合的な高域欠損・Joint Stereo 痕跡を検出",
                detail=(
                    f"Swiss-Cheese {fore.swiss_cheese_score:.1f}/100、高域ステレオ崩壊 "
                    f"+{stereo.hf_stereo_collapse_db:.1f} dB、カットオフ {spectrum.cutoff_hz/1000.0:.1f} kHz の複合傾向です。"
                ),
            )
        )

    # 6. Bitrate / SR discrepancy reinforcement
    dev_limit = -25.0 if strict else -40.0
    sr_discrepancy = (strict and spectrum.sr_deviation_pct <= -25.0) and (not soft_rescued)
    if (not soft_rescued and bitrate.kbps_deviation_pct <= dev_limit) or sr_discrepancy:
        spec_discrepancy = True
        if strict:
            score += max(55, int(min(72, 42 + abs(bitrate.kbps_deviation_pct) * 0.45)))
        else:
            score += 25 if score < 40 else (15 if bitrate.kbps_deviation_pct <= -55.0 else 0)
        findings.append(
            DiagnosticFinding(
                severity="ALERT" if (strict or bitrate.kbps_deviation_pct <= -55.0) else "WARN",
                category="仕様乖離",
                title=f"実効ビットレート/帯域が公称値から乖離 (kbps {bitrate.kbps_deviation_pct:+.1f}% / SR {spectrum.sr_deviation_pct:+.1f}%)",
                detail=(
                    f"公称 {bitrate.reported_kbps:.0f} kbps に対し、実効推定値は "
                    f"{bitrate.estimated_kbps:.0f} kbps です（根拠: {bitrate.bitrate_basis}）。"
                ),
            )
        )
    else:
        findings.append(
            DiagnosticFinding(
                severity="OK",
                category="ビットレート乖離",
                title=f"ビットレート乖離は軽微 ({bitrate.kbps_deviation_pct:+.1f}%)",
                detail=f"公称 {bitrate.reported_kbps:.0f} kbps / 実効推定 {bitrate.estimated_kbps:.0f} kbps。",
            )
        )

    # 7. Stereo / Dynamics supplemental diagnostics
    if stereo.is_dual_mono:
        spec_discrepancy = True
        if strict:
            score += 60
        else:
            score += 12
    _append_supplemental_findings(
        findings, metadata, dynamics, stereo, strict=strict, include_dual_mono=True
    )

    if strict and spec_discrepancy:
        score = max(score, max(35, settings.suspicious_threshold))

    fake_score = int(max(0, min(100, score)))

    # Final verdict classification
    if claims_hires:
        if soft_rescued and fake_score < settings.suspicious_threshold:
            if sr > 48000:
                verdict = Verdict.LIKELY_HIRES
                summary = (
                    f"静かなアコースティック楽曲として救済判定されました（{verdict.label_ja}）。"
                    f"自然減衰により超高域倍音は微小ですが、アップコンバート・ロスィ圧縮・ビット拡張の痕跡はなく"
                    f"真正なハイレゾ相当品質です（実効 {bitdepth.estimated_effective_bits:.1f}bit）。"
                )
            else:
                verdict = Verdict.AUTHENTIC_HIRES
                summary = (
                    f"静かなアコースティック楽曲（真正ハイレゾ相当 {metadata.sample_rate_hz/1000.0:.1f}kHz / "
                    f"実効 {bitdepth.estimated_effective_bits:.1f}bit）と判定されました。"
                )
        elif strict:
            if fake_score >= settings.suspicious_threshold:
                verdict = Verdict.FAKE_HIRES
                if fore.resampled_44k_to_48k_detected and not bit_suspicious:
                    summary = (
                        f"仕様乖離（フェイクスコア {fake_score}/100）: 不可逆圧縮（Opus等）ではなく、"
                        f"44.1kHzロスレスマスターの48kHzリサンプル（実測帯域 {spectrum.cutoff_hz/1000.0:.1f}kHz）です。"
                    )
                else:
                    summary = (
                        f"フェイクハイレゾと診断されました（フェイク度 {fake_score}/100）。"
                        f"自称 {metadata.sample_rate_hz/1000.0:.1f}kHz/{metadata.reported_bit_depth}bit に対し、"
                        f"中身は実効 {bitdepth.estimated_effective_bits:.1f}bit / {spectrum.effective_sr_hz/1000.0:.1f}kHz "
                        f"({bitrate.estimated_kbps:.0f}kbps) であり仕様乖離が検出されました。"
                    )
            else:
                verdict = Verdict.AUTHENTIC_HIRES
                summary = (
                    f"真正なハイレゾ音源と判定されました（実効 {bitdepth.estimated_effective_bits:.1f}bit / "
                    f"帯域 {spectrum.cutoff_hz/1000.0:.1f}kHz / {bitrate.estimated_kbps:.0f}kbps）。"
                )
        elif fake_score >= settings.fake_threshold:
            verdict = Verdict.FAKE_HIRES
            summary = (
                f"フェイクハイレゾと診断されました（フェイク度 {fake_score}/100）。"
                f"公称 {metadata.sample_rate_hz/1000.0:.1f}kHz/{metadata.reported_bit_depth}bit に対し、"
                f"実効帯域・ビット精度（推定 {bitdepth.estimated_effective_bits:.1f}bit / {bitrate.estimated_kbps:.0f}kbps）が大幅に不足しています。"
            )
        elif fake_score >= settings.suspicious_threshold:
            verdict = Verdict.SUSPICIOUS
            summary = (
                f"アップコンバートまたは低ビット拡張の疑いがあります（フェイク度 {fake_score}/100）。"
                "詳細スペクトラムとビット深度パネルを確認してください。"
            )
        elif fake_score >= 15:
            verdict = Verdict.LIKELY_HIRES
            summary = (
                f"概ね真正なハイレゾ音源です（フェイク度 {fake_score}/100）。一部に軽微な留意点があります。"
            )
        else:
            verdict = Verdict.AUTHENTIC_HIRES
            summary = (
                f"真正なハイレゾ音源と判定されました（実効 {bitdepth.estimated_effective_bits:.1f}bit / "
                f"帯域 {spectrum.cutoff_hz/1000.0:.1f}kHz / {bitrate.estimated_kbps:.0f}kbps）。"
            )
    else:
        if strict and fake_score >= settings.suspicious_threshold:
            verdict = Verdict.FAKE_SPEC
            if fore.resampled_44k_to_48k_detected and not bit_suspicious:
                summary = (
                    f"仕様乖離（フェイク度 {fake_score}/100）: 不可逆圧縮（Opus等）ではなく、"
                    f"44.1kHzロスレスマスターの48kHzリサンプルです。"
                )
            else:
                summary = (
                    f"フェイク（仕様乖離）と診断されました（フェイク度 {fake_score}/100）。"
                    "公称スペックと実際の信号内容に乖離が検出されました。"
                )
        elif fake_score >= settings.fake_threshold:
            verdict = Verdict.SUSPICIOUS
            summary = (
                f"CD相当以下のロスレス音源ですが、帯域・ビット精度に異常が検出されました（フェイク度 {fake_score}/100）。"
            )
        else:
            verdict = Verdict.AUTHENTIC_CD
            summary = (
                f"仕様通りの真正ロスレス音源です（{metadata.sample_rate_hz/1000.0:.1f}kHz / "
                f"{bitdepth.estimated_effective_bits:.1f}bit / {bitrate.estimated_kbps:.0f}kbps）。"
            )

    return _finalize_diagnosis(
        metadata=metadata,
        spectrum=spectrum,
        bitdepth=bitdepth,
        bitrate=bitrate,
        dynamics=dynamics,
        stereo=stereo,
        forensics=fore,
        verdict=verdict,
        fake_score=fake_score,
        claims_hires=claims_hires,
        summary=summary,
        findings=findings,
    )
