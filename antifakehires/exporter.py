"""Export analysis reports to CSV (UTF-8-BOM) and JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List

from .exporters import (
    AiExportResult,
    estimate_tokens,
    export_for_ai,
    export_for_ai_bundle,
    export_for_analyst,
    export_for_excel,
    preview_ai_export,
)
from .models import AnalysisReport

__all__ = [
    "AiExportResult",
    "estimate_tokens",
    "export_csv",
    "export_json",
    "export_for_excel",
    "export_for_ai",
    "export_for_ai_bundle",
    "preview_ai_export",
    "export_for_analyst",
]


def export_csv(reports: List[AnalysisReport], output_path: str | Path) -> Path:
    """Write a summary CSV of all reports with UTF-8 BOM for Windows Excel compatibility."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    headers = [
        "ファイル名",
        "ファイルパス",
        "診断結果",
        "フェイクスコア",
        "HiRes Score",
        "HiRes Rank",
        "信頼度",
        "コンテナ",
        "コーデック",
        "長さ(秒)",
        "チャンネル数",
        "公称SR(Hz)",
        "推定実効SR(Hz)",
        "実測カットオフ(Hz)",
        "SR乖離(%)",
        "公称bit",
        "アクティブbit",
        "動的ENOB(bit)",
        "推定実効bit",
        "bit乖離(bit)",
        "bit乖離(%)",
        "公称kbps",
        "推定実効kbps",
        "kbps乖離(kbps)",
        "kbps乖離(%)",
        "ロスィ由来確率(%)",
        "サンプルピーク(dBFS)",
        "TruePeak(dBTP)",
        "統合RMS(dBFS)",
        "近似LUFS",
        "DR(dB)",
        "ステレオ相関",
        "デュアルモノ",
        "ミラーエイリアススコア",
        "診断サマリー",
    ]

    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in reports:
            m = r.metadata
            s = r.spectrum
            b = r.bitdepth
            br = r.bitrate
            d = r.dynamics
            st = r.stereo
            dg = r.diagnosis
            writer.writerow(
                [
                    m.file_name,
                    m.file_path,
                    dg.verdict.label_ja,
                    dg.fake_score,
                    dg.hires_score,
                    dg.hires_grade,
                    dg.confidence,
                    m.container_format,
                    m.codec_name,
                    f"{m.duration_sec:.2f}",
                    m.channels,
                    m.sample_rate_hz,
                    s.effective_sr_hz,
                    f"{s.cutoff_hz:.1f}",
                    f"{s.sr_deviation_pct:+.1f}",
                    m.reported_bit_depth,
                    b.active_bits,
                    f"{b.dynamic_enob:.2f}",
                    f"{b.estimated_effective_bits:.1f}",
                    f"{b.bit_deviation:+.1f}",
                    f"{b.bit_deviation_pct:+.1f}",
                    f"{br.reported_kbps:.1f}",
                    f"{br.estimated_kbps:.1f}",
                    f"{br.kbps_deviation:+.1f}",
                    f"{br.kbps_deviation_pct:+.1f}",
                    f"{br.lossy_transcode_prob:.1f}",
                    f"{d.sample_peak_dbfs:.2f}",
                    f"{d.true_peak_dbtp:.2f}",
                    f"{d.integrated_rms_dbfs:.2f}",
                    f"{d.approx_lufs:.2f}",
                    f"{d.dr_score_db:.2f}",
                    f"{st.correlation:.4f}",
                    "Yes" if st.is_dual_mono else "No",
                    f"{s.mirror_aliasing_score:.3f}",
                    dg.summary,
                ]
            )
    return target


def export_json(reports: List[AnalysisReport], output_path: str | Path) -> Path:
    """Write detailed structured JSON of all reports (excluding huge raw spectrogram matrices)."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = []
    for r in reports:
        payload.append(
            {
                "file": {
                    "name": r.metadata.file_name,
                    "path": r.metadata.file_path,
                    "size_bytes": r.metadata.file_size_bytes,
                    "container": r.metadata.container_format,
                    "codec": r.metadata.codec_name,
                    "duration_sec": round(r.metadata.duration_sec, 3),
                    "sample_rate_hz": r.metadata.sample_rate_hz,
                    "channels": r.metadata.channels,
                    "reported_bit_depth": r.metadata.reported_bit_depth,
                    "reported_kbps": round(r.metadata.reported_kbps, 2),
                    "encoder_tool": r.metadata.encoder_tool,
                    "tags": r.metadata.tags,
                },
                "diagnosis": {
                    "verdict": r.diagnosis.verdict.value,
                    "verdict_ja": r.diagnosis.verdict.label_ja,
                    "fake_score": r.diagnosis.fake_score,
                    "hires_score": r.diagnosis.hires_score,
                    "hires_grade": r.diagnosis.hires_grade,
                    "hires_score_breakdown": r.diagnosis.hires_score_breakdown,
                    "confidence": r.diagnosis.confidence,
                    "claims_hires": r.diagnosis.claims_hires,
                    "summary": r.diagnosis.summary,
                    "findings": [
                        {
                            "severity": f.severity,
                            "category": f.category,
                            "title": f.title,
                            "detail": f.detail,
                        }
                        for f in r.diagnosis.findings
                    ],
                },
                "spectrum": {
                    "fft_size": r.spectrum.fft_size,
                    "cutoff_hz": round(r.spectrum.cutoff_hz, 1),
                    "effective_sr_hz": r.spectrum.effective_sr_hz,
                    "sr_deviation_pct": round(r.spectrum.sr_deviation_pct, 2),
                    "brickwall_slope_db_per_khz": round(r.spectrum.brickwall_slope_db_per_khz, 2),
                    "has_sharp_brickwall": r.spectrum.has_sharp_brickwall,
                    "ultrasonic_energy_dbfs": round(r.spectrum.ultrasonic_energy_dbfs, 2),
                    "ultrasonic_snr_db": round(r.spectrum.ultrasonic_snr_db, 2),
                    "ultrasonic_temporal_corr": round(r.spectrum.ultrasonic_temporal_corr, 3),
                    "mirror_aliasing_score": round(r.spectrum.mirror_aliasing_score, 3),
                    "band_energy_dbfs": {
                        k: round(v, 2) for k, v in r.spectrum.band_energy_dbfs.items()
                    },
                },
                "bitdepth": {
                    "reported_bits": r.bitdepth.reported_bits,
                    "active_bits": r.bitdepth.active_bits,
                    "zero_padded_lsb_count": r.bitdepth.zero_padded_lsb_count,
                    "grid_bits_fs": round(r.bitdepth.grid_bits_fs, 2)
                    if r.bitdepth.grid_bits_fs is not None
                    else None,
                    "grid_bits_rel": round(r.bitdepth.grid_bits_rel, 2)
                    if r.bitdepth.grid_bits_rel is not None
                    else None,
                    "scaled_quantization_detected": r.bitdepth.scaled_quantization_detected,
                    "dithered_16bit_suspected": r.bitdepth.dithered_16bit_suspected,
                    "noise_floor_dbfs": round(r.bitdepth.noise_floor_dbfs, 2),
                    "dynamic_enob": round(r.bitdepth.dynamic_enob, 2),
                    "estimated_effective_bits": round(r.bitdepth.estimated_effective_bits, 2),
                    "bit_deviation": round(r.bitdepth.bit_deviation, 2),
                    "bit_deviation_pct": round(r.bitdepth.bit_deviation_pct, 2),
                    "summary": r.bitdepth.bit_depth_summary,
                },
                "bitrate": {
                    "reported_kbps": round(r.bitrate.reported_kbps, 2),
                    "nominal_pcm_kbps": round(r.bitrate.nominal_pcm_kbps, 2),
                    "effective_pcm_kbps": round(r.bitrate.effective_pcm_kbps, 2),
                    "estimated_kbps": round(r.bitrate.estimated_kbps, 2),
                    "kbps_deviation": round(r.bitrate.kbps_deviation, 2),
                    "kbps_deviation_pct": round(r.bitrate.kbps_deviation_pct, 2),
                    "is_lossy_source": r.bitrate.is_lossy_source,
                    "lossy_transcode_prob": round(r.bitrate.lossy_transcode_prob, 1),
                    "basis": r.bitrate.bitrate_basis,
                },
                "dynamics": {
                    "sample_peak_dbfs": round(r.dynamics.sample_peak_dbfs, 2),
                    "true_peak_dbtp": round(r.dynamics.true_peak_dbtp, 2),
                    "integrated_rms_dbfs": round(r.dynamics.integrated_rms_dbfs, 2),
                    "approx_lufs": round(r.dynamics.approx_lufs, 2),
                    "crest_factor_db": round(r.dynamics.crest_factor_db, 2),
                    "dr_score_db": round(r.dynamics.dr_score_db, 2),
                    "clipped_samples": r.dynamics.clipped_samples,
                    "clipped_runs": r.dynamics.clipped_runs,
                    "clipped_ratio_pct": round(r.dynamics.clipped_ratio_pct, 4),
                    "dc_offset_pct": [round(x, 4) for x in r.dynamics.dc_offset_pct],
                },
                "stereo": {
                    "channels": r.stereo.channels,
                    "correlation": round(r.stereo.correlation, 4),
                    "mid_rms_dbfs": round(r.stereo.mid_rms_dbfs, 2),
                    "side_rms_dbfs": round(r.stereo.side_rms_dbfs, 2),
                    "mid_side_diff_db": round(r.stereo.mid_side_diff_db, 2),
                    "lr_balance_db": round(r.stereo.lr_balance_db, 2),
                    "stereo_width": round(r.stereo.stereo_width, 3),
                    "is_dual_mono": r.stereo.is_dual_mono,
                },
            }
        )

    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target
