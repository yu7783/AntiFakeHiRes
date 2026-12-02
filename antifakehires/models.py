"""Data models for AntiFakeHiRes."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np


class Verdict(str, Enum):
    """Diagnosis classification for an analyzed audio file."""

    AUTHENTIC_HIRES = "AUTHENTIC_HIRES"
    LIKELY_HIRES = "LIKELY_HIRES"
    SUSPICIOUS = "SUSPICIOUS"
    FAKE_HIRES = "FAKE_HIRES"
    FAKE_SPEC = "FAKE_SPEC"
    LOSSY_TRANSCODE = "LOSSY_TRANSCODE"
    AUTHENTIC_CD = "AUTHENTIC_CD"
    LOSSY_NATIVE = "LOSSY_NATIVE"

    @property
    def label_ja(self) -> str:
        return {
            Verdict.AUTHENTIC_HIRES: "真正ハイレゾ",
            Verdict.LIKELY_HIRES: "ハイレゾ相当 (概ね真正)",
            Verdict.SUSPICIOUS: "要確認 (疑惑あり)",
            Verdict.FAKE_HIRES: "フェイクハイレゾ",
            Verdict.FAKE_SPEC: "フェイク (仕様乖離)",
            Verdict.LOSSY_TRANSCODE: "不可逆圧縮トランスコード",
            Verdict.AUTHENTIC_CD: "真正ロスレス (CD品質)",
            Verdict.LOSSY_NATIVE: "通常ロスィ音源",
        }[self]

    @property
    def color_hex(self) -> str:
        return {
            Verdict.AUTHENTIC_HIRES: "#22c55e",
            Verdict.LIKELY_HIRES: "#84cc16",
            Verdict.SUSPICIOUS: "#f59e0b",
            Verdict.FAKE_HIRES: "#ef4444",
            Verdict.FAKE_SPEC: "#ef4444",
            Verdict.LOSSY_TRANSCODE: "#a855f7",
            Verdict.AUTHENTIC_CD: "#3b82f6",
            Verdict.LOSSY_NATIVE: "#64748b",
        }[self]


@dataclass
class AppSettings:
    """User-configurable application settings."""

    fft_size: int = 8192
    worker_threads: int = field(default_factory=lambda: min(max(2, os.cpu_count() or 4), 16))
    auto_hardware_tuning: bool = True
    use_multiprocess: bool = True
    use_gpu_acceleration: bool = True
    fast_mode_for_long_files: bool = True
    full_analysis_max_sec: float = 600.0
    recursive_folder_scan: bool = True

    hires_definition: str = "standard"  # "standard" (>48kHz or >16bit) or "jas" (>=96kHz and >=24bit)
    strict_fake_policy: bool = True
    fake_threshold: int = 60
    suspicious_threshold: int = 30
    cutoff_floor_offset_db: float = 10.0

    default_colormap: str = "Inferno"
    default_db_floor: float = -120.0
    default_freq_scale: str = "Linear"  # "Linear" or "Log"
    show_guide_lines: bool = True

    ai_export_detail_level: str = "compact"  # "compact", "flagged_only", or "full"
    ai_max_chars_per_file: int = 40000  # 0 disables splitting

    ffmpeg_path: str = ""
    ffprobe_path: str = ""


@dataclass
class FileMetadata:
    """Metadata extracted from the container, tags, and stream headers."""

    file_path: str
    file_name: str
    file_size_bytes: int
    container_format: str
    codec_name: str
    codec_long_name: str
    is_lossless_codec: bool
    is_uncompressed_pcm: bool
    is_float_pcm: bool
    is_dsd: bool
    has_exact_int_pcm: bool

    duration_sec: float
    sample_rate_hz: int
    analysis_sample_rate_hz: int
    channels: int
    channel_layout: str
    reported_bit_depth: int
    reported_kbps: float
    nominal_pcm_kbps: float
    encoder_tool: str = ""
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class SpectrumMetrics:
    """Spectral, cutoff, and ultrasonic forensic results."""

    fft_size: int
    sample_rate_hz: int
    nyquist_hz: float
    freqs_hz: np.ndarray  # shape (F_bins,)
    avg_db: np.ndarray  # shape (F_bins,)
    p95_db: np.ndarray  # shape (F_bins,)
    peak_db: np.ndarray  # shape (F_bins,)

    spec_times_sec: np.ndarray  # shape (T_cols,)
    spec_freqs_hz: np.ndarray  # shape (F_rows,)
    spec_matrix_db: np.ndarray  # shape (F_rows, T_cols), float32

    audible_ref_db: float
    high_freq_floor_db: float
    cutoff_hz: float
    effective_sr_hz: int
    sr_deviation_pct: float
    brickwall_slope_db_per_khz: float
    has_sharp_brickwall: bool

    ultrasonic_energy_dbfs: float
    ultrasonic_p95_dbfs: float
    ultrasonic_snr_db: float
    ultrasonic_temporal_corr: float
    mirror_aliasing_score: float
    ultrasonic_noise_shaping_slope_db_per_oct: float

    band_energy_dbfs: Dict[str, float] = field(default_factory=dict)
    spectral_hole_ratio: float = 0.0
    sfb21_drop_db: float = 0.0
    hf_active_density: float = 0.0
    non_silent_frames: int = 0


@dataclass
class BitDepthMetrics:
    """Bit-depth forensic measurements and deviation from reported header."""

    reported_bits: int
    has_exact_int_pcm: bool
    active_bits: int
    zero_padded_lsb_count: int
    bit_p1: List[float]  # 32 elements: bit 0 (MSB) to bit 31 (LSB)
    bit_transition_rate: List[float]  # 32 elements

    grid_bits_fs: Optional[float]
    grid_bits_rel: Optional[float]
    scaled_quantization_detected: bool
    dithered_16bit_suspected: bool

    noise_floor_dbfs: float
    dynamic_enob: float
    estimated_effective_bits: float
    bit_deviation: float
    bit_deviation_pct: float
    bit_depth_summary: str
    bit_entropy: List[float] = field(default_factory=list)
    mode_step_bits: Optional[float] = None
    dither_type: str = "Unknown"
    lsb_mean_entropy: float = 1.0
    sparse_lsb_detected: bool = False


@dataclass
class BitrateMetrics:
    """Effective bitrate estimation and deviation from reported bitrate."""

    reported_kbps: float
    nominal_pcm_kbps: float
    effective_pcm_kbps: float
    estimated_kbps: float
    kbps_deviation: float
    kbps_deviation_pct: float

    is_lossy_source: bool
    lossy_transcode_prob: float  # 0..100
    estimated_lossy_tier_kbps: Optional[float]
    bitrate_basis: str


@dataclass
class DynamicsMetrics:
    """Loudness, dynamic range, and waveform integrity metrics."""

    sample_peak_dbfs: float
    true_peak_dbtp: float
    integrated_rms_dbfs: float
    approx_lufs: float
    crest_factor_db: float
    dr_score_db: float
    clipped_samples: int
    clipped_runs: int
    clipped_ratio_pct: float
    dc_offset_pct: List[float] = field(default_factory=list)
    is_silent: bool = False
    momentary_max_lufs: float = -160.0
    short_term_max_lufs: float = -160.0
    lra_lu: float = 0.0
    isp_overshoot_db: float = 0.0


@dataclass
class StereoMetrics:
    """Stereo correlation and Mid/Side balance metrics."""

    channels: int
    correlation: float
    mid_rms_dbfs: float
    side_rms_dbfs: float
    mid_side_diff_db: float
    lr_balance_db: float
    stereo_width: float
    is_dual_mono: bool
    low_corr: float = 0.0
    mid_corr: float = 0.0
    high_corr: float = 0.0
    hf_stereo_collapse_db: float = 0.0


@dataclass
class AdvancedForensicsMetrics:
    """Deep DSP forensic indicators for codec fingerprinting, exciter, and temporal consistency."""

    suspected_codec: str = "None (Lossless)"
    lossy_fingerprint_score: float = 0.0
    swiss_cheese_score: float = 0.0
    passband_edge_hz: float = 0.0
    stopband_start_hz: float = 0.0
    transition_width_hz: float = 0.0
    detected_origin_sr_hz: int = 0

    seam_discontinuity_db: float = 0.0
    audible_spectral_flatness: float = 0.0
    ultrasonic_spectral_flatness: float = 0.0
    ultrasonic_flatness_jump: float = 0.0
    exciter_score: float = 0.0
    exciter_suspected: bool = False

    spectral_centroid_hz: float = 0.0
    spectral_rolloff_85_hz: float = 0.0
    spectral_rolloff_95_hz: float = 0.0
    transient_pre_ring_ratio: float = 0.0

    segment_times_sec: List[float] = field(default_factory=list)
    segment_cutoffs_hz: List[float] = field(default_factory=list)
    segment_ultrasonic_db: List[float] = field(default_factory=list)
    segment_rms_db: List[float] = field(default_factory=list)
    cutoff_stability_hz: float = 0.0
    ultrasonic_active_ratio_pct: float = 0.0
    temporal_inconsistency_detected: bool = False

    opus_20k_cliff_db: float = 0.0
    cd44_22k_cliff_db: float = 0.0
    resampled_44k_to_48k_detected: bool = False
    is_soft_acoustic_profile: bool = False
    soft_acoustic_reason: str = ""


@dataclass
class DiagnosticFinding:
    """Single forensic finding contributing to the final verdict."""

    severity: str  # "ALERT", "WARN", "INFO", "OK"
    category: str
    title: str
    detail: str


@dataclass
class DiagnosisResult:
    """Final fake Hi-Res diagnosis and forensic explanation."""

    verdict: Verdict
    fake_score: int  # 0..100
    confidence: str  # "High", "Medium", "Low"
    claims_hires: bool
    summary: str
    findings: List[DiagnosticFinding] = field(default_factory=list)
    hires_score: int = 0  # 0..10000
    hires_grade: str = "F"
    hires_score_breakdown: Dict[str, int] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    """Complete analysis output for one audio file."""

    metadata: FileMetadata
    spectrum: SpectrumMetrics
    bitdepth: BitDepthMetrics
    bitrate: BitrateMetrics
    dynamics: DynamicsMetrics
    stereo: StereoMetrics
    diagnosis: DiagnosisResult
    analyzed_duration_sec: float
    analysis_time_sec: float
    used_fast_sampling: bool
    forensics: AdvancedForensicsMetrics = field(default_factory=AdvancedForensicsMetrics)
