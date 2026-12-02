"""Streaming STFT spectrum, cutoff detection, and ultrasonic forensics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft as scipy_rfft
from scipy.ndimage import median_filter
from scipy.signal.windows import hann

from ..models import AppSettings, SpectrumMetrics


STANDARD_SAMPLE_RATES = [
    16000,
    22050,
    32000,
    44100,
    48000,
    88200,
    96000,
    176400,
    192000,
    384000,
]


def _snap_effective_sample_rate(cutoff_hz: float, reported_sr: int) -> int:
    if cutoff_hz <= 0.0:
        return min(reported_sr, 16000)
    # Use slight tolerance above half-Nyquist for filter transition bands
    if cutoff_hz <= 8500:
        eff = 16000
    elif cutoff_hz <= 11500:
        eff = 22050
    elif cutoff_hz <= 16500:
        eff = 32000
    elif cutoff_hz <= 22300:
        eff = 44100
    elif cutoff_hz <= 24500:
        eff = 48000
    elif cutoff_hz <= 44800:
        eff = 88200
    elif cutoff_hz <= 49000:
        eff = 96000
    elif cutoff_hz <= 89500:
        eff = 176400
    elif cutoff_hz <= 98000:
        eff = 192000
    else:
        eff = 384000
    return min(reported_sr, eff)


class SpectrumAccumulator:
    """Single-pass streaming STFT analyzer."""

    def __init__(
        self,
        sample_rate_hz: int,
        settings: AppSettings,
        max_spec_cols: int = 640,
        max_spec_rows: int = 512,
        reservoir_size: int = 400,
        fft_workers: int = 1,
        use_cuda: bool = False,
    ) -> None:
        self.sr = int(sample_rate_hz)
        self.nyquist = self.sr / 2.0
        self.settings = settings
        self.fft_workers = max(1, int(fft_workers))
        self.use_cuda = bool(use_cuda)
        self._torch = None
        self._win_torch = None
        if self.use_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    self._torch = torch
                else:
                    self.use_cuda = False
            except Exception:
                self.use_cuda = False

        nfft = int(settings.fft_size)
        if self.sr <= 24000:
            nfft = min(nfft, 4096)
        self.nfft = nfft
        self.hop = nfft // 2

        self.window = hann(nfft, sym=False).astype(np.float32)
        self.win_sum = float(np.sum(self.window))
        self.freqs_hz = np.fft.rfftfreq(nfft, d=1.0 / self.sr)
        self.n_bins = len(self.freqs_hz)
        if self._torch is not None:
            self._win_torch = self._torch.from_numpy(self.window).to("cuda")

        # Scaling to dBFS: full-scale sine wave peaks at 0 dBFS
        scale = np.full(self.n_bins, 2.0 / self.win_sum, dtype=np.float64)
        scale[0] = 1.0 / self.win_sum
        if nfft % 2 == 0:
            scale[-1] = 1.0 / self.win_sum
        self.scale_sq = scale ** 2
        self.scale_sq32 = self.scale_sq.astype(np.float32)

        # Frequency downsampling buckets for spectrogram matrix
        self.spec_rows = min(max_spec_rows, self.n_bins)
        bin_edges = np.linspace(0, self.n_bins, self.spec_rows + 1, dtype=int)
        self._row_starts = bin_edges[:-1]
        self._row_slices: List[Tuple[int, int]] = [
            (int(bin_edges[i]), max(int(bin_edges[i]) + 1, int(bin_edges[i + 1])))
            for i in range(self.spec_rows)
        ]
        self.spec_freqs_hz = np.array(
            [0.5 * (self.freqs_hz[a] + self.freqs_hz[b - 1]) for a, b in self._row_slices],
            dtype=np.float32,
        )

        # Accumulators
        self._sum_pow = np.zeros(self.n_bins, dtype=np.float64)
        self._max_pow = np.full(self.n_bins, 1e-16, dtype=np.float64)
        self._total_frames = 0
        self._non_silent_frames = 0

        # Parseval subband stereo cross-spectrum accumulators
        self._st_lr = np.zeros(self.n_bins, dtype=np.float64)
        self._st_l2 = np.zeros(self.n_bins, dtype=np.float64)
        self._st_r2 = np.zeros(self.n_bins, dtype=np.float64)
        self._st_frames = 0

        # Reservoir of non-silent frames in dB for p95, temporal corr, lossy holes
        self._reservoir_cap = reservoir_size
        self._reservoir_db = np.empty((reservoir_size, self.n_bins), dtype=np.float32)
        self._reservoir_count = 0
        self._rng = np.random.default_rng(42)

        # Streaming spectrogram pyramid
        self._max_cols = max_spec_cols
        self._col_stride = 1
        self._pending_frames: List[np.ndarray] = []
        self._spec_cols: List[np.ndarray] = []
        self._spec_times: List[float] = []

        self._tail: Optional[np.ndarray] = None
        self._total_samples_seen = 0

    def update(self, float_chunk: np.ndarray) -> None:
        if len(float_chunk) == 0:
            return
        chunk32 = np.asarray(float_chunk, dtype=np.float32)
        if self._tail is not None and len(self._tail) > 0:
            buf = np.concatenate([self._tail, chunk32], axis=0)
        else:
            buf = chunk32

        n_samples = len(buf)
        if n_samples < self.nfft:
            self._tail = buf.copy()
            return

        # Zero-copy sliding window view: shape (N_windows, C, nfft)
        view = sliding_window_view(buf, self.nfft, axis=0)
        frames_cf = view[:: self.hop]  # (B, C, nfft)
        n_batch = frames_cf.shape[0]
        if n_batch == 0:
            self._tail = buf.copy()
            return

        base_sample = self._total_samples_seen - (len(self._tail) if self._tail is not None else 0)
        last_consumed = n_batch * self.hop
        self._tail = buf[last_consumed:].copy()
        self._total_samples_seen += len(chunk32)

        frame_times = (
            base_sample + (np.arange(n_batch, dtype=np.float64) * self.hop) + (self.nfft // 2)
        ) / float(self.sr)

        if self._torch is not None and self._win_torch is not None:
            t_in = self._torch.from_numpy(np.ascontiguousarray(frames_cf)).to("cuda")
            t_win = t_in * self._win_torch
            t_spec = self._torch.fft.rfft(t_win, dim=2)
            spec = t_spec.cpu().numpy()
            frame_rms = np.sqrt(
                float(1.0) * (t_in.pow(2).mean(dim=(1, 2)).cpu().numpy()) + 1e-24
            )
        else:
            win_frames = frames_cf * self.window[None, None, :]
            spec = scipy_rfft(win_frames, axis=2, workers=self.fft_workers)
            frame_rms = np.sqrt(np.mean(frames_cf * frames_cf, axis=(1, 2)) + 1e-24)

        # Mean power across channels -> shape (B, n_bins)
        pow_spec = np.mean(spec.real ** 2 + spec.imag ** 2, axis=1) * self.scale_sq32[None, :]
        frame_rms_db = 20.0 * np.log10(frame_rms)

        self._sum_pow += np.sum(pow_spec, axis=0, dtype=np.float64)
        self._max_pow = np.maximum(self._max_pow, np.max(pow_spec, axis=0))
        self._total_frames += n_batch

        # Parseval subband stereo cross-spectrum accumulation
        if spec.shape[1] >= 2:
            xl = spec[:, 0, :]
            xr = spec[:, 1, :]
            self._st_lr += np.sum(xl.real * xr.real + xl.imag * xr.imag, axis=0, dtype=np.float64)
            self._st_l2 += np.sum(xl.real ** 2 + xl.imag ** 2, axis=0, dtype=np.float64)
            self._st_r2 += np.sum(xr.real ** 2 + xr.imag ** 2, axis=0, dtype=np.float64)
            self._st_frames += n_batch

        pow_db = 10.0 * np.log10(np.maximum(pow_spec, np.float32(1e-16)))

        # Reservoir sampling for non-silent frames
        ns_indices = np.where(frame_rms_db > -110.0)[0]
        for i in ns_indices:
            self._non_silent_frames += 1
            idx = self._non_silent_frames - 1
            if idx < self._reservoir_cap:
                self._reservoir_db[idx] = pow_db[i]
                self._reservoir_count = idx + 1
            else:
                j = int(self._rng.integers(0, self._non_silent_frames))
                if j < self._reservoir_cap:
                    self._reservoir_db[j] = pow_db[i]

        # Vectorized spectrogram frequency reduction
        row_max = np.maximum.reduceat(pow_db, self._row_starts, axis=1)
        for i in range(n_batch):
            self._append_spec_col(row_max[i], float(frame_times[i]))

    def get_subband_stereo_metrics(self) -> Dict[str, float]:
        """Compute 3-band correlation and HF stereo collapse via Parseval's theorem."""
        if self._st_frames == 0:
            return {}

        nyq = self.nyquist

        def _corr_for(f0: float, f1: float) -> float:
            mask = (self.freqs_hz >= f0) & (self.freqs_hz <= min(f1, 0.94 * nyq))
            if not np.any(mask):
                return 1.0
            l2 = float(np.sum(self._st_l2[mask]))
            r2 = float(np.sum(self._st_r2[mask]))
            lr = float(np.sum(self._st_lr[mask]))
            denom = np.sqrt(max(1e-24, l2 * r2))
            return float(np.clip(lr / denom, -1.0, 1.0)) if denom > 1e-18 else 1.0

        low_c = _corr_for(20.0, min(250.0, 0.45 * nyq))
        mid_c = _corr_for(250.0, min(4000.0, 0.85 * nyq))
        high_c = _corr_for(min(10000.0, 0.70 * nyq), min(18000.0, 0.92 * nyq))

        def _ms_diff(f0: float, f1: float) -> Optional[Tuple[float, float]]:
            mask = (self.freqs_hz >= f0) & (self.freqs_hz <= min(f1, 0.94 * nyq))
            if not np.any(mask):
                return None
            l2 = float(np.sum(self._st_l2[mask]))
            r2 = float(np.sum(self._st_r2[mask]))
            lr = float(np.sum(self._st_lr[mask]))
            mid2 = max(1e-24, 0.25 * (l2 + r2 + 2.0 * lr))
            side2 = max(1e-24, 0.25 * (l2 + r2 - 2.0 * lr))
            return mid2, float(10.0 * np.log10(mid2 / side2))

        hf_collapse = 0.0
        ms_mid = _ms_diff(1000.0, min(6000.0, 0.85 * nyq))
        ms_hf = _ms_diff(min(12000.0, 0.75 * nyq), min(18000.0, 0.92 * nyq))
        if ms_mid is not None and ms_hf is not None:
            # Ensure HF band actually has meaningful energy compared to mid band
            if ms_hf[0] > ms_mid[0] * 1e-5:
                hf_collapse = float(max(0.0, ms_hf[1] - ms_mid[1]))

        return {
            "low_corr": low_c,
            "mid_corr": mid_c,
            "high_corr": high_c,
            "hf_stereo_collapse_db": hf_collapse,
        }

    def _append_spec_col(self, col_vec: np.ndarray, t_sec: float) -> None:
        self._pending_frames.append(col_vec)
        if len(self._pending_frames) < self._col_stride:
            return
        merged = np.max(np.stack(self._pending_frames, axis=0), axis=0)
        self._pending_frames.clear()
        self._spec_cols.append(merged)
        self._spec_times.append(t_sec)

        if len(self._spec_cols) >= self._max_cols:
            # Compact by factor 2 (max pooling preserves peaks & brickwall detail)
            new_cols: List[np.ndarray] = []
            new_times: List[float] = []
            for k in range(0, len(self._spec_cols) - 1, 2):
                new_cols.append(np.maximum(self._spec_cols[k], self._spec_cols[k + 1]))
                new_times.append(0.5 * (self._spec_times[k] + self._spec_times[k + 1]))
            self._spec_cols = new_cols
            self._spec_times = new_times
            self._col_stride *= 2

    def finalize(self, reported_sr_hz: int) -> SpectrumMetrics:
        if self._pending_frames:
            merged = np.max(np.stack(self._pending_frames, axis=0), axis=0)
            self._pending_frames.clear()
            self._spec_cols.append(merged)
            self._spec_times.append(
                (self._total_samples_seen / float(self.sr)) if self.sr > 0 else 0.0
            )

        if self._total_frames == 0:
            zeros = np.full(self.n_bins, -160.0, dtype=np.float32)
            mat = np.full((self.spec_rows, 1), -160.0, dtype=np.float32)
            return SpectrumMetrics(
                fft_size=self.nfft,
                sample_rate_hz=self.sr,
                nyquist_hz=self.nyquist,
                freqs_hz=self.freqs_hz.astype(np.float32),
                avg_db=zeros,
                p95_db=zeros,
                peak_db=zeros,
                spec_times_sec=np.array([0.0], dtype=np.float32),
                spec_freqs_hz=self.spec_freqs_hz,
                spec_matrix_db=mat,
                audible_ref_db=-160.0,
                high_freq_floor_db=-160.0,
                cutoff_hz=0.0,
                effective_sr_hz=min(reported_sr_hz, 16000),
                sr_deviation_pct=-100.0 if reported_sr_hz > 0 else 0.0,
                brickwall_slope_db_per_khz=0.0,
                has_sharp_brickwall=False,
                ultrasonic_energy_dbfs=-160.0,
                ultrasonic_p95_dbfs=-160.0,
                ultrasonic_snr_db=0.0,
                ultrasonic_temporal_corr=0.0,
                mirror_aliasing_score=0.0,
                ultrasonic_noise_shaping_slope_db_per_oct=0.0,
                band_energy_dbfs={},
                spectral_hole_ratio=0.0,
                sfb21_drop_db=0.0,
                hf_active_density=0.0,
                non_silent_frames=0,
            )

        avg_pow = self._sum_pow / float(self._total_frames)
        avg_db = (10.0 * np.log10(np.maximum(avg_pow, 1e-16))).astype(np.float32)
        peak_db = (10.0 * np.log10(np.maximum(self._max_pow, 1e-16))).astype(np.float32)

        if self._reservoir_count > 0:
            res = self._reservoir_db[: self._reservoir_count]
            p95_db = np.percentile(res, 95, axis=0).astype(np.float32)
        else:
            res = None
            p95_db = avg_db.copy()

        if self._spec_cols:
            spec_mat = np.stack(self._spec_cols, axis=1).astype(np.float32)  # (rows, cols)
            spec_times = np.array(self._spec_times, dtype=np.float32)
        else:
            spec_mat = np.full((self.spec_rows, 1), -160.0, dtype=np.float32)
            spec_times = np.array([0.0], dtype=np.float32)

        df = float(self.freqs_hz[1] - self.freqs_hz[0]) if self.n_bins > 1 else 1.0
        smooth_bins = max(3, int(round(200.0 / df)) | 1)
        p95_smooth = median_filter(p95_db, size=smooth_bins, mode="nearest")

        # Audible reference level
        ref_mask = (self.freqs_hz >= 1000.0) & (self.freqs_hz <= min(10000.0, 0.85 * self.nyquist))
        if not np.any(ref_mask):
            ref_mask = (self.freqs_hz >= 200.0) & (self.freqs_hz <= 0.85 * self.nyquist)
        audible_ref_db = float(np.median(p95_smooth[ref_mask])) if np.any(ref_mask) else -120.0

        # High-frequency / ultrasonic floor estimate
        if self.nyquist > 28000.0:
            floor_mask = (self.freqs_hz >= 26000.0) & (self.freqs_hz <= 0.97 * self.nyquist)
        else:
            floor_mask = (self.freqs_hz >= max(16000.0, 0.85 * self.nyquist)) & (
                self.freqs_hz <= 0.99 * self.nyquist
            )
        if np.any(floor_mask):
            raw_floor_db = float(np.percentile(p95_smooth[floor_mask], 10))
        else:
            raw_floor_db = float(np.percentile(p95_smooth, 10))

        # Guard for CD/48k files whose audio reaches all the way to Nyquist
        if self.nyquist <= 28000.0:
            high_freq_floor_db = min(raw_floor_db, audible_ref_db - 48.0)
        else:
            high_freq_floor_db = raw_floor_db

        thresh_db = max(
            high_freq_floor_db + float(self.settings.cutoff_floor_offset_db),
            audible_ref_db - 55.0,
            -115.0,
        )

        # Scan for highest sustained band (>= 400 Hz) above threshold
        win_400_bins = max(3, int(round(400.0 / df)))
        cutoff_hz = 0.0
        upper_limit_idx = int(np.searchsorted(self.freqs_hz, 0.99 * self.nyquist))
        if upper_limit_idx > win_400_bins:
            # Sliding median over 400 Hz
            sustained = median_filter(p95_smooth[:upper_limit_idx], size=win_400_bins, mode="nearest")
            above = np.where(sustained >= thresh_db)[0]
            if len(above) > 0:
                cutoff_hz = float(self.freqs_hz[int(above[-1])])

        # Brickwall slope detection (1.2 kHz drop above 10 kHz)
        brickwall_slope, brickwall_freq = self._detect_brickwall(p95_smooth, df, high_freq_floor_db)
        has_sharp_brickwall = brickwall_slope >= 15.0

        if has_sharp_brickwall and brickwall_freq > 0.0:
            # Refine cutoff to brickwall shoulder if cutoff overshot or matches it
            if cutoff_hz == 0.0 or abs(cutoff_hz - brickwall_freq) < 3500.0 or cutoff_hz > brickwall_freq:
                # Confirm above brickwall_freq + 1.5kHz stays near floor / far below audible ref
                above_bw = p95_smooth[
                    (self.freqs_hz >= brickwall_freq + 1500.0)
                    & (self.freqs_hz <= min(brickwall_freq + 8000.0, 0.99 * self.nyquist))
                ]
                quiet_ceil = max(high_freq_floor_db + 12.0, audible_ref_db - 42.0)
                if len(above_bw) > 0 and float(np.median(above_bw)) <= quiet_ceil:
                    cutoff_hz = brickwall_freq

        effective_sr = _snap_effective_sample_rate(cutoff_hz, reported_sr_hz)
        sr_deviation_pct = (
            ((effective_sr - reported_sr_hz) / float(reported_sr_hz)) * 100.0
            if reported_sr_hz > 0
            else 0.0
        )

        # Ultrasonic forensics
        ultra_energy_db = -160.0
        ultra_p95_db = -160.0
        ultra_snr_db = 0.0
        ultra_corr = 0.0
        mirror_score = 0.0
        ns_slope = 0.0

        if self.nyquist > 24000.0:
            u_mask = (self.freqs_hz >= 22500.0) & (
                self.freqs_hz <= min(48000.0, 0.96 * self.nyquist)
            )
            if np.any(u_mask):
                ultra_energy_db = float(10.0 * np.log10(np.maximum(np.mean(avg_pow[u_mask]), 1e-16)))
                ultra_p95_db = float(np.percentile(p95_smooth[u_mask], 85))
                ultra_snr_db = max(0.0, ultra_p95_db - high_freq_floor_db)

                # Noise-shaping slope (24 kHz to min(48k, 0.95*Nyq))
                ns_mask = (self.freqs_hz >= 24000.0) & (
                    self.freqs_hz <= min(48000.0, 0.95 * self.nyquist)
                )
                if np.sum(ns_mask) >= 10:
                    x_oct = np.log2(self.freqs_hz[ns_mask])
                    y_db = avg_db[ns_mask].astype(np.float64)
                    if np.std(x_oct) > 1e-9:
                        ns_slope = float(np.polyfit(x_oct, y_db, 1)[0])

                # Temporal correlation between 10-20 kHz and 22.5-44 kHz
                if res is not None and len(res) >= 8:
                    mid_hf_mask = (self.freqs_hz >= 10000.0) & (self.freqs_hz <= 20000.0)
                    u_corr_mask = (self.freqs_hz >= 22500.0) & (
                        self.freqs_hz <= min(44000.0, 0.95 * self.nyquist)
                    )
                    if np.any(mid_hf_mask) and np.any(u_corr_mask):
                        e_mid = np.mean(res[:, mid_hf_mask], axis=1)
                        e_ult = np.mean(res[:, u_corr_mask], axis=1)
                        if np.std(e_mid) > 0.5 and np.std(e_ult) > 0.25:
                            corr = float(np.corrcoef(e_mid, e_ult)[0, 1])
                            if np.isfinite(corr):
                                ultra_corr = corr

                # Mirror aliasing score around 22.05 kHz and 24.0 kHz
                mirror_score = self._compute_mirror_aliasing(p95_db, res)

        # Lossy artifact indicators in 12-20.8 kHz
        hole_ratio, sfb21_drop, hf_density = self._compute_lossy_indicators(
            p95_smooth, avg_db, res, cutoff_hz
        )

        band_energy = self._compute_band_energies(avg_pow)

        return SpectrumMetrics(
            fft_size=self.nfft,
            sample_rate_hz=self.sr,
            nyquist_hz=self.nyquist,
            freqs_hz=self.freqs_hz.astype(np.float32),
            avg_db=avg_db,
            p95_db=p95_db,
            peak_db=peak_db,
            spec_times_sec=spec_times,
            spec_freqs_hz=self.spec_freqs_hz,
            spec_matrix_db=spec_mat,
            audible_ref_db=audible_ref_db,
            high_freq_floor_db=high_freq_floor_db,
            cutoff_hz=cutoff_hz,
            effective_sr_hz=effective_sr,
            sr_deviation_pct=sr_deviation_pct,
            brickwall_slope_db_per_khz=brickwall_slope,
            has_sharp_brickwall=has_sharp_brickwall,
            ultrasonic_energy_dbfs=ultra_energy_db,
            ultrasonic_p95_dbfs=ultra_p95_db,
            ultrasonic_snr_db=ultra_snr_db,
            ultrasonic_temporal_corr=ultra_corr,
            mirror_aliasing_score=mirror_score,
            ultrasonic_noise_shaping_slope_db_per_oct=ns_slope,
            band_energy_dbfs=band_energy,
            spectral_hole_ratio=hole_ratio,
            sfb21_drop_db=sfb21_drop,
            hf_active_density=hf_density,
            non_silent_frames=self._non_silent_frames,
        )

    def _detect_brickwall(
        self, p95_smooth: np.ndarray, df: float, floor_db: float
    ) -> Tuple[float, float]:
        """Return (max_slope_db_per_khz, brickwall_center_hz)."""
        if self.nyquist < 14000.0:
            return 0.0, 0.0
        span_hz = 1200.0
        span_bins = max(2, int(round(span_hz / df)))
        start_idx = int(np.searchsorted(self.freqs_hz, 10000.0))
        end_idx = int(np.searchsorted(self.freqs_hz, 0.99 * self.nyquist)) - span_bins
        if end_idx <= start_idx:
            return 0.0, 0.0

        # Compare 400Hz band before vs 400Hz band after span_bins
        half_w = max(2, int(round(300.0 / df)))
        best_slope = 0.0
        best_freq = 0.0

        for idx in range(start_idx + half_w, end_idx - half_w, max(1, half_w // 2)):
            pre = float(np.median(p95_smooth[idx - half_w : idx]))
            post = float(np.median(p95_smooth[idx + span_bins : idx + span_bins + half_w]))
            drop = pre - post
            if drop >= 16.0 and pre > max(floor_db + 12.0, -95.0):
                atten = 1.0 if pre >= -85.0 else (pre + 95.0) / 10.0
                slope = (drop / (span_hz / 1000.0)) * atten
                if slope > best_slope:
                    best_slope = slope
                    best_freq = float(self.freqs_hz[idx + span_bins // 2])
        return best_slope, best_freq

    def _compute_mirror_aliasing(
        self, p95_db: np.ndarray, res: Optional[np.ndarray]
    ) -> float:
        """Detect spectral folding around 22.05 kHz or 24.0 kHz."""
        best_score = 0.0
        for f_fold in (22050.0, 24000.0):
            if self.nyquist < f_fold + 6000.0:
                continue
            grid_offsets = np.linspace(600.0, 4800.0, 64)
            f_low = f_fold - grid_offsets
            f_high = f_fold + grid_offsets
            # Compare p95 spectral shape (de-trended)
            v_low = np.interp(f_low, self.freqs_hz, p95_db)
            v_high = np.interp(f_high, self.freqs_hz, p95_db)
            # Energy must exist above fold to be aliasing rather than pure floor
            if float(np.max(v_high) - np.min(v_high)) < 6.0:
                continue
            v_low_c = v_low - np.mean(v_low)
            v_high_c = v_high - np.mean(v_high)
            denom = float(np.linalg.norm(v_low_c) * np.linalg.norm(v_high_c))
            if denom > 1e-6:
                corr = float(np.dot(v_low_c, v_high_c) / denom)
                # Also verify temporal correlation across frames if reservoir exists
                if corr > 0.45 and res is not None and len(res) >= 8:
                    m_l = (self.freqs_hz >= f_fold - 4500.0) & (self.freqs_hz <= f_fold - 600.0)
                    m_h = (self.freqs_hz >= f_fold + 600.0) & (self.freqs_hz <= f_fold + 4500.0)
                    if np.any(m_l) and np.any(m_h):
                        t_l = np.mean(res[:, m_l], axis=1)
                        t_h = np.mean(res[:, m_h], axis=1)
                        if np.std(t_l) > 0.5 and np.std(t_h) > 0.3:
                            t_corr = float(np.corrcoef(t_l, t_h)[0, 1])
                            if np.isfinite(t_corr) and t_corr > 0.4:
                                score = 0.6 * corr + 0.4 * t_corr
                                best_score = max(best_score, min(1.0, score))
                            else:
                                best_score = max(best_score, 0.5 * corr)
                elif corr > 0.0:
                    best_score = max(best_score, 0.65 * corr)
        return float(np.clip(best_score, 0.0, 1.0))

    def _compute_lossy_indicators(
        self,
        p95_smooth: np.ndarray,
        avg_db: np.ndarray,
        res: Optional[np.ndarray],
        cutoff_hz: float,
    ) -> Tuple[float, float, float]:
        """Compute (spectral_hole_ratio, sfb21_drop_db, hf_active_density)."""
        if res is None or len(res) < 5 or self.nyquist < 16500.0:
            return 0.0, 0.0, 1.0

        # Active frames where 2-8 kHz has energy
        mid_mask = (self.freqs_hz >= 2000.0) & (self.freqs_hz <= 8000.0)
        if not np.any(mid_mask):
            return 0.0, 0.0, 1.0
        mid_frame_db = np.median(res[:, mid_mask], axis=1)
        active_thresh = float(np.median(mid_frame_db)) - 15.0
        active_frames = res[mid_frame_db >= active_thresh]
        if len(active_frames) < 4:
            active_frames = res

        # SFB21 drop around 16 kHz (typical MP3 128-192k cliff); suppress noise-floor drops <= -95 dBFS
        pre_16 = (self.freqs_hz >= 14200.0) & (self.freqs_hz <= 15600.0)
        post_16 = (self.freqs_hz >= 16200.0) & (self.freqs_hz <= 17800.0)
        sfb21_drop = 0.0
        if np.any(pre_16) and np.any(post_16):
            pre_lvl = float(np.median(p95_smooth[pre_16]))
            post_lvl = float(np.median(p95_smooth[post_16]))
            if pre_lvl <= -95.0:
                sfb21_drop = 0.0
            elif pre_lvl < -82.0:
                sfb21_drop = max(0.0, pre_lvl - post_lvl) * ((pre_lvl + 95.0) / 13.0)
            else:
                sfb21_drop = float(pre_lvl - post_lvl)

        # Spectral hole ratio in [13.5 kHz, min(cutoff_hz - 400, 20.2 kHz)]
        upper_hf = min(max(14500.0, cutoff_hz - 400.0), 20200.0, 0.94 * self.nyquist)
        hf_mask = (self.freqs_hz >= 13500.0) & (self.freqs_hz <= upper_hf)
        if np.sum(hf_mask) < 6:
            return 0.0, sfb21_drop, 0.0

        sub = active_frames[:, hf_mask]
        bin_med = np.median(sub, axis=0, keepdims=True)
        # Only evaluate psychoacoustic holes on bins with genuine audible/music energy;
        # quiet acoustic music (e.g. solo piano) naturally decays below -92 dBFS at HF.
        active_bins = bin_med[0] > -92.0
        if int(np.sum(active_bins)) < 4:
            hole_ratio = 0.0
        else:
            sub_act = sub[:, active_bins]
            med_act = bin_med[:, active_bins]
            holes = (sub_act < (med_act - 28.0)) | ((med_act > -85.0) & (sub_act < -110.0))
            hole_ratio = float(np.mean(holes))

        # HF active density above 14 kHz up to 20.5 kHz
        hf_full_mask = (self.freqs_hz >= 14000.0) & (
            self.freqs_hz <= min(20500.0, 0.95 * self.nyquist)
        )
        if np.any(hf_full_mask):
            hf_vals = p95_smooth[hf_full_mask]
            ref_mid = float(np.median(p95_smooth[mid_mask]))
            hf_density = float(np.mean(hf_vals >= max(ref_mid - 58.0, -110.0)))
        else:
            hf_density = 0.0

        return hole_ratio, sfb21_drop, hf_density

    def _compute_band_energies(self, avg_pow: np.ndarray) -> Dict[str, float]:
        bands = [
            ("Sub-Bass (<60Hz)", 20.0, 60.0),
            ("Bass (60-250Hz)", 60.0, 250.0),
            ("Mid (250Hz-4kHz)", 250.0, 4000.0),
            ("High (4-16kHz)", 4000.0, 16000.0),
            ("Air (16-20kHz)", 16000.0, 20000.0),
            ("CD-Edge (20-22.05kHz)", 20000.0, 22050.0),
            ("Ultrasonic (22.05-48kHz)", 22050.0, 48000.0),
            ("Super-Ultra (>48kHz)", 48000.0, 200000.0),
        ]
        result: Dict[str, float] = {}
        for name, f0, f1 in bands:
            if f0 >= self.nyquist:
                continue
            mask = (self.freqs_hz >= f0) & (self.freqs_hz < min(f1, self.nyquist))
            if np.any(mask):
                p = float(np.mean(avg_pow[mask]))
                result[name] = float(10.0 * np.log10(max(p, 1e-16)))
        return result
