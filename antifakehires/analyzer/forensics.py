"""Advanced DSP forensics: codec fingerprinting, exciter/seam detection, temporal consistency, and pre-ringing."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.fft import rfft as scipy_rfft
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt
from scipy.signal.windows import hann

from ..models import (
    AdvancedForensicsMetrics,
    BitDepthMetrics,
    DynamicsMetrics,
    FileMetadata,
    SpectrumMetrics,
    StereoMetrics,
)


def _wiener_flatness(power_vec: np.ndarray) -> float:
    """Spectral flatness (geometric mean / arithmetic mean) in [0, 1]."""
    p = np.maximum(power_vec.astype(np.float64), 1e-18)
    if len(p) == 0:
        return 0.0
    arith = float(np.mean(p))
    if arith <= 1e-17:
        return 0.0
    geom = float(np.exp(np.mean(np.log(p))))
    return float(np.clip(geom / arith, 0.0, 1.0))


class AdvancedForensicsAccumulator:
    """Streaming advanced forensic analyzer (2048-pt subband frames + temporal buckets + transients)."""

    def __init__(self, sample_rate_hz: int, channels: int, fft_workers: int = 1) -> None:
        self.sr = max(8000, int(sample_rate_hz))
        self.nyquist = 0.5 * self.sr
        self.channels = max(1, int(channels))
        self.fft_workers = max(1, int(fft_workers))

        self.nfft = 2048 if self.sr > 24000 else 1024
        self.hop = self.nfft
        self.window = hann(self.nfft, sym=False).astype(np.float32)
        self.win_sum = float(np.sum(self.window))
        self.freqs_hz = np.fft.rfftfreq(self.nfft, d=1.0 / self.sr)
        self.n_bins = len(self.freqs_hz)

        scale = np.full(self.n_bins, 2.0 / self.win_sum, dtype=np.float32)
        scale[0] = 1.0 / self.win_sum
        if self.nfft % 2 == 0:
            scale[-1] = 1.0 / self.win_sum
        self.scale_sq = scale ** 2

        self._tail: Optional[np.ndarray] = None
        self._total_samples = 0

        # Reservoir of short frames (dB) up to 480 frames, preserving frame timestamps
        self._cap = 480
        self._frames_db: List[np.ndarray] = []
        self._frames_t: List[float] = []
        self._frames_rms_db: List[float] = []
        self._seen_frames = 0
        self._rng = np.random.default_rng(314)

        # Transient pre-ringing detector (>5 kHz high-pass on ch0)
        hp_hz = min(5000.0, 0.45 * self.nyquist)
        self._hp_sos = butter(2, hp_hz, btype="highpass", fs=self.sr, output="sos")
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)
        self._pre_ring_ratios: List[float] = []

    def update(self, float_chunk: np.ndarray) -> None:
        n = len(float_chunk)
        if n == 0:
            return

        # 1. Transient pre-ringing measurement on channel 0 (stop early once 120 collected)
        if len(self._pre_ring_ratios) < 120:
            ch0 = float_chunk[:, 0]
            hp, self._hp_zi = sosfilt(self._hp_sos, ch0, zi=self._hp_zi)
            if len(hp) >= int(0.01 * self.sr):
                rms_hp = float(np.sqrt(np.mean(hp * hp) + 1e-24))
                thresh = max(0.03, 5.5 * rms_hp)
                win_pre = max(8, int(0.002 * self.sr))
                win_gap = max(2, int(0.00025 * self.sr))
                abs_hp = np.abs(hp)
                peaks = np.where(abs_hp > thresh)[0]
                if len(peaks) > 0:
                    last_p = -win_pre * 4
                    for idx in peaks:
                        if idx - last_p < win_pre * 4:
                            continue
                        if idx - win_pre < 0 or idx + win_pre >= len(hp):
                            continue
                        local_max = float(np.max(abs_hp[idx - win_gap : idx + win_gap + 1]))
                        if abs_hp[idx] < local_max * 0.99:
                            continue
                        pre = hp[idx - win_pre : max(0, idx - win_gap)]
                        post = hp[min(len(hp), idx + win_gap) : idx + win_pre]
                        if len(pre) >= 4 and len(post) >= 4:
                            pre_rms = float(np.sqrt(np.mean(pre * pre) + 1e-24))
                            post_rms = float(np.sqrt(np.mean(post * post) + 1e-24))
                            self._pre_ring_ratios.append(float(np.clip(pre_rms / post_rms, 0.0, 4.0)))
                            last_p = int(idx)
                            if len(self._pre_ring_ratios) >= 120:
                                break

        # 2. Subsampled short STFT frames (up to 32 frames per chunk before FFT!)
        chunk32 = np.asarray(float_chunk, dtype=np.float32)
        if self._tail is not None and len(self._tail) > 0:
            buf = np.concatenate([self._tail, chunk32], axis=0)
        else:
            buf = chunk32

        base_sample = self._total_samples - (len(self._tail) if self._tail is not None else 0)
        self._total_samples += n

        n_frames = len(buf) // self.hop
        if n_frames == 0:
            self._tail = buf.copy()
            return

        usable = buf[: n_frames * self.hop].reshape(n_frames, self.hop, chunk32.shape[1])
        self._tail = buf[n_frames * self.hop :].copy()

        # Uniformly stride-select up to 32 frames per chunk before FFT
        stride = max(1, n_frames // 32)
        sel_idx = np.arange(0, n_frames, stride)[:32]
        sel_frames = usable[sel_idx]

        win_frames = sel_frames * self.window[None, :, None]
        spec = scipy_rfft(win_frames, axis=1, workers=self.fft_workers)
        pow_spec = np.mean(spec.real ** 2 + spec.imag ** 2, axis=2) * self.scale_sq[None, :]
        pow_db = (10.0 * np.log10(np.maximum(pow_spec, np.float32(1e-16)))).astype(np.float32)

        rms_f = np.sqrt(np.mean(sel_frames * sel_frames, axis=(1, 2)) + 1e-24)
        rms_db = (20.0 * np.log10(rms_f)).astype(np.float32)

        for k, orig_i in enumerate(sel_idx):
            t_sec = (base_sample + int(orig_i) * self.hop + self.hop // 2) / float(self.sr)
            self._seen_frames += 1
            if len(self._frames_db) < self._cap:
                self._frames_db.append(pow_db[k])
                self._frames_t.append(t_sec)
                self._frames_rms_db.append(float(rms_db[k]))
            else:
                j = int(self._rng.integers(0, self._seen_frames))
                if j < self._cap:
                    self._frames_db[j] = pow_db[k]
                    self._frames_t[j] = t_sec
                    self._frames_rms_db[j] = float(rms_db[k])

    def get_quiet_spectrum_for_nfft(self, target_freqs_hz: np.ndarray) -> Optional[np.ndarray]:
        """Return 5th-percentile spectrum interpolated onto target_freqs_hz for dither detection."""
        if not self._frames_db:
            return None
        mat = np.stack(self._frames_db, axis=0)
        p05 = np.percentile(mat, 5, axis=0)
        return np.interp(target_freqs_hz, self.freqs_hz, p05)

    def _compute_swiss_cheese(
        self, active_mat: np.ndarray, cutoff_hz: float
    ) -> float:
        """
        Measure intra-frame adjacent-subband cliff dropouts in [12 kHz, min(cutoff-400, 20.4 kHz)].
        Distinguishes true lossy MDCT subband zeroing from normal transient musical dynamics.
        """
        if len(active_mat) < 6 or self.nyquist < 15000.0:
            return 0.0
        upper = min(max(13500.0, cutoff_hz - 400.0), 20400.0, 0.94 * self.nyquist)
        if upper <= 13000.0:
            return 0.0

        df = float(self.freqs_hz[1] - self.freqs_hz[0]) if self.n_bins > 1 else 1.0
        bins_per_band = max(3, int(round(500.0 / df)))
        start_b = int(np.searchsorted(self.freqs_hz, 12000.0))
        end_b = int(np.searchsorted(self.freqs_hz, upper))

        band_cols = []
        for b0 in range(start_b, end_b - bins_per_band + 1, bins_per_band):
            band_cols.append(np.max(active_mat[:, b0 : b0 + bins_per_band], axis=1))

        if len(band_cols) < 3:
            return 0.0

        bmat = np.stack(band_cols, axis=1)  # (N_active, N_bands)
        # Check intra-frame adjacent-subband cliffs
        hole_hits = 0
        eligible = 0
        n_b = bmat.shape[1]
        for j in range(1, n_b - 1):
            nbr_max = np.maximum(bmat[:, j - 1], bmat[:, j + 1])
            active_nbr = nbr_max > -80.0
            if not np.any(active_nbr):
                continue
            eligible += int(np.sum(active_nbr))
            cliff = active_nbr & ((bmat[:, j] < -104.0) | ((bmat[:, j] < nbr_max - 28.0) & (bmat[:, j] < -92.0)))
            hole_hits += int(np.sum(cliff))

        min_eligible = max(16, int(0.06 * len(active_mat) * max(1, n_b - 2)))
        if eligible < min_eligible:
            return 0.0
        raw_ratio = hole_hits / float(eligible)
        return float(np.clip(raw_ratio * 240.0, 0.0, 100.0))

    def _compute_temporal_consistency(
        self,
        mat: np.ndarray,
        times: np.ndarray,
        rms_arr: np.ndarray,
        spectrum: SpectrumMetrics,
    ) -> Tuple[List[float], List[float], List[float], List[float], float, float, bool]:
        if len(mat) < 8:
            return [], [], [], [], 0.0, 0.0, False

        order = np.argsort(times)
        mat_s = mat[order]
        times_s = times[order]
        rms_s = rms_arr[order]

        n_segs = min(10, max(4, len(mat_s) // 12))
        edges = np.linspace(0, len(mat_s), n_segs + 1, dtype=int)

        seg_times: List[float] = []
        seg_cutoffs: List[float] = []
        seg_ultra_db: List[float] = []
        seg_air_db: List[float] = []
        seg_rms: List[float] = []

        df = float(self.freqs_hz[1] - self.freqs_hz[0]) if self.n_bins > 1 else 1.0
        win_bins = max(3, int(round(450.0 / df)))
        upper_lim = int(np.searchsorted(self.freqs_hz, 0.98 * self.nyquist))
        ref_mask = (self.freqs_hz >= 1000.0) & (self.freqs_hz <= min(10000.0, 0.85 * self.nyquist))
        air_mask = (self.freqs_hz >= 12000.0) & (self.freqs_hz <= min(19500.0, 0.90 * self.nyquist))
        u_mask = (self.freqs_hz >= 22500.0) & (self.freqs_hz <= min(48000.0, 0.96 * self.nyquist))

        for i in range(n_segs):
            a, b = int(edges[i]), int(edges[i + 1])
            if b <= a:
                continue
            seg_m = mat_s[a:b]
            seg_t = float(np.mean(times_s[a:b]))
            seg_r = float(np.median(rms_s[a:b]))
            p90 = np.percentile(seg_m, 90, axis=0)
            p90_sm = median_filter(p90, size=max(3, int(round(250.0 / df)) | 1), mode="nearest")

            ref_db = float(np.median(p90_sm[ref_mask])) if np.any(ref_mask) else -100.0
            thresh = max(spectrum.high_freq_floor_db + 10.0, ref_db - 48.0, -100.0)

            cut_hz = 0.0
            if upper_lim > win_bins:
                sust = median_filter(p90_sm[:upper_lim], size=win_bins, mode="nearest")
                above = np.where(sust >= thresh)[0]
                if len(above) > 0:
                    cut_hz = float(self.freqs_hz[int(above[-1])])

            u_db = float(np.percentile(p90_sm[u_mask], 85)) if np.any(u_mask) else -160.0
            a_db = float(np.median(p90_sm[air_mask])) if np.any(air_mask) else -160.0

            seg_times.append(round(seg_t, 2))
            seg_cutoffs.append(round(cut_hz, 1))
            seg_ultra_db.append(round(u_db, 2))
            seg_air_db.append(round(a_db, 2))
            seg_rms.append(round(seg_r, 2))

        max_rms = max(seg_rms) if seg_rms else -160.0
        max_air = max(seg_air_db) if seg_air_db else -160.0
        # Compare segments that are both loud AND have bright audible high-freq content (12-19.5kHz)
        active_indices = [
            i
            for i, r in enumerate(seg_rms)
            if r > max(-95.0, max_rms - 20.0)
            and seg_air_db[i] > max(-82.0, max_air - 14.0)
            and seg_cutoffs[i] > 1000.0
        ]
        if len(active_indices) < 2:
            return seg_times, seg_cutoffs, seg_ultra_db, seg_rms, 0.0, 0.0, False

        act_cuts = [seg_cutoffs[i] for i in active_indices]
        stability_hz = float(np.std(act_cuts))
        cut_span = float(max(act_cuts) - min(act_cuts))

        act_u = [seg_ultra_db[i] for i in active_indices]
        if self.nyquist > 24000.0:
            u_thresh = max(spectrum.high_freq_floor_db + 10.0, -98.0)
            u_ratio = (sum(1 for v in act_u if v >= u_thresh) / float(len(act_u))) * 100.0
        else:
            u_ratio = 0.0

        # Flag temporal inconsistency only for Hi-Res (>48kHz) where bright sections lose ultrasonic energy
        inconsistent = False
        if self.sr > 48000 and len(active_indices) >= 4:
            if stability_hz >= 4000.0 and cut_span >= 8000.0:
                inconsistent = True
            elif spectrum.cutoff_hz > 25000.0 and u_ratio <= 42.0 and cut_span >= 10000.0:
                inconsistent = True
            elif (max(act_u) - min(act_u)) >= 25.0 and min(act_u) <= -95.0 and max(act_u) >= -75.0:
                inconsistent = True

        return seg_times, seg_cutoffs, seg_ultra_db, seg_rms, stability_hz, u_ratio, inconsistent

    def finalize(
        self,
        metadata: FileMetadata,
        spectrum: SpectrumMetrics,
        stereo: StereoMetrics,
        bitdepth: BitDepthMetrics,
        dynamics: Optional[DynamicsMetrics] = None,
    ) -> AdvancedForensicsMetrics:
        if spectrum.non_silent_frames == 0 or len(spectrum.freqs_hz) < 8:
            return AdvancedForensicsMetrics()

        freqs = spectrum.freqs_hz.astype(np.float64)
        avg_pow = 10.0 ** (spectrum.avg_db.astype(np.float64) / 10.0)
        p95_db = spectrum.p95_db.astype(np.float64)
        nyq = float(spectrum.nyquist_hz)

        # 1. Spectral Centroid & Rolloff (85% / 95%)
        pos_mask = freqs >= 20.0
        f_pos = freqs[pos_mask]
        p_pos = np.maximum(avg_pow[pos_mask], 0.0)
        total_p = float(np.sum(p_pos))
        if total_p > 1e-18:
            centroid_hz = float(np.sum(f_pos * p_pos) / total_p)
            cum_p = np.cumsum(p_pos) / total_p
            idx85 = int(np.searchsorted(cum_p, 0.85))
            idx95 = int(np.searchsorted(cum_p, 0.95))
            roll85 = float(f_pos[min(idx85, len(f_pos) - 1)])
            roll95 = float(f_pos[min(idx95, len(f_pos) - 1)])
        else:
            centroid_hz, roll85, roll95 = 0.0, 0.0, 0.0

        # 2. Spectral Flatness (Audible vs Air vs Ultrasonic)
        aud_mask = (freqs >= 1000.0) & (freqs <= min(16000.0, 0.85 * nyq))
        air_mask = (freqs >= 14000.0) & (freqs <= min(20000.0, 0.92 * nyq))
        ult_mask = (freqs >= 22500.0) & (freqs <= min(48000.0, 0.95 * nyq))

        aud_flat = _wiener_flatness(avg_pow[aud_mask]) if np.any(aud_mask) else 0.0
        air_flat = _wiener_flatness(avg_pow[air_mask]) if np.any(air_mask) else aud_flat
        ult_flat = _wiener_flatness(avg_pow[ult_mask]) if np.any(ult_mask) else 0.0
        flat_jump = float(ult_flat - air_flat) if np.any(ult_mask) else 0.0

        # 3. Passband / Stopband Transition Width around cutoff_hz
        cutoff = float(spectrum.cutoff_hz)
        pb_edge, sb_start, trans_w = cutoff, cutoff, 0.0
        if cutoff > 6000.0:
            pb_ref_mask = (freqs >= max(1000.0, cutoff - 3500.0)) & (freqs <= max(1500.0, cutoff - 800.0))
            if np.any(pb_ref_mask):
                pb_level = float(np.median(p95_db[pb_ref_mask]))
                win_lo = (freqs >= max(1000.0, cutoff - 3000.0)) & (freqs <= min(nyq * 0.99, cutoff + 4000.0))
                f_w = freqs[win_lo]
                v_w = p95_db[win_lo]
                above_6 = f_w[v_w >= (pb_level - 6.0)]
                if len(above_6) > 0:
                    pb_edge = float(above_6[-1])
                stop_thresh = max(spectrum.high_freq_floor_db + 6.0, pb_level - 34.0)
                below_stop = f_w[(f_w >= pb_edge) & (v_w <= stop_thresh)]
                if len(below_stop) > 0:
                    sb_start = float(below_stop[0])
                else:
                    sb_start = min(nyq, pb_edge + 2000.0)
                trans_w = max(0.0, sb_start - pb_edge)

        # 4. Seam Discontinuity & Artificial Ultrasonic Exciter Score
        seam_db = 0.0
        exciter_score = 0.0
        if nyq > 26000.0 and spectrum.ultrasonic_snr_db >= 6.0:
            m_pre = (freqs >= 19000.0) & (freqs <= 21500.0)
            m_notch = (freqs >= 21400.0) & (freqs <= 23400.0)
            m_post = (freqs >= 23200.0) & (freqs <= min(30000.0, 0.94 * nyq))
            if np.any(m_pre) and np.any(m_notch) and np.any(m_post):
                pre_lvl = float(np.median(p95_db[m_pre]))
                notch_min = float(np.min(p95_db[m_notch]))
                post_lvl = float(np.percentile(p95_db[m_post], 75))
                if post_lvl > spectrum.high_freq_floor_db + 8.0 and pre_lvl > spectrum.high_freq_floor_db + 8.0:
                    notch_depth = min(pre_lvl, post_lvl) - notch_min
                    boost_jump = max(0.0, post_lvl - pre_lvl)
                    seam_db = float(max(0.0, notch_depth, boost_jump if boost_jump >= 5.0 else 0.0))

            if seam_db >= 14.0:
                exciter_score += 45.0
            elif seam_db >= 9.0:
                exciter_score += 28.0

            if flat_jump >= 0.30:
                exciter_score += 35.0
            elif flat_jump >= 0.18:
                exciter_score += 18.0

            if ult_flat >= 0.60 and spectrum.ultrasonic_temporal_corr >= 0.20:
                exciter_score += 20.0

        exciter_score = float(np.clip(exciter_score, 0.0, 100.0))
        exciter_suspected = exciter_score >= 60.0

        # 5. Swiss-Cheese & Temporal Consistency from 2048-pt frame reservoir
        swiss_score = 0.0
        seg_t, seg_c, seg_u, seg_r, stab_hz, u_ratio, inconsistent = (
            [], [], [], [], 0.0, 0.0, False
        )
        if self._frames_db:
            mat = np.stack(self._frames_db, axis=0)
            times_arr = np.array(self._frames_t, dtype=np.float64)
            rms_arr = np.array(self._frames_rms_db, dtype=np.float64)
            active_mask = rms_arr > max(-95.0, float(np.median(rms_arr)) - 18.0)
            active_mat = mat[active_mask] if np.sum(active_mask) >= 6 else mat
            swiss_score = self._compute_swiss_cheese(active_mat, cutoff)
            (
                seg_t,
                seg_c,
                seg_u,
                seg_r,
                stab_hz,
                u_ratio,
                inconsistent,
            ) = self._compute_temporal_consistency(mat, times_arr, rms_arr, spectrum)

        # 6. Subband Shelf Cliff Forensics (Opus 20kHz wall vs 44.1k->48k lossless resample)
        m_18 = (freqs >= 18000.0) & (freqs <= 19600.0)
        m_20 = (freqs >= 20200.0) & (freqs <= 21500.0)
        m_22 = (freqs >= 22200.0) & (freqs <= 23700.0)
        b18 = float(np.median(p95_db[m_18])) if np.any(m_18) else -160.0
        b20 = float(np.median(p95_db[m_20])) if np.any(m_20) else -160.0
        b22 = float(np.median(p95_db[m_22])) if (nyq >= 23800.0 and np.any(m_22)) else -160.0

        opus_20k_cliff = max(0.0, b18 - b20) if (np.any(m_18) and np.any(m_20)) else 0.0
        cd44_22k_cliff = (
            max(0.0, b20 - b22) if (nyq >= 23800.0 and np.any(m_20) and np.any(m_22)) else 0.0
        )

        is_opus_20k_wall = (
            metadata.is_lossless_codec
            and not metadata.is_dsd
            and metadata.sample_rate_hz >= 48000
            and nyq >= 23000.0
            and ((19200.0 <= cutoff <= 20900.0) or (18500.0 <= pb_edge <= 20450.0))
            and sb_start <= 20850.0
            and trans_w <= 1650.0
            and spectrum.has_sharp_brickwall
            and opus_20k_cliff >= 20.0
            and b20 <= max(spectrum.high_freq_floor_db + 18.0, spectrum.audible_ref_db - 42.0)
        )

        resampled_44k_to_48k = (
            metadata.is_lossless_codec
            and not metadata.is_dsd
            and 47000 <= metadata.sample_rate_hz <= 49000
            and not is_opus_20k_wall
            and cutoff <= 22200.0
            and spectrum.effective_sr_hz <= 44100
            and b20 > max(spectrum.high_freq_floor_db + 10.0, -90.0)
            and opus_20k_cliff < 18.0
            and 20400.0 <= pb_edge <= 21950.0
            and 20900.0 <= sb_start <= 22350.0
            and trans_w <= 1650.0
            and spectrum.has_sharp_brickwall
            and spectrum.brickwall_slope_db_per_khz >= 18.0
            and cd44_22k_cliff >= 16.0
            and b22 <= max(spectrum.high_freq_floor_db + 12.0, spectrum.audible_ref_db - 42.0)
        )

        # 7. Quiet / Warm Acoustic Profile (e.g., Solo Piano) Rescue
        is_soft_acoustic = False
        soft_acoustic_reason = ""
        is_silent_flag = dynamics.is_silent if dynamics is not None else False
        no_brickwall_or_gradual = (not spectrum.has_sharp_brickwall) or (
            spectrum.brickwall_slope_db_per_khz < 18.0 and trans_w >= 2500.0
        )
        no_bit_fraud = (
            bitdepth.zero_padded_lsb_count == 0
            and not bitdepth.scaled_quantization_detected
            and not bitdepth.sparse_lsb_detected
            and not bitdepth.dithered_16bit_suspected
            and (metadata.reported_bit_depth < 20 or bitdepth.bit_deviation > -1.5)
        )
        no_forensic_artifact = (
            swiss_score < 22.0
            and spectrum.sfb21_drop_db < 11.0
            and stereo.hf_stereo_collapse_db < 7.0
            and spectrum.mirror_aliasing_score < 0.35
            and not exciter_suspected
            and not inconsistent
            and not resampled_44k_to_48k
            and not is_opus_20k_wall
        )
        if (
            metadata.is_lossless_codec
            and not metadata.is_dsd
            and not is_silent_flag
            and no_brickwall_or_gradual
            and no_bit_fraud
            and no_forensic_artifact
            and (metadata.sample_rate_hz <= 48000 or cutoff < min(24500.0, 0.90 * nyq))
        ):
            be = spectrum.band_energy_dbfs
            mid_db = be.get("Mid (250Hz-4kHz)", -160.0)
            high_db = be.get("High (4-16kHz)", -160.0)
            air_db = be.get("Air (16-20kHz)", -160.0)
            warm_rolloff = (
                (centroid_hz <= 1650.0 and roll85 <= 3200.0)
                or ((mid_db - high_db) >= 20.0)
                or ((mid_db - air_db) >= 32.0)
            )
            acoustic_dyn = (
                dynamics is None
                or dynamics.approx_lufs <= -13.0
                or dynamics.dr_score_db >= 9.5
                or dynamics.lra_lu >= 5.0
                or centroid_hz <= 1100.0
            )
            if warm_rolloff and acoustic_dyn:
                is_soft_acoustic = True
                soft_acoustic_reason = (
                    f"急峻フィルタ/非可逆痕跡/ビット異常なし・自然な高域減衰 "
                    f"(重心 {centroid_hz:,.0f} Hz, 85%ロールオフ {roll85:,.0f} Hz, 遷移幅 {trans_w:,.0f} Hz)"
                )

        # 8. Codec Fingerprint Classification
        fp_score = 0.0
        suspected_codec = "None (Lossless)"

        if not metadata.is_lossless_codec:
            cn = metadata.codec_name.lower()
            fp_score = 100.0
            if "mp3" in cn:
                suspected_codec = "MP3 (LAME/FhG)"
            elif "aac" in cn:
                suspected_codec = "AAC / M4A"
            elif "opus" in cn:
                suspected_codec = "Opus (20kHz wall)"
            else:
                suspected_codec = f"Lossy ({metadata.codec_name.upper()})"
        elif not metadata.is_dsd:
            # Score lossless container for lossy codec fingerprints
            if is_opus_20k_wall:
                fp_score += 62.0
            elif (
                metadata.sample_rate_hz < 48000
                and 19400.0 <= cutoff <= 20850.0
                and spectrum.has_sharp_brickwall
                and trans_w <= 1100.0
            ):
                fp_score += 36.0
            elif 8000.0 <= cutoff < 19400.0 and spectrum.has_sharp_brickwall:
                if trans_w <= 2000.0:
                    fp_score += 58.0
                else:
                    fp_score += 20.0
            elif 8000.0 <= cutoff < 19200.0 and not is_soft_acoustic:
                fp_score += 36.0

            if spectrum.sfb21_drop_db >= 14.0:
                fp_score += 28.0
            elif spectrum.sfb21_drop_db >= 9.0:
                fp_score += 14.0

            if swiss_score >= 30.0:
                fp_score += 32.0
            elif swiss_score >= 15.0:
                fp_score += 20.0
            elif spectrum.spectral_hole_ratio >= 0.25:
                fp_score += 18.0

            if stereo.hf_stereo_collapse_db >= 10.0:
                fp_score += 22.0
            elif stereo.hf_stereo_collapse_db >= 6.0:
                fp_score += 12.0

            # Guard: genuine musical ultrasonic harmonics above cutoff prevent lossy fingerprint false positives
            if (
                cutoff >= 23000.0
                and spectrum.ultrasonic_snr_db >= 12.0
                and spectrum.ultrasonic_temporal_corr >= 0.25
                and not exciter_suspected
            ):
                fp_score = max(0.0, fp_score - 50.0)

            if is_soft_acoustic:
                fp_score = min(fp_score, 35.0)
            if resampled_44k_to_48k and swiss_score < 15.0 and spectrum.sfb21_drop_db < 14.0:
                fp_score = min(fp_score, 25.0)

            fp_score = float(np.clip(fp_score, 0.0, 100.0))
            if resampled_44k_to_48k and fp_score < 52.0:
                suspected_codec = "None (Lossless / 44.1k->48k)"
            elif fp_score >= 52.0:
                if is_opus_20k_wall and spectrum.sfb21_drop_db < 12.0:
                    suspected_codec = "Opus (20kHz wall)"
                elif spectrum.sfb21_drop_db >= 12.0:
                    suspected_codec = "MP3 (LAME/FhG)"
                elif cutoff < 19500.0 and spectrum.sfb21_drop_db < 12.0:
                    suspected_codec = "AAC / M4A"
                else:
                    suspected_codec = "Lossy (Generic)"

        pre_ring_ratio = (
            float(np.median(self._pre_ring_ratios)) if self._pre_ring_ratios else 0.0
        )

        return AdvancedForensicsMetrics(
            suspected_codec=suspected_codec,
            lossy_fingerprint_score=fp_score,
            swiss_cheese_score=swiss_score,
            passband_edge_hz=pb_edge,
            stopband_start_hz=sb_start,
            transition_width_hz=trans_w,
            detected_origin_sr_hz=spectrum.effective_sr_hz,
            seam_discontinuity_db=seam_db,
            audible_spectral_flatness=aud_flat,
            ultrasonic_spectral_flatness=ult_flat,
            ultrasonic_flatness_jump=flat_jump,
            exciter_score=exciter_score,
            exciter_suspected=exciter_suspected,
            spectral_centroid_hz=centroid_hz,
            spectral_rolloff_85_hz=roll85,
            spectral_rolloff_95_hz=roll95,
            transient_pre_ring_ratio=pre_ring_ratio,
            segment_times_sec=seg_t,
            segment_cutoffs_hz=seg_c,
            segment_ultrasonic_db=seg_u,
            segment_rms_db=seg_r,
            cutoff_stability_hz=stab_hz,
            ultrasonic_active_ratio_pct=u_ratio,
            temporal_inconsistency_detected=inconsistent,
            opus_20k_cliff_db=opus_20k_cliff,
            cd44_22k_cliff_db=cd44_22k_cliff,
            resampled_44k_to_48k_detected=resampled_44k_to_48k,
            is_soft_acoustic_profile=is_soft_acoustic,
            soft_acoustic_reason=soft_acoustic_reason,
        )
