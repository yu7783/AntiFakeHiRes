"""Loudness (approx LUFS), True Peak, Dynamic Range, clipping, and stereo forensics."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly, sosfilt

from ..models import DynamicsMetrics, StereoMetrics


def _build_k_weighting_sos(sr: float) -> np.ndarray:
    """Build ITU-R BS.1770 K-weighting cascade (pre-filter shelf + RLB high-pass)."""
    # Stage 1: High-shelf (+4 dB above ~1.5 kHz) analog prototype mapped via bilinear
    f0 = 1681.974450955533
    g_db = 3.999843853973347
    q = 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10.0 ** (g_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b0_1 = (vh + vb * k / q + k * k) / a0
    b1_1 = 2.0 * (k * k - vh) / a0
    b2_1 = (vh - vb * k / q + k * k) / a0
    a1_1 = 2.0 * (k * k - 1.0) / a0
    a2_1 = (1.0 - k / q + k * k) / a0

    # Stage 2: RLB high-pass (~38 Hz)
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = np.tan(np.pi * f0_hp / sr)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b0_2 = 1.0
    b1_2 = -2.0
    b2_2 = 1.0
    a1_2 = 2.0 * (k_hp * k_hp - 1.0) / a0_hp
    a2_2 = (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp

    sos = np.array(
        [
            [b0_1, b1_1, b2_1, 1.0, a1_1, a2_1],
            [b0_2, b1_2, b2_2, 1.0, a1_2, a2_2],
        ],
        dtype=np.float64,
    )
    return sos


class DynamicsAndStereoAccumulator:
    """Streaming dynamics, loudness, clipping, and stereo correlation analyzer."""

    def __init__(self, sample_rate_hz: int, channels: int) -> None:
        self.sr = max(8000, int(sample_rate_hz))
        self.channels = max(1, int(channels))

        self._sample_peak: float = 0.0
        self._true_peak: float = 0.0

        self._sum_sq_total: float = 0.0
        self._sum_per_ch = np.zeros(self.channels, dtype=np.float64)
        self._sum_sq_per_ch = np.zeros(self.channels, dtype=np.float64)
        self._total_frames: int = 0

        # Clipping tracking on channel 0..C-1
        self._clipped_samples: int = 0
        self._clipped_runs: int = 0

        # K-weighting filter state (100 ms sub-blocks -> 400 ms Momentary, 3.0 s Short-Term)
        self._kw_sos = _build_k_weighting_sos(float(self.sr))
        self._kw_zi = np.zeros((2, 2, self.channels), dtype=np.float64)
        self._kw_hop_len = max(256, int(0.1 * self.sr))
        self._kw_tail: Optional[np.ndarray] = None
        self._kw_hop_powers: List[float] = []

        # 3-second blocks for TT-DR style dynamic range
        self._dr_block_len = max(self.sr, 3 * self.sr)
        self._dr_tail: Optional[np.ndarray] = None
        self._dr_block_rms: List[float] = []
        self._dr_block_peaks: List[float] = []

        # Stereo accumulators (L=0, R=1) + lazy True Peak top-16 window heap
        self._sum_lr: float = 0.0
        self._sum_l2: float = 0.0
        self._sum_r2: float = 0.0
        self._sum_mid2: float = 0.0
        self._sum_side2: float = 0.0
        self._tp_windows: List[Tuple[float, np.ndarray]] = []

    def update(self, float_chunk: np.ndarray) -> None:
        n = len(float_chunk)
        if n == 0:
            return
        c = float_chunk.shape[1]

        self._total_frames += n
        abs_c = np.abs(float_chunk)
        s_peak = float(np.max(abs_c))
        if s_peak > self._sample_peak:
            self._sample_peak = s_peak

        # Lazy exact True Peak: scan 2048-sample blocks and keep only top-16 loudest windows
        blk_len = 2048
        pad = 64
        if n < 64:
            self._true_peak = max(self._true_peak, s_peak)
        else:
            for start in range(0, n, blk_len):
                end = min(n, start + blk_len)
                b_peak = float(np.max(abs_c[start:end]))
                min_kept = self._tp_windows[-1][0] if len(self._tp_windows) >= 16 else 0.0
                if b_peak > min_kept or len(self._tp_windows) < 16:
                    w0 = max(0, start - pad)
                    w1 = min(n, end + pad)
                    win = np.asarray(float_chunk[w0:w1], dtype=np.float32).copy()
                    self._tp_windows.append((b_peak, win))
                    self._tp_windows.sort(key=lambda x: x[0], reverse=True)
                    if len(self._tp_windows) > 16:
                        self._tp_windows.pop()

        self._sum_sq_total += float(np.sum(float_chunk * float_chunk))
        self._sum_per_ch[:c] += np.sum(float_chunk, axis=0)
        self._sum_sq_per_ch[:c] += np.sum(float_chunk * float_chunk, axis=0)

        # Clipping detection (|x| >= 0.9995, runs >= 3 consecutive samples)
        clipped_mask = abs_c >= 0.9995
        if np.any(clipped_mask):
            self._clipped_samples += int(np.sum(clipped_mask))
            for ch in range(c):
                m = clipped_mask[:, ch]
                if np.any(m):
                    padded = np.concatenate(([False], m, [False]))
                    diffs = np.diff(padded.astype(np.int8))
                    starts = np.where(diffs == 1)[0]
                    ends = np.where(diffs == -1)[0]
                    self._clipped_runs += int(np.sum((ends - starts) >= 3))

        # K-weighted 100ms sub-blocks for BS.1770-4 / EBU R128 loudness & LRA
        kw_out, self._kw_zi = sosfilt(self._kw_sos, float_chunk, axis=0, zi=self._kw_zi)
        if self._kw_tail is not None and len(self._kw_tail) > 0:
            kw_buf = np.concatenate([self._kw_tail, kw_out], axis=0)
        else:
            kw_buf = kw_out
        n_kw = len(kw_buf) // self._kw_hop_len
        if n_kw > 0:
            blocks = kw_buf[: n_kw * self._kw_hop_len].reshape(
                n_kw, self._kw_hop_len, c
            )
            ch_pow = np.mean(blocks * blocks, axis=1)
            hop_pow = np.sum(ch_pow, axis=1)
            self._kw_hop_powers.extend(hop_pow.tolist())
            self._kw_tail = kw_buf[n_kw * self._kw_hop_len :].copy()
        else:
            self._kw_tail = kw_buf.copy()

        # 3-second blocks for DR score
        if self._dr_tail is not None and len(self._dr_tail) > 0:
            dr_buf = np.concatenate([self._dr_tail, float_chunk], axis=0)
        else:
            dr_buf = float_chunk
        n_dr = len(dr_buf) // self._dr_block_len
        if n_dr > 0:
            dr_blocks = dr_buf[: n_dr * self._dr_block_len].reshape(
                n_dr, self._dr_block_len, c
            )
            rms_b = np.sqrt(np.mean(dr_blocks * dr_blocks, axis=(1, 2)) + 1e-24)
            peak_b = np.max(np.abs(dr_blocks), axis=(1, 2))
            self._dr_block_rms.extend(rms_b.tolist())
            self._dr_block_peaks.extend(peak_b.tolist())
            self._dr_tail = dr_buf[n_dr * self._dr_block_len :].copy()
        else:
            self._dr_tail = dr_buf.copy()

        # Full-band stereo M/S & correlation (subband stereo computed via Parseval FFT)
        if c >= 2:
            l_ch = float_chunk[:, 0]
            r_ch = float_chunk[:, 1]
            lr = float(np.dot(l_ch, r_ch))
            l2 = float(np.dot(l_ch, l_ch))
            r2 = float(np.dot(r_ch, r_ch))
            self._sum_lr += lr
            self._sum_l2 += l2
            self._sum_r2 += r2
            self._sum_mid2 += 0.25 * (l2 + r2 + 2.0 * lr)
            self._sum_side2 += max(0.0, 0.25 * (l2 + r2 - 2.0 * lr))

    def finalize(
        self, subband_stereo: Optional[Dict[str, float]] = None
    ) -> Tuple[DynamicsMetrics, StereoMetrics]:
        if self._tp_windows:
            tp_max = self._sample_peak
            for _, win in self._tp_windows:
                if len(win) >= 16:
                    up = resample_poly(win, 4, 1, axis=0)
                    tp_max = max(tp_max, float(np.max(np.abs(up))))
            self._true_peak = max(self._true_peak, tp_max)
        else:
            self._true_peak = max(self._true_peak, self._sample_peak)
        if self._total_frames == 0 or self._sample_peak < 1e-10:
            dyn = DynamicsMetrics(
                sample_peak_dbfs=-160.0,
                true_peak_dbtp=-160.0,
                integrated_rms_dbfs=-160.0,
                approx_lufs=-160.0,
                crest_factor_db=0.0,
                dr_score_db=0.0,
                clipped_samples=0,
                clipped_runs=0,
                clipped_ratio_pct=0.0,
                dc_offset_pct=[0.0] * self.channels,
                is_silent=True,
            )
            ste = StereoMetrics(
                channels=self.channels,
                correlation=1.0 if self.channels >= 2 else 0.0,
                mid_rms_dbfs=-160.0,
                side_rms_dbfs=-160.0,
                mid_side_diff_db=0.0,
                lr_balance_db=0.0,
                stereo_width=0.0,
                is_dual_mono=False,
            )
            return dyn, ste

        total_samples = self._total_frames * self.channels
        sample_peak_db = float(20.0 * np.log10(max(self._sample_peak, 1e-12)))
        true_peak_db = float(20.0 * np.log10(max(self._true_peak, 1e-12)))

        rms = np.sqrt(self._sum_sq_total / float(total_samples) + 1e-24)
        rms_db = float(20.0 * np.log10(rms))
        crest_db = max(0.0, sample_peak_db - rms_db)

        # ITU-R BS.1770-4 gated integrated LUFS, Momentary Max (400ms), Short-Term Max (3s), and LRA (EBU Tech 3342)
        approx_lufs = -160.0
        momentary_max = -160.0
        short_term_max = -160.0
        lra_lu = 0.0

        if self._kw_hop_powers:
            hops = np.array(self._kw_hop_powers, dtype=np.float64)
            # 400 ms sliding mean (4 x 100ms hops)
            if len(hops) >= 4:
                cs = np.concatenate([[0.0], np.cumsum(hops)])
                m_pows = (cs[4:] - cs[:-4]) / 4.0
            else:
                m_pows = np.array([float(np.mean(hops))], dtype=np.float64)

            m_lufs = -0.691 + 10.0 * np.log10(np.maximum(m_pows, 1e-16))
            momentary_max = float(np.max(m_lufs))

            above_abs = m_pows[m_lufs > -70.0]
            if len(above_abs) > 0:
                ungated = -0.691 + 10.0 * np.log10(float(np.mean(above_abs)))
                above_rel = above_abs[(-0.691 + 10.0 * np.log10(np.maximum(above_abs, 1e-16))) >= (ungated - 10.0)]
                if len(above_rel) > 0:
                    approx_lufs = float(-0.691 + 10.0 * np.log10(float(np.mean(above_rel))))
                else:
                    approx_lufs = float(ungated)

            # 3.0 s sliding mean (30 x 100ms hops)
            if len(hops) >= 30:
                cs = np.concatenate([[0.0], np.cumsum(hops)])
                st_pows = (cs[30:] - cs[:-30]) / 30.0
            else:
                st_pows = m_pows

            st_lufs = -0.691 + 10.0 * np.log10(np.maximum(st_pows, 1e-16))
            short_term_max = float(np.max(st_lufs))
            st_abs = st_pows[st_lufs > -70.0]
            if len(st_abs) >= 2:
                st_ungated = -0.691 + 10.0 * np.log10(float(np.mean(st_abs)))
                st_rel = st_lufs[st_lufs >= (st_ungated - 20.0)]
                if len(st_rel) >= 2:
                    lra_lu = float(max(0.0, np.percentile(st_rel, 95) - np.percentile(st_rel, 10)))
        else:
            approx_lufs = rms_db
            momentary_max = rms_db
            short_term_max = rms_db

        # TT-DR style dynamic range (top 20% RMS blocks vs peak)
        if self._dr_block_rms:
            rms_arr = np.sort(np.array(self._dr_block_rms, dtype=np.float64))
            top_n = max(1, int(np.ceil(0.2 * len(rms_arr))))
            top_rms = float(np.sqrt(np.mean(rms_arr[-top_n:] ** 2) + 1e-24))
            dr_score = float(max(0.0, sample_peak_db - 20.0 * np.log10(top_rms)))
        else:
            dr_score = crest_db

        clipped_ratio_pct = (self._clipped_samples / float(total_samples)) * 100.0
        dc_offsets = [
            float((self._sum_per_ch[ch] / float(self._total_frames)) * 100.0)
            for ch in range(self.channels)
        ]
        isp_overshoot = float(max(0.0, true_peak_db - sample_peak_db))

        dyn = DynamicsMetrics(
            sample_peak_dbfs=sample_peak_db,
            true_peak_dbtp=true_peak_db,
            integrated_rms_dbfs=rms_db,
            approx_lufs=approx_lufs,
            crest_factor_db=crest_db,
            dr_score_db=dr_score,
            clipped_samples=self._clipped_samples,
            clipped_runs=self._clipped_runs,
            clipped_ratio_pct=clipped_ratio_pct,
            dc_offset_pct=dc_offsets,
            is_silent=False,
            momentary_max_lufs=momentary_max,
            short_term_max_lufs=short_term_max,
            lra_lu=lra_lu,
            isp_overshoot_db=isp_overshoot,
        )

        # Stereo metrics
        if self.channels >= 2:
            denom = np.sqrt(max(1e-24, self._sum_l2 * self._sum_r2))
            corr = float(np.clip(self._sum_lr / denom, -1.0, 1.0))
            mid_rms = np.sqrt(self._sum_mid2 / float(self._total_frames) + 1e-24)
            side_rms = np.sqrt(self._sum_side2 / float(self._total_frames) + 1e-24)
            mid_db = float(20.0 * np.log10(mid_rms))
            side_db = float(20.0 * np.log10(side_rms))
            l_rms = np.sqrt(self._sum_l2 / float(self._total_frames) + 1e-24)
            r_rms = np.sqrt(self._sum_r2 / float(self._total_frames) + 1e-24)
            lr_bal = float(20.0 * np.log10(l_rms / max(r_rms, 1e-12)))
            width = float(np.clip(side_rms / max(mid_rms + side_rms, 1e-12) * 2.0, 0.0, 2.0))
            is_dual_mono = (corr > 0.9995) and (side_db < mid_db - 60.0)

            if subband_stereo:
                low_c = float(subband_stereo.get("low_corr", corr))
                mid_c = float(subband_stereo.get("mid_corr", corr))
                high_c = float(subband_stereo.get("high_corr", corr))
                hf_collapse = float(subband_stereo.get("hf_stereo_collapse_db", 0.0))
            else:
                low_c = mid_c = high_c = corr
                hf_collapse = 0.0

            ste = StereoMetrics(
                channels=self.channels,
                correlation=corr,
                mid_rms_dbfs=mid_db,
                side_rms_dbfs=side_db,
                mid_side_diff_db=mid_db - side_db,
                lr_balance_db=lr_bal,
                stereo_width=width,
                is_dual_mono=is_dual_mono,
                low_corr=low_c,
                mid_corr=mid_c,
                high_corr=high_c,
                hf_stereo_collapse_db=hf_collapse,
            )
        else:
            ste = StereoMetrics(
                channels=self.channels,
                correlation=1.0,
                mid_rms_dbfs=rms_db,
                side_rms_dbfs=-160.0,
                mid_side_diff_db=160.0,
                lr_balance_db=0.0,
                stereo_width=0.0,
                is_dual_mono=False,
            )

        return dyn, ste
