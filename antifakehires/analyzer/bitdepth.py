"""Bit-depth forensics: active bits, bit-plane statistics, quantization-grid inversion, and ENOB."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..models import BitDepthMetrics


_SHIFTS_MSB_TO_LSB = np.arange(31, -1, -1, dtype=np.uint32)


class BitDepthAccumulator:
    """Streaming analyzer for exact bit usage, bit planes, quantization grid, and noise floor."""

    def __init__(
        self,
        reported_bits: int,
        has_exact_int_pcm: bool,
        sample_rate_hz: int,
        reservoir_cap: int = 300_000,
    ) -> None:
        self.reported_bits = int(reported_bits)
        self.has_exact_int_pcm = bool(has_exact_int_pcm)
        self.sr = int(sample_rate_hz)

        self._or_mask: int = 0
        self._total_samples_seen: int = 0

        # Bit-plane stats (MSB=0 .. LSB=31)
        self._bp_ones = np.zeros(32, dtype=np.int64)
        self._bp_flips = np.zeros(32, dtype=np.int64)
        self._bp_count = 0
        self._bp_flip_count = 0

        # Reservoir of non-zero, non-clipped float samples (channel 0) for grid estimation
        self._res_cap = reservoir_cap
        self._res = np.empty(reservoir_cap, dtype=np.float64)
        self._res_seen = 0
        self._res_count = 0
        self._rng = np.random.default_rng(101)

        # Short-frame RMS (50 ms) for quietest noise floor estimation
        self._frame_len = max(256, int(0.05 * self.sr))
        self._frame_buf: Optional[np.ndarray] = None
        self._frame_rms_db: List[float] = []
        self._peak_abs: float = 0.0

    def update(self, int_chunk: Optional[np.ndarray], float_chunk: np.ndarray) -> None:
        if len(float_chunk) == 0:
            return

        chunk_max = float(np.max(np.abs(float_chunk)))
        if chunk_max > self._peak_abs:
            self._peak_abs = chunk_max

        self._total_samples_seen += int(float_chunk.shape[0])

        # Exact integer PCM bit-mask & bit-plane profiling
        if int_chunk is not None and self.has_exact_int_pcm and len(int_chunk) > 0:
            u_all = int_chunk.view(np.uint32).ravel()
            if len(u_all) > 0:
                self._or_mask |= int(np.bitwise_or.reduce(u_all))

            # Sample up to 4096 frames from channel 0 using fast unpackbits
            ch0_u = int_chunk[:, 0].view(np.uint32)
            step = max(1, len(ch0_u) // 4096)
            u_sub = np.ascontiguousarray(ch0_u[::step][:4096])
            if len(u_sub) > 0:
                bytes_be = u_sub.view(np.uint8).reshape(-1, 4)[:, ::-1]
                bits = np.unpackbits(bytes_be, axis=1)
                self._bp_ones += np.sum(bits, axis=0, dtype=np.int64)
                self._bp_count += len(u_sub)
                if len(u_sub) > 1:
                    flips = bits[1:] ^ bits[:-1]
                    self._bp_flips += np.sum(flips, axis=0, dtype=np.int64)
                    self._bp_flip_count += len(u_sub) - 1

        # Vectorized reservoir for quantization-grid detection (ch0 active non-clipped samples)
        ch0_f = float_chunk[:, 0]
        abs_f = np.abs(ch0_f)
        valid = ch0_f[(abs_f > 1e-5) & (abs_f < 0.99)]
        if len(valid) > 0:
            if len(valid) > 40000:
                valid = valid[:: (len(valid) // 40000)]
            n_val = len(valid)
            if self._res_count < self._res_cap:
                take = min(n_val, self._res_cap - self._res_count)
                self._res[self._res_count : self._res_count + take] = valid[:take]
                self._res_count += take
                self._res_seen += take
                valid = valid[take:]
                n_val = len(valid)
            if n_val > 0:
                sub = valid[:: max(1, n_val // 2048)]
                k = len(sub)
                positions = self._res_seen + np.arange(1, k + 1, dtype=np.int64)
                self._res_seen += k
                j = self._rng.integers(0, positions)
                mask = j < self._res_cap
                if np.any(mask):
                    self._res[j[mask]] = sub[mask]

        # 50 ms short-frame RMS accumulation
        if self._frame_buf is not None and len(self._frame_buf) > 0:
            buf = np.concatenate([self._frame_buf, float_chunk], axis=0)
        else:
            buf = float_chunk

        n_frames = len(buf) // self._frame_len
        if n_frames > 0:
            usable = buf[: n_frames * self._frame_len].reshape(
                n_frames, self._frame_len, float_chunk.shape[1]
            )
            rms = np.sqrt(np.mean(usable ** 2, axis=(1, 2)) + 1e-24)
            rms_db = 20.0 * np.log10(rms)
            self._frame_rms_db.extend(rms_db.tolist())
            self._frame_buf = buf[n_frames * self._frame_len :].copy()
        else:
            self._frame_buf = buf.copy()

    @staticmethod
    def _invert_occupancy(unique_count: int, sample_count: int) -> float:
        """Solve U = K * (1 - exp(-M / K)) for K via bisection."""
        u = float(unique_count)
        m = float(sample_count)
        if u >= m:
            return float(2 ** 25)
        lo = max(1.0, u)
        hi = float(2 ** 25)
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            pred = mid * (1.0 - np.exp(-m / mid))
            if pred < u:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _estimate_grid_bits(self, active_bits: int) -> tuple[Optional[float], Optional[float]]:
        if self._res_count < 2000 or self._peak_abs <= 1e-6:
            return None, None

        samples = self._res[: self._res_count]
        abs_s = np.abs(samples)
        q35, q50, q65 = np.percentile(abs_s, [35, 50, 65])
        band_lo = float(max(1e-5, q35))
        band_hi = float(min(0.99, max(band_lo + 0.005, q65)))
        if band_hi - band_lo > 0.08:
            half = 0.04
            band_lo = float(max(1e-5, q50 - half))
            band_hi = float(min(0.99, band_lo + 0.08))

        band = abs_s[(abs_s >= band_lo) & (abs_s <= band_hi)]
        if len(band) < 2000:
            band = abs_s[(abs_s >= 1e-4) & (abs_s <= 0.15)]
            if len(band) < 2000:
                return None, None
            band_lo = float(np.min(band))
            band_hi = float(np.max(band))

        # Use signed samples in the chosen positive-or-negative magnitude slice?
        # Using positive + negative or abs is equivalent up to factor 2; keep signed in [+lo, +hi]
        pos_mask = (samples >= band_lo) & (samples <= band_hi)
        neg_mask = (samples <= -band_lo) & (samples >= -band_hi)
        target = samples[pos_mask] if np.sum(pos_mask) >= np.sum(neg_mask) else np.abs(samples[neg_mask])
        if len(target) < 2000:
            target = band

        edges = np.linspace(band_lo, band_hi, 6)
        b_fs_list: List[float] = []
        b_rel_list: List[float] = []

        for i in range(5):
            lo, hi = float(edges[i]), float(edges[i + 1])
            w = hi - lo
            if w <= 1e-7:
                continue
            sub = target[(target >= lo) & (target < hi)]
            m_i = len(sub)
            if m_i < 400:
                continue
            u_i = int(len(np.unique(sub)))
            if u_i / float(m_i) >= 0.995:
                b_fs_list.append(float(active_bits))
                b_rel_list.append(float(active_bits))
            else:
                k_est = self._invert_occupancy(u_i, m_i)
                b_fs = float(np.log2(max(2.0, (2.0 * k_est) / w)))
                b_rel = float(np.log2(max(2.0, (2.0 * self._peak_abs * k_est) / w)))
                b_fs_list.append(min(32.0, b_fs))
                b_rel_list.append(min(32.0, b_rel))

        if not b_fs_list:
            return None, None
        return float(np.median(b_fs_list)), float(np.median(b_rel_list))

    def _estimate_mode_step_bits(self) -> Optional[float]:
        """Estimate effective bits from sorted unique sample spacing mode."""
        if self._res_count < 2000 or self._peak_abs <= 1e-6:
            return None
        samples = self._res[: self._res_count]
        abs_s = np.abs(samples)
        q30, q70 = np.percentile(abs_s, [30, 70])
        sub = np.sort(abs_s[(abs_s >= max(1e-5, q30)) & (abs_s <= min(0.99, max(q30 + 0.01, q70)))])
        if len(sub) < 1000:
            return None
        uniq = np.unique(sub)
        if len(uniq) / float(len(sub)) >= 0.85 or len(uniq) < 20:
            return None
        diffs = np.diff(uniq)
        diffs = diffs[diffs > 1e-9]
        if len(diffs) < 15:
            return None
        # Mode of discrete grid spacing sits near lower quartile of positive unique gaps
        step_est = float(np.percentile(diffs, 20))
        if step_est <= 1e-9:
            return None
        bits = float(np.log2(max(2.0, (2.0 * self._peak_abs) / step_est)))
        return float(np.clip(bits, 4.0, 32.0))

    @staticmethod
    def _compute_bit_entropy(bit_p1: List[float]) -> List[float]:
        ent: List[float] = []
        for p in bit_p1:
            if p <= 1e-9 or p >= 1.0 - 1e-9:
                ent.append(0.0)
            else:
                ent.append(float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)))
        return ent

    def _classify_dither(
        self,
        active_bits: int,
        frame_floor_db: float,
        cutoff_hz: float,
        scaled_quant: bool,
        is_lossy_source: bool,
        freqs_hz: Optional[np.ndarray],
        quiet_spec_db: Optional[np.ndarray],
    ) -> tuple[str, bool]:
        """Classify dither / truncation profile."""
        if not self.has_exact_int_pcm or is_lossy_source:
            return "Lossy/Float", False
        if active_bits <= 0:
            return "None/Truncated", False
        if active_bits < self.reported_bits and active_bits <= 16:
            return "None/Truncated", False
        if self.reported_bits >= 24 and frame_floor_db <= -132.0 and not scaled_quant:
            return "None/Truncated", False

        if self.reported_bits >= 24 and not scaled_quant and cutoff_hz <= 24500.0:
            # Check quiet-spectrum 17-21.5 kHz hump vs 2-8 kHz trough for noise-shaped 16-bit dither
            if freqs_hz is not None and quiet_spec_db is not None and len(freqs_hz) == len(quiet_spec_db):
                m_mid = (freqs_hz >= 2000.0) & (freqs_hz <= 8000.0)
                m_hf = (freqs_hz >= 17000.0) & (freqs_hz <= 21500.0)
                if np.any(m_mid) and np.any(m_hf):
                    mid_floor = float(np.percentile(quiet_spec_db[m_mid], 15))
                    hf_floor = float(np.median(quiet_spec_db[m_hf]))
                    if (hf_floor - mid_floor) >= 12.0 and -125.0 <= hf_floor <= -65.0 and frame_floor_db <= -78.0:
                        return "16-bit Noise-Shaped", True

            if -96.5 <= frame_floor_db <= -88.0:
                return "16-bit TPDF", True

        if self.reported_bits == 16 and -97.5 <= frame_floor_db <= -87.0:
            return "16-bit TPDF", False

        return "24-bit/Analog" if self.reported_bits >= 20 else "16-bit/Standard", False

    def finalize(
        self,
        spectral_floor_db: float,
        cutoff_hz: float,
        is_lossy_source: bool = False,
        freqs_hz: Optional[np.ndarray] = None,
        quiet_spec_db: Optional[np.ndarray] = None,
    ) -> BitDepthMetrics:
        # 1. Exact active bits from OR-mask
        if self.has_exact_int_pcm:
            if self._or_mask == 0:
                active_bits = 0
            else:
                lsb = (self._or_mask & -self._or_mask).bit_length() - 1
                active_bits = max(1, 32 - lsb)
        else:
            active_bits = self.reported_bits

        zero_padded_lsb = (
            max(0, self.reported_bits - active_bits)
            if (self.has_exact_int_pcm and active_bits > 0)
            else 0
        )

        # Bit-plane profile + per-bit Shannon entropy
        if self._bp_count > 0:
            bit_p1 = (self._bp_ones / float(self._bp_count)).tolist()
        else:
            bit_p1 = [0.0] * 32
        if self._bp_flip_count > 0:
            bit_tr = (self._bp_flips / float(self._bp_flip_count)).tolist()
        else:
            bit_tr = [0.0] * 32
        bit_entropy = self._compute_bit_entropy(bit_p1)

        lsb_mean_entropy = 1.0
        sparse_lsb_detected = False
        if self.has_exact_int_pcm and self.reported_bits >= 20 and self._bp_count >= 500:
            end_lsb = min(self.reported_bits, 24)
            if end_lsb > 16:
                lsb_slice = bit_entropy[16:end_lsb]
                p1_slice = bit_p1[16:end_lsb]
                lsb_mean_entropy = float(np.mean(lsb_slice))
                if (
                    active_bits >= 20
                    and self._bp_count >= 1000
                    and self._peak_abs > 1e-4
                    and lsb_mean_entropy < 0.18
                    and max(p1_slice) < 0.08
                ):
                    sparse_lsb_detected = True

        # 2. Noise floor & dynamic ENOB
        peak_dbfs = 20.0 * np.log10(max(self._peak_abs, 1e-12))
        non_digital_silence = [x for x in self._frame_rms_db if x > -148.0]
        if non_digital_silence:
            frame_floor_db = float(np.percentile(non_digital_silence, 2))
        else:
            frame_floor_db = -148.0

        broadband_spec_floor = min(0.0, spectral_floor_db + 33.0) if spectral_floor_db > -155.0 else -148.0
        noise_floor_db = min(frame_floor_db, broadband_spec_floor)
        if not non_digital_silence and self._peak_abs < 1e-8:
            noise_floor_db = -160.0

        if self._peak_abs < 1e-8:
            dynamic_enob = 0.0
        else:
            raw_enob = (peak_dbfs - noise_floor_db - 1.76) / 6.02
            dynamic_enob = float(np.clip(raw_enob, 1.0, float(max(16, self.reported_bits))))

        # 3. Quantization-grid + Mode-Step estimation
        grid_fs, grid_rel = (None, None)
        mode_step_bits: Optional[float] = None
        if self.has_exact_int_pcm and active_bits >= 16:
            grid_fs, grid_rel = self._estimate_grid_bits(active_bits)
            mode_step_bits = self._estimate_mode_step_bits()

        scaled_quant = False
        if (
            self.has_exact_int_pcm
            and self.reported_bits >= 20
            and active_bits >= 20
        ):
            if grid_fs is not None and grid_rel is not None and grid_fs < (self.reported_bits - 2.0) and grid_rel < 17.5:
                scaled_quant = True
            elif mode_step_bits is not None and mode_step_bits < 17.5 and (grid_rel is None or grid_rel < 18.5):
                scaled_quant = True
                if grid_rel is None:
                    grid_rel = mode_step_bits

        # 4. Dither / noise-shaping classification
        dither_type, dithered_16 = self._classify_dither(
            active_bits=active_bits,
            frame_floor_db=frame_floor_db,
            cutoff_hz=cutoff_hz,
            scaled_quant=scaled_quant,
            is_lossy_source=is_lossy_source,
            freqs_hz=freqs_hz,
            quiet_spec_db=quiet_spec_db,
        )

        # 5. Final estimated effective bit depth & deviation
        if self._peak_abs < 1e-8:
            est_bits = 0.0
            summary = "無音信号"
        elif not self.has_exact_int_pcm:
            if is_lossy_source:
                est_bits = round(min(float(self.reported_bits), max(dynamic_enob, 12.0)), 1)
                summary = f"不可逆圧縮デコード (動的ENOB {dynamic_enob:.1f} bit)"
            else:
                est_bits = float(self.reported_bits)
                summary = f"浮動小数点/DSD (動的ENOB {dynamic_enob:.1f} bit)"
        else:
            if active_bits < self.reported_bits and active_bits > 0:
                est_bits = float(active_bits)
                summary = f"ゼロパディング検出: 有効 {active_bits} bit / 公称 {self.reported_bits} bit"
            elif scaled_quant and grid_rel is not None:
                est_bits = round(max(8.0, min(float(self.reported_bits), grid_rel)), 1)
                fs_txt = f"FS換算 {grid_fs:.1f} bit" if grid_fs is not None else "ステップ間隔検出"
                summary = f"ゲインスケーリング量子化グリッド検出: 実質 {est_bits:.1f} bit ({fs_txt})"
            elif sparse_lsb_detected:
                est_bits = 16.0
                summary = (
                    f"スパースLSB（擬似24bit拡張）検出: 下位ビット平均エントロピー {lsb_mean_entropy:.3f} "
                    f"(実質 16.0 bit / 公称 {self.reported_bits} bit)"
                )
            elif dithered_16:
                est_bits = round(min(16.5, max(15.5, dynamic_enob)), 1)
                summary = f"{dither_type} ディザ検出 (フロア {frame_floor_db:.1f} dBFS)"
            elif is_lossy_source:
                est_bits = round(min(float(self.reported_bits), max(16.0, dynamic_enob)), 1)
                summary = f"ロスィ由来の再量子化 (構造 {active_bits} bit / ENOB {dynamic_enob:.1f} bit)"
            else:
                est_bits = float(active_bits)
                summary = f"全 {active_bits} bit アクティブ ({dither_type}, 動的ENOB {dynamic_enob:.1f} bit)"

        bit_dev = est_bits - float(self.reported_bits)
        bit_dev_pct = (
            (bit_dev / float(self.reported_bits)) * 100.0 if self.reported_bits > 0 else 0.0
        )

        return BitDepthMetrics(
            reported_bits=self.reported_bits,
            has_exact_int_pcm=self.has_exact_int_pcm,
            active_bits=active_bits,
            zero_padded_lsb_count=zero_padded_lsb,
            bit_p1=bit_p1,
            bit_transition_rate=bit_tr,
            grid_bits_fs=grid_fs,
            grid_bits_rel=grid_rel,
            scaled_quantization_detected=scaled_quant,
            dithered_16bit_suspected=dithered_16,
            noise_floor_dbfs=noise_floor_db,
            dynamic_enob=dynamic_enob,
            estimated_effective_bits=est_bits,
            bit_deviation=bit_dev,
            bit_deviation_pct=bit_dev_pct,
            bit_depth_summary=summary,
            bit_entropy=bit_entropy,
            mode_step_bits=mode_step_bits,
            dither_type=dither_type,
            lsb_mean_entropy=lsb_mean_entropy,
            sparse_lsb_detected=sparse_lsb_detected,
        )
