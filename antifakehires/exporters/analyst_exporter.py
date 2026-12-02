"""Analyst-oriented visual forensic dossier exporter (.html & .md) for AntiFakeHiRes."""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..analyzer.hires_score import HIRES_PILLAR_LABELS_JA, HIRES_PILLAR_MAX, hires_grade_color
from ..gui.colormaps import COLORMAP_LUTS, apply_colormap
from ..models import (
    AdvancedForensicsMetrics,
    AnalysisReport,
    BitDepthMetrics,
    SpectrumMetrics,
    Verdict,
)


def _esc(val: object) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _render_spectrogram_png_b64(
    spec: SpectrumMetrics,
    colormap: str = "Inferno",
    db_floor: float = -120.0,
) -> str:
    """Render an annotated spectrogram with axes, guides, and colorbar to base64 PNG."""
    w_img, h_img = 820, 320
    left_m, top_m, right_m, bottom_m = 58, 18, 66, 32
    plot_w = w_img - left_m - right_m
    plot_h = h_img - top_m - bottom_m

    canvas = Image.new("RGBA", (w_img, h_img), (16, 19, 25, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    mat = spec.spec_matrix_db
    if mat.size > 0:
        mat_flip = mat[::-1, :]
        span = max(10.0, 0.0 - db_floor)
        norm = np.clip((mat_flip - db_floor) / span, 0.0, 1.0)
        rgba = apply_colormap(norm, colormap)
        spec_pil = Image.fromarray(rgba, mode="RGBA").resize(
            (plot_w, plot_h), resample=Image.Resampling.BILINEAR
        )
        canvas.paste(spec_pil, (left_m, top_m))

    # Plot border
    draw.rectangle(
        [left_m, top_m, left_m + plot_w, top_m + plot_h],
        outline=(51, 65, 85, 255),
        width=1,
    )

    nyq = max(1000.0, float(spec.nyquist_hz))
    step = 2000 if nyq <= 25000 else (5000 if nyq <= 50000 else 10000)

    def _f_to_y(f: float) -> int:
        r = max(0.0, min(1.0, f / nyq))
        return int(round(top_m + plot_h - r * plot_h))

    for f in range(0, int(nyq) + 1, step):
        y = _f_to_y(float(f))
        draw.line([(left_m, y), (left_m + plot_w, y)], fill=(255, 255, 255, 45), width=1)
        lbl = f"{f/1000:.0f}k" if f >= 1000 else f"{f}"
        draw.text((8, y - 5), lbl, fill=(148, 163, 184, 255), font=font)

    # Guide markers
    for f_g, col_g, lbl_g in [
        (16000.0, (148, 163, 184, 180), "16k"),
        (20000.0, (250, 204, 21, 200), "20k"),
        (22050.0, (249, 115, 22, 220), "22.05k"),
        (24000.0, (56, 189, 248, 220), "24k"),
    ]:
        if f_g < nyq * 0.97:
            yg = _f_to_y(f_g)
            for x in range(left_m, left_m + plot_w, 8):
                draw.line([(x, yg), (min(left_m + plot_w, x + 4), yg)], fill=col_g, width=1)
            draw.text((left_m + 6, yg - 11), lbl_g, fill=col_g, font=font)

    if spec.cutoff_hz > 0:
        yc = _f_to_y(float(spec.cutoff_hz))
        draw.line([(left_m, yc), (left_m + plot_w, yc)], fill=(239, 68, 68, 255), width=2)
        draw.text(
            (left_m + plot_w - 115, max(top_m + 2, yc - 12)),
            f"Cutoff {spec.cutoff_hz/1000.0:.2f}k",
            fill=(252, 165, 165, 255),
            font=font,
        )

    # Time axis
    dur = float(spec.spec_times_sec[-1]) if len(spec.spec_times_sec) > 0 else 0.0
    if dur > 0:
        for i in range(7):
            frac = i / 6.0
            x = int(round(left_m + frac * plot_w))
            mm, ss = divmod(int(round(frac * dur)), 60)
            draw.text((x - 14, top_m + plot_h + 6), f"{mm:02d}:{ss:02d}", fill=(148, 163, 184, 255), font=font)

    # Colorbar
    cb_x = left_m + plot_w + 12
    lut = COLORMAP_LUTS.get(colormap, COLORMAP_LUTS["Inferno"])
    cb_arr = lut[::-1, :][:, None, :].repeat(14, axis=1)
    cb_pil = Image.fromarray(cb_arr, mode="RGBA").resize((14, plot_h), resample=Image.Resampling.BILINEAR)
    canvas.paste(cb_pil, (cb_x, top_m))
    draw.rectangle([cb_x, top_m, cb_x + 14, top_m + plot_h], outline=(51, 65, 85, 255), width=1)
    draw.text((cb_x + 18, top_m - 2), "0dB", fill=(148, 163, 184, 255), font=font)
    draw.text((cb_x + 18, top_m + plot_h // 2 - 5), f"{db_floor/2:.0f}", fill=(148, 163, 184, 255), font=font)
    draw.text((cb_x + 18, top_m + plot_h - 10), f"{db_floor:.0f}", fill=(148, 163, 184, 255), font=font)

    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _render_spectrum_svg(spec: SpectrumMetrics) -> str:
    """Render an interactive-style crisp inline SVG of Peak / P95 / Average spectrum."""
    w, h = 760, 260
    lm, tm, rm, bm = 52, 22, 18, 30
    pw = w - lm - rm
    ph = h - tm - bm
    nyq = max(1000.0, float(spec.nyquist_hz))
    db_min, db_max = -140.0, 0.0

    def _fx(f: float) -> float:
        return lm + max(0.0, min(1.0, f / nyq)) * pw

    def _dy(db: float) -> float:
        r = max(0.0, min(1.0, (db - db_min) / (db_max - db_min)))
        return tm + ph - r * ph

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#101319;border:1px solid #262d3d;border-radius:6px;">'
    ]

    # Ultrasonic zone shading (> 22.05 kHz)
    if nyq > 22050.0:
        xu = _fx(22050.0)
        parts.append(
            f'<rect x="{xu:.1f}" y="{tm}" width="{max(0.0, lm + pw - xu):.1f}" height="{ph}" '
            f'fill="rgba(56,189,248,0.08)"/>'
        )

    # Grid lines
    for db in range(0, -141, -20):
        y = _dy(float(db))
        parts.append(f'<line x1="{lm}" y1="{y:.1f}" x2="{lm+pw}" y2="{y:.1f}" stroke="#1f2937" stroke-width="1"/>')
        parts.append(f'<text x="{lm-6}" y="{y+3:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{db}</text>')

    step = 2000 if nyq <= 25000 else (5000 if nyq <= 50000 else 10000)
    for f in range(0, int(nyq) + 1, step):
        x = _fx(float(f))
        parts.append(f'<line x1="{x:.1f}" y1="{tm}" x2="{x:.1f}" y2="{tm+ph}" stroke="#1f2937" stroke-width="1"/>')
        lbl = f"{f/1000:.0f}k" if f >= 1000 else f"{f}"
        parts.append(f'<text x="{x:.1f}" y="{tm+ph+16}" fill="#94a3b8" font-size="10" text-anchor="middle">{lbl}</text>')

    # Reference vertical lines
    for f_ref, col, lbl in [
        (16000.0, "#64748b", "16k"),
        (22050.0, "#f97316", "22.05k"),
        (24000.0, "#38bdf8", "24k"),
    ]:
        if f_ref < nyq * 0.98:
            xr = _fx(f_ref)
            parts.append(
                f'<line x1="{xr:.1f}" y1="{tm}" x2="{xr:.1f}" y2="{tm+ph}" '
                f'stroke="{col}" stroke-width="1" stroke-dasharray="4 3"/>'
            )

    if spec.cutoff_hz > 0:
        xc = _fx(float(spec.cutoff_hz))
        parts.append(f'<line x1="{xc:.1f}" y1="{tm}" x2="{xc:.1f}" y2="{tm+ph}" stroke="#ef4444" stroke-width="1.5"/>')
        parts.append(
            f'<text x="{min(lm+pw-80, xc+4):.1f}" y="{tm+12}" fill="#fca5a5" font-size="10">'
            f'Cutoff {spec.cutoff_hz/1000.0:.2f}k</text>'
        )

    # Curves downsampled to 220 points
    if len(spec.freqs_hz) > 1:
        f_grid = np.linspace(0.0, nyq, 220)
        for arr, col, sw in [
            (spec.peak_db, "#f59e0b", 1.2),
            (spec.p95_db, "#38bdf8", 1.7),
            (spec.avg_db, "#22c55e", 1.3),
        ]:
            vals = np.interp(f_grid, spec.freqs_hz, arr)
            pts = " ".join(f"{_fx(float(fg)):.1f},{_dy(float(vg)):.1f}" for fg, vg in zip(f_grid, vals))
            parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" points="{pts}"/>')

    # Legend
    parts.append('<text x="60" y="14" fill="#f59e0b" font-size="10">― Peak</text>')
    parts.append('<text x="115" y="14" fill="#38bdf8" font-size="10">― 95th Pct</text>')
    parts.append('<text x="190" y="14" fill="#22c55e" font-size="10">― Average</text>')
    parts.append(f'<rect x="{lm}" y="{tm}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    parts.append("</svg>")
    return "".join(parts)


def _render_bitplane_svg(bd: BitDepthMetrics) -> str:
    """Render 24/32-bit plane activity bar chart as inline SVG."""
    w, h = 760, 175
    lm, tm, rm, bm = 42, 22, 14, 28
    pw = w - lm - rm
    ph = h - tm - bm

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#101319;border:1px solid #262d3d;border-radius:6px;">'
    ]
    if not bd.has_exact_int_pcm:
        parts.append(
            f'<text x="{w//2}" y="{h//2}" fill="#94a3b8" font-size="12" text-anchor="middle">'
            f'非整数PCM（不可逆圧縮 / 浮動小数点 / DSD）: 動的ENOB = {bd.dynamic_enob:.2f} bit</text></svg>'
        )
        return "".join(parts)

    n_bits = max(24, min(32, bd.reported_bits if bd.reported_bits >= 24 else 24))
    slot = pw / float(n_bits)
    bw = max(5.0, slot * 0.65)

    for frac, lbl in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]:
        y = tm + ph - frac * ph
        parts.append(f'<line x1="{lm}" y1="{y:.1f}" x2="{lm+pw}" y2="{y:.1f}" stroke="#1f2937" stroke-width="1"/>')
        parts.append(f'<text x="{lm-6}" y="{y+3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{lbl}</text>')

    for idx in range(n_bits):
        p1 = bd.bit_p1[idx] if idx < len(bd.bit_p1) else 0.0
        tr = bd.bit_transition_rate[idx] if idx < len(bd.bit_transition_rate) else 0.0
        bnum = idx + 1
        is_active = bnum <= bd.active_bits
        in_rep = bnum <= bd.reported_bits
        x = lm + idx * slot + (slot - bw) * 0.5
        if not is_active and in_rep:
            col = "#ef4444"
            bh = 4.0
        elif bnum <= 16:
            col = "#38bdf8"
            bh = max(2.0, min(1.0, max(p1, tr)) * ph)
        else:
            col = "#22c55e"
            bh = max(2.0, min(1.0, max(p1, tr)) * ph)
        y = tm + ph - bh
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="1"/>')
        parts.append(
            f'<text x="{lm + (idx + 0.5)*slot:.1f}" y="{tm+ph+14}" fill="#cbd5e1" font-size="9" text-anchor="middle">{bnum}</text>'
        )

    parts.append('<text x="44" y="14" fill="#38bdf8" font-size="10">■ Bit 1-16 (Audio)</text>')
    parts.append('<text x="165" y="14" fill="#22c55e" font-size="10">■ Bit 17+ (Hi-Res)</text>')
    parts.append('<text x="290" y="14" fill="#ef4444" font-size="10">■ Zero-Padded LSB</text>')
    parts.append(f'<rect x="{lm}" y="{tm}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    parts.append("</svg>")
    return "".join(parts)


def _render_temporal_svg(fore: AdvancedForensicsMetrics, nyquist_hz: float) -> str:
    """Render temporal segment cutoff consistency chart as inline SVG."""
    w, h = 760, 165
    lm, tm, rm, bm = 52, 22, 16, 28
    pw = w - lm - rm
    ph = h - tm - bm
    nyq = max(8000.0, float(nyquist_hz))

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="auto" xmlns="http://www.w3.org/2000/svg" '
        f'style="background:#101319;border:1px solid #262d3d;border-radius:6px;">'
    ]
    if not fore.segment_times_sec:
        parts.append(
            f'<text x="{w//2}" y="{h//2}" fill="#94a3b8" font-size="11" text-anchor="middle">'
            f'時間セグメントデータなし</text></svg>'
        )
        return "".join(parts)

    step = 5000 if nyq <= 50000 else 10000
    for f in range(0, int(nyq) + 1, step):
        y = tm + ph - (f / nyq) * ph
        parts.append(f'<line x1="{lm}" y1="{y:.1f}" x2="{lm+pw}" y2="{y:.1f}" stroke="#1f2937" stroke-width="1"/>')
        parts.append(f'<text x="{lm-6}" y="{y+3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{f/1000:.0f}k</text>')

    if nyq > 22500.0:
        y_cd = tm + ph - (22050.0 / nyq) * ph
        parts.append(f'<line x1="{lm}" y1="{y_cd:.1f}" x2="{lm+pw}" y2="{y_cd:.1f}" stroke="#f97316" stroke-width="1" stroke-dasharray="4 3"/>')

    n_seg = len(fore.segment_times_sec)
    slot = pw / float(max(1, n_seg))
    line_col = "#ef4444" if fore.temporal_inconsistency_detected else "#38bdf8"
    pts = []
    for idx in range(n_seg):
        cx = lm + (idx + 0.5) * slot
        cut = max(0.0, min(nyq, fore.segment_cutoffs_hz[idx]))
        cy = tm + ph - (cut / nyq) * ph
        pts.append(f"{cx:.1f},{cy:.1f}")
        mm, ss = divmod(int(round(fore.segment_times_sec[idx])), 60)
        parts.append(f'<text x="{cx:.1f}" y="{tm+ph+15}" fill="#94a3b8" font-size="9" text-anchor="middle">{mm:02d}:{ss:02d}</text>')

    parts.append(f'<polyline fill="none" stroke="{line_col}" stroke-width="2" points="{" ".join(pts)}"/>')
    for pt_s in pts:
        cx_s, cy_s = pt_s.split(",")
        parts.append(f'<circle cx="{cx_s}" cy="{cy_s}" r="3.5" fill="{line_col}"/>')

    status_lbl = (
        f"Temporal Inconsistency Detected (std {fore.cutoff_stability_hz:,.0f} Hz)"
        if fore.temporal_inconsistency_detected
        else f"Temporal Bandwidth Stable (std {fore.cutoff_stability_hz:,.0f} Hz / Ultrasonic {fore.ultrasonic_active_ratio_pct:.0f}%)"
    )
    lbl_col = "#fca5a5" if fore.temporal_inconsistency_detected else "#86efac"
    parts.append(f'<text x="{lm}" y="14" fill="{lbl_col}" font-size="10">{_esc(status_lbl)}</text>')
    parts.append(f'<rect x="{lm}" y="{tm}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>')
    parts.append("</svg>")
    return "".join(parts)


def _render_analyst_html(reports: List[AnalysisReport]) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    n = len(reports)
    auth_n = sum(
        1 for r in reports
        if r.diagnosis.verdict in (Verdict.AUTHENTIC_HIRES, Verdict.LIKELY_HIRES, Verdict.AUTHENTIC_CD)
    )
    susp_n = sum(1 for r in reports if r.diagnosis.verdict == Verdict.SUSPICIOUS)
    fake_n = sum(
        1 for r in reports
        if r.diagnosis.verdict in (Verdict.FAKE_HIRES, Verdict.FAKE_SPEC, Verdict.LOSSY_TRANSCODE)
    )

    toc_rows = []
    track_sections = []

    for idx, r in enumerate(reports, start=1):
        m = r.metadata
        s = r.spectrum
        b = r.bitdepth
        br = r.bitrate
        d = r.dynamics
        st = r.stereo
        dg = r.diagnosis
        col = dg.verdict.color_hex
        hs_col = hires_grade_color(dg.hires_grade)
        anchor = f"track-{idx}"

        toc_rows.append(
            f'<tr>'
            f'<td>{idx}</td>'
            f'<td><a href="#{anchor}">{_esc(m.file_name)}</a></td>'
            f'<td><span class="badge" style="border-color:{col};color:{col};">{_esc(dg.verdict.label_ja)}</span></td>'
            f'<td class="num" style="color:{hs_col};font-weight:700;">{dg.hires_score:,} [{_esc(dg.hires_grade)}]</td>'
            f'<td class="num" style="color:{col};font-weight:700;">{dg.fake_score}</td>'
            f'<td>{_esc(m.container_format)} ({_esc(m.codec_name)})</td>'
            f'<td class="num">{m.sample_rate_hz/1000.0:.1f}kHz / {m.reported_bit_depth}bit</td>'
            f'<td class="num">{s.cutoff_hz/1000.0:.2f} kHz ({s.effective_sr_hz/1000.0:.1f}k)</td>'
            f'<td class="num">{b.estimated_effective_bits:.1f} bit ({b.bit_deviation:+.1f})</td>'
            f'<td class="num">{br.estimated_kbps:.0f} kbps ({br.kbps_deviation_pct:+.1f}%)</td>'
            f'</tr>'
        )

        spec_png_b64 = _render_spectrogram_png_b64(s)
        spec_svg = _render_spectrum_svg(s)
        bp_svg = _render_bitplane_svg(b)
        fore = r.forensics
        temp_svg = _render_temporal_svg(fore, s.nyquist_hz)

        findings_html = "".join(
            f'<tr>'
            f'<td><span class="sev sev-{_esc(f.severity)}">{_esc(f.severity)}</span></td>'
            f'<td>{_esc(f.category)}</td>'
            f'<td><strong>{_esc(f.title)}</strong></td>'
            f'<td>{_esc(f.detail)}</td>'
            f'</tr>'
            for f in dg.findings
        )

        band_bars_html = ""
        for bk, bv in s.band_energy_dbfs.items():
            pct = max(2.0, min(100.0, ((bv + 120.0) / 120.0) * 100.0))
            band_bars_html += (
                f'<div class="band-row">'
                f'<span class="band-lbl">{_esc(bk)}</span>'
                f'<div class="band-track"><div class="band-fill" style="width:{pct:.1f}%"></div></div>'
                f'<span class="band-val">{bv:.1f} dBFS</span>'
                f'</div>'
            )

        hs_bars_html = ""
        for pkey, pmax in HIRES_PILLAR_MAX.items():
            pval = int(dg.hires_score_breakdown.get(pkey, 0))
            pct_p = max(0.0, min(100.0, (pval / float(max(1, pmax))) * 100.0))
            plbl = HIRES_PILLAR_LABELS_JA.get(pkey, pkey)
            hs_bars_html += (
                f'<div class="band-row">'
                f'<span class="band-lbl">{_esc(plbl)}</span>'
                f'<div class="band-track"><div class="band-fill" style="width:{pct_p:.1f}%;background:{hs_col};"></div></div>'
                f'<span class="band-val" style="width:92px;">{pval:,} / {pmax:,}</span>'
                f'</div>'
            )

        tags_rows = "".join(
            f"<tr><th>{_esc(tk)}</th><td>{_esc(tv)}</td></tr>"
            for tk, tv in list(m.tags.items())[:12]
        )

        track_sections.append(
            f'''
            <section class="dossier" id="{anchor}">
              <div class="dossier-head" style="border-left: 5px solid {col};">
                <div>
                  <div class="dossier-kicker">TRACK #{idx} &mdash; {_esc(m.container_format)} / {_esc(m.codec_long_name)}</div>
                  <h2>{_esc(m.file_name)}</h2>
                  <div class="dossier-path">{_esc(m.file_path)}</div>
                </div>
                <div class="dossier-verdict">
                  <span class="badge badge-lg" style="border-color:{col};color:{col};">{_esc(dg.verdict.label_ja)}</span>
                  <div class="score-pill">HiRes Score: <strong style="color:{hs_col};font-size:14px;">{dg.hires_score:,} / 10,000 [{_esc(dg.hires_grade)}]</strong></div>
                  <div class="score-pill">Fake Score: <strong style="color:{col};">{dg.fake_score}/100</strong> (Confidence: {_esc(dg.confidence)})</div>
                </div>
              </div>

              <p class="summary-box">{_esc(dg.summary)}</p>

              <div class="card" style="margin-bottom:14px;">
                <div class="card-cap">HiRes Score 6領域評価内訳 (厳格 10,000点満点)</div>
                {hs_bars_html}
              </div>

              <div class="kpi-grid">
                <div class="kpi">
                  <div class="kpi-t">実効ビットレート (kbps)</div>
                  <div class="kpi-v">{br.estimated_kbps:.0f} kbps</div>
                  <div class="kpi-s">公称 {br.reported_kbps:.0f} kbps | 乖離 {br.kbps_deviation:+.0f} kbps ({br.kbps_deviation_pct:+.1f}%)</div>
                </div>
                <div class="kpi">
                  <div class="kpi-t">実効ビット深度 (bit)</div>
                  <div class="kpi-v">{b.estimated_effective_bits:.1f} bit</div>
                  <div class="kpi-s">公称 {b.reported_bits} bit | 乖離 {b.bit_deviation:+.1f} bit | ENOB {b.dynamic_enob:.2f} bit</div>
                </div>
                <div class="kpi">
                  <div class="kpi-t">実効帯域 / 相当SR</div>
                  <div class="kpi-v">{s.cutoff_hz/1000.0:.2f} kHz</div>
                  <div class="kpi-s">相当SR {s.effective_sr_hz/1000.0:.1f} kHz (公称 {m.sample_rate_hz/1000.0:.1f} kHz, {s.sr_deviation_pct:+.1f}%)</div>
                </div>
                <div class="kpi">
                  <div class="kpi-t">ラウドネス / ダイナミクス / 位相</div>
                  <div class="kpi-v">{d.approx_lufs:.1f} LUFS / DR {d.dr_score_db:.1f}</div>
                  <div class="kpi-s">TruePeak {d.true_peak_dbtp:.2f} dBTP | L/R相関 {st.correlation:.4f}</div>
                </div>
              </div>

              <h3>1. スペクトログラム &amp; 周波数スペクトラム</h3>
              <div class="visual-grid">
                <div class="card">
                  <div class="card-cap">STFT スペクトログラム (FFT {s.fft_size} pt, Hann 50% overlap)</div>
                  <img class="spec-img" src="data:image/png;base64,{spec_png_b64}" alt="Spectrogram of {_esc(m.file_name)}"/>
                </div>
                <div class="card">
                  <div class="card-cap">周波数スペクトラム (Peak / 95th Percentile / Average)</div>
                  {spec_svg}
                  <div class="card-cap" style="margin-top:10px;">帯域別平均エネルギー</div>
                  {band_bars_html}
                </div>
              </div>

              <h3>2. ビット平面アクティビティ &amp; 詳細フォレンジック指標</h3>
              <div class="card" style="margin-bottom:12px;">
                <div class="card-cap">{_esc(b.bit_depth_summary)}</div>
                {bp_svg}
              </div>

              <div class="tables-2col">
                <table class="kv">
                  <caption>スペクトラム・ビットレート・ビット深度指標</caption>
                  <tr><th>実測カットオフ / ブリックウォール傾き</th><td>{s.cutoff_hz:,.1f} Hz / {s.brickwall_slope_db_per_khz:.1f} dB/kHz ({'急峻' if s.has_sharp_brickwall else '自然減衰'})</td></tr>
                  <tr><th>可聴基準(1-10kHz) / 高域フロア</th><td>{s.audible_ref_db:.1f} dBFS / {s.high_freq_floor_db:.1f} dBFS</td></tr>
                  <tr><th>22.5kHz以上 エネルギー / SNR</th><td>{s.ultrasonic_energy_dbfs:.1f} dBFS / SNR {s.ultrasonic_snr_db:.1f} dB</td></tr>
                  <tr><th>超高域時間相関 / ミラーエイリアス</th><td>r = {s.ultrasonic_temporal_corr:.3f} / {s.mirror_aliasing_score:.3f}</td></tr>
                  <tr><th>24kHz以上 ノイズシェーピング傾き</th><td>{s.ultrasonic_noise_shaping_slope_db_per_oct:+.2f} dB/oct</td></tr>
                  <tr><th>ロスィ欠損率 / SFB21段差 / トランスコード確率</th><td>{s.spectral_hole_ratio*100:.1f}% / {s.sfb21_drop_db:.1f} dB / {br.lossy_transcode_prob:.0f}%</td></tr>
                  <tr><th>アクティブbit / ゼロパディングLSB</th><td>{b.active_bits} bit / {b.zero_padded_lsb_count} bit</td></tr>
                  <tr><th>量子化グリッド (FS / ピーク相対)</th><td>{f'{b.grid_bits_fs:.2f} / {b.grid_bits_rel:.2f} bit' if b.grid_bits_fs is not None else '十分な連続性 (グリッド未検出)'}</td></tr>
                  <tr><th>ディザ分類 / 推定元コーデック</th><td>{_esc(b.dither_type)} / {_esc(fore.suspected_codec)} (指紋 {fore.lossy_fingerprint_score:.0f}/100)</td></tr>
                  <tr><th>Swiss-Cheese / 遷移幅 / シーム段差</th><td>{fore.swiss_cheese_score:.1f} / {fore.transition_width_hz:,.0f} Hz / {fore.seam_discontinuity_db:.1f} dB</td></tr>
                  <tr><th>20kHz Opus崖 / 22kHz 44.1k→48k崖</th><td>{fore.opus_20k_cliff_db:.1f} dB / {fore.cd44_22k_cliff_db:.1f} dB ({'44.1k→48kリサンプル検出' if fore.resampled_44k_to_48k_detected else '通常'})</td></tr>
                  <tr><th>アコースティック救済</th><td>{_esc(f'適用 ({fore.soft_acoustic_reason})' if fore.is_soft_acoustic_profile else '対象外')}</td></tr>
                  <tr><th>エキサイタ / 重心 / プリリンギング</th><td>{fore.exciter_score:.0f}/100 / {fore.spectral_centroid_hz:,.0f} Hz / {fore.transient_pre_ring_ratio:.3f}</td></tr>
                  <tr><th>ビットレート算出根拠</th><td>{_esc(br.bitrate_basis)}</td></tr>
                </table>

                <table class="kv">
                  <caption>波形・ラウドネス・ステレオ・ファイル情報</caption>
                  <tr><th>サンプルピーク / True Peak (4x)</th><td>{d.sample_peak_dbfs:.2f} dBFS / {d.true_peak_dbtp:.2f} dBTP (ISP +{d.isp_overshoot_db:.2f} dB)</td></tr>
                  <tr><th>統合RMS / LUFS / LRA (EBU R128)</th><td>{d.integrated_rms_dbfs:.2f} dBFS / {d.approx_lufs:.2f} LUFS / LRA {d.lra_lu:.2f} LU</td></tr>
                  <tr><th>Momentary / Short-Term Max / DR</th><td>{d.momentary_max_lufs:.2f} / {d.short_term_max_lufs:.2f} LUFS / DR {d.dr_score_db:.2f}</td></tr>
                  <tr><th>クリッピング</th><td>{d.clipped_samples:,} samples ({d.clipped_ratio_pct:.4f}%), 連続 {d.clipped_runs} 回</td></tr>
                  <tr><th>L/R相関 (全体 / Low / Mid / High)</th><td>{st.correlation:.4f} ({st.low_corr:.3f} / {st.mid_corr:.3f} / {st.high_corr:.3f})</td></tr>
                  <tr><th>Mid / Side RMS / 高域ステレオ崩壊</th><td>Mid {st.mid_rms_dbfs:.2f} / Side {st.side_rms_dbfs:.2f} dBFS / 崩壊 {st.hf_stereo_collapse_db:+.1f} dB</td></tr>
                  <tr><th>再生時間 / サイズ</th><td>{m.duration_sec:.2f} 秒 / {m.file_size_bytes/(1024*1024):.2f} MB</td></tr>
                  <tr><th>エンコーダ / 解析時間</th><td>{_esc(m.encoder_tool or '記載なし')} / {r.analysis_time_sec:.2f} 秒</td></tr>
                  {tags_rows}
                </table>
              </div>

              <h3>3. 時間セグメント別 帯域一貫性</h3>
              <div class="card" style="margin-bottom:12px;">
                <div class="card-cap">時間経過ごとの実効カットオフ推移（部分アップサンプリング検証）</div>
                {temp_svg}
              </div>

              <h3>4. 診断根拠・フォレンジック所見</h3>
              <table class="findings">
                <thead><tr><th>重要度</th><th>項目</th><th>診断ポイント</th><th>詳細説明</th></tr></thead>
                <tbody>{findings_html}</tbody>
              </table>
            </section>
            '''
        )

    return f'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<title>AntiFakeHiRes Forensic Report (for Analyst)</title>
<style>
  :root {{
    --bg: #0d1015; --panel: #141820; --card: #181d27; --border: #262e3f;
    --text: #e5e7eb; --muted: #94a3b8; --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Yu Gothic UI", "Meiryo", sans-serif; font-size: 13px; line-height: 1.55;
  }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .wrap {{ max-width: 1260px; margin: 0 auto; }}
  header.top {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px 22px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center;
  }}
  header.top h1 {{ margin: 0 0 4px 0; font-size: 21px; color: #f8fafc; }}
  .stats-row {{ display: flex; gap: 12px; flex-wrap: wrap; }}
  .stat-pill {{
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 14px; font-weight: 600;
  }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 16px; }}
  th, td {{ border: 1px solid var(--border); padding: 7px 9px; text-align: left; vertical-align: top; }}
  thead th {{ background: #1b2130; color: #cbd5e1; font-size: 12px; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; border: 1px solid;
    font-size: 11px; font-weight: 700; white-space: nowrap;
  }}
  .badge-lg {{ font-size: 13px; padding: 4px 12px; }}
  .dossier {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 20px; margin-bottom: 24px; page-break-inside: avoid;
  }}
  .dossier-head {{
    display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
    padding-left: 14px; margin-bottom: 12px;
  }}
  .dossier-head h2 {{ margin: 2px 0; font-size: 18px; color: #f8fafc; }}
  .dossier-kicker {{ font-size: 11px; color: var(--accent); font-weight: 700; text-transform: uppercase; }}
  .dossier-path {{ font-size: 11px; color: var(--muted); word-break: break-all; }}
  .dossier-verdict {{ text-align: right; }}
  .score-pill {{ margin-top: 6px; font-size: 12px; color: var(--muted); }}
  .summary-box {{
    background: var(--card); border: 1px solid var(--border); border-radius: 6px;
    padding: 10px 14px; margin: 0 0 14px 0; color: #f1f5f9;
  }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .kpi-t {{ font-size: 11px; color: var(--muted); font-weight: 600; }}
  .kpi-v {{ font-size: 17px; font-weight: 700; color: #f8fafc; margin: 2px 0; }}
  .kpi-s {{ font-size: 11px; color: #cbd5e1; }}
  .visual-grid {{ display: grid; grid-template-columns: 1.08fr 0.92fr; gap: 12px; margin-bottom: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px; }}
  .card-cap {{ font-size: 11px; color: var(--muted); font-weight: 600; margin-bottom: 6px; }}
  .spec-img {{ width: 100%; height: auto; border-radius: 4px; display: block; }}
  .band-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 4px; font-size: 11px; }}
  .band-lbl {{ width: 145px; color: var(--muted); flex-shrink: 0; }}
  .band-track {{ flex: 1; height: 8px; background: #0f131a; border-radius: 4px; overflow: hidden; }}
  .band-fill {{ height: 100%; background: linear-gradient(90deg, #0284c7, #38bdf8); }}
  .band-val {{ width: 68px; text-align: right; font-variant-numeric: tabular-nums; }}
  .tables-2col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }}
  table.kv caption {{ text-align: left; font-weight: 700; color: var(--accent); margin-bottom: 6px; font-size: 12px; }}
  table.kv th {{ width: 44%; background: #181d27; color: var(--muted); font-weight: 600; font-size: 12px; }}
  .sev {{ font-weight: 700; font-size: 11px; padding: 2px 6px; border-radius: 4px; }}
  .sev-ALERT {{ background: #7f1d1d; color: #fecaca; }}
  .sev-WARN {{ background: #78350f; color: #fde68a; }}
  .sev-OK {{ background: #14532d; color: #bbf7d0; }}
  .sev-INFO {{ background: #1e3a8a; color: #bfdbfe; }}
  h3 {{ font-size: 14px; color: var(--accent); margin: 14px 0 8px 0; }}
  @media (max-width: 960px) {{
    .kpi-grid, .visual-grid, .tables-2col {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    body {{ background: #ffffff; color: #111827; padding: 8px; }}
    header.top, .dossier, .kpi, .card, .summary-box {{
      background: #ffffff !important; color: #111827 !important; border-color: #cbd5e1 !important;
    }}
    .dossier {{ page-break-after: always; }}
    .dossier:last-child {{ page-break-after: auto; }}
    .kpi-v, .dossier-head h2, header.top h1 {{ color: #0f172a !important; }}
    .kpi-t, .kpi-s, .dossier-path, .card-cap, .score-pill {{ color: #475569 !important; }}
    thead th, table.kv th {{ background: #f1f5f9 !important; color: #1e293b !important; }}
    th, td {{ border-color: #cbd5e1 !important; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div>
      <h1>AntiFakeHiRes 音響フォレンジック鑑定レポート (for Analyst)</h1>
      <div style="color:#94a3b8;font-size:12px;">生成日時: {_esc(now_str)} | 印刷 (Ctrl+P) でそのままPDF鑑定書として保存できます</div>
    </div>
    <div class="stats-row">
      <div class="stat-pill">対象: {n} 曲</div>
      <div class="stat-pill" style="color:#22c55e;">真正: {auth_n}</div>
      <div class="stat-pill" style="color:#f59e0b;">要確認: {susp_n}</div>
      <div class="stat-pill" style="color:#ef4444;">フェイク/トランスコード: {fake_n}</div>
    </div>
  </header>

  <section class="dossier">
    <h3 style="margin-top:0;">一覧比較サマリー</h3>
    <table>
      <thead>
        <tr>
          <th>#</th><th>ファイル名</th><th>診断判定</th><th>HiRes Score</th><th>フェイク</th><th>形式</th>
          <th>公称仕様</th><th>実効帯域 (相当SR)</th><th>実効bit (乖離)</th><th>実効kbps (乖離)</th>
        </tr>
      </thead>
      <tbody>{''.join(toc_rows)}</tbody>
    </table>
  </section>

  {''.join(track_sections)}
</div>
</body>
</html>'''


def _render_analyst_markdown(reports: List[AnalysisReport]) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# AntiFakeHiRes 音響フォレンジック技術鑑定書 (for Analyst)",
        "",
        f"- 生成日時: {now_str}",
        f"- 解析ファイル数: {len(reports)} 件",
        "",
        "## 一覧サマリー",
        "",
        "| # | ファイル名 | 判定 | HiRes Score | フェイク | 公称仕様 | 実効帯域 / 相当SR | 実効bit (乖離) | 実効kbps (乖離) |",
        "|---:|---|---|---:|---:|---|---|---|---|",
    ]
    for idx, r in enumerate(reports, start=1):
        m, s, b, br, dg = r.metadata, r.spectrum, r.bitdepth, r.bitrate, r.diagnosis
        lines.append(
            f"| {idx} | {m.file_name} | **{dg.verdict.label_ja}** | {dg.hires_score:,} [{dg.hires_grade}] | {dg.fake_score}/100 | "
            f"{m.sample_rate_hz/1000.0:.1f}kHz/{m.reported_bit_depth}bit ({m.codec_name}) | "
            f"{s.cutoff_hz/1000.0:.2f}kHz ({s.effective_sr_hz/1000.0:.1f}kHz) | "
            f"{b.estimated_effective_bits:.1f}bit ({b.bit_deviation:+.1f}) | "
            f"{br.estimated_kbps:.0f}kbps ({br.kbps_deviation_pct:+.1f}%) |"
        )

    for idx, r in enumerate(reports, start=1):
        m, s, b, br, d, st, dg, fore = (
            r.metadata, r.spectrum, r.bitdepth, r.bitrate, r.dynamics, r.stereo, r.diagnosis, r.forensics
        )
        brk_str = " / ".join(
            f"{HIRES_PILLAR_LABELS_JA.get(k, k)} {dg.hires_score_breakdown.get(k, 0):,}/{mx:,}"
            for k, mx in HIRES_PILLAR_MAX.items()
        )
        lines.extend([
            "",
            f"---",
            f"## {idx}. {m.file_name}",
            f"- **診断判定**: {dg.verdict.label_ja} | **HiRes Score**: `{dg.hires_score:,} / 10,000 [{dg.hires_grade}]` | フェイクスコア `{dg.fake_score}/100` (信頼度 {dg.confidence})",
            f"- **HiRes Score 内訳**: {brk_str}",
            f"- **所見**: {dg.summary}",
            "",
            "### スペクトラム・超高域特性",
            f"- 実測カットオフ: `{s.cutoff_hz:,.1f} Hz` (相当SR `{s.effective_sr_hz:,} Hz`, 乖離 `{s.sr_deviation_pct:+.1f}%`)",
            f"- ブリックウォール傾き: `{s.brickwall_slope_db_per_khz:.1f} dB/kHz` / 遷移幅: `{fore.transition_width_hz:,.0f} Hz` / 22.5kHz以上SNR: `{s.ultrasonic_snr_db:.1f} dB` / 時間相関: `r={s.ultrasonic_temporal_corr:.3f}`",
            f"- ミラーエイリアス: `{s.mirror_aliasing_score:.3f}` / エキサイタ: `{fore.exciter_score:.0f}/100` (シーム段差 `{fore.seam_discontinuity_db:.1f} dB`) / ノイズシェーピング傾き: `{s.ultrasonic_noise_shaping_slope_db_per_oct:+.2f} dB/oct`",
            "",
            "### ビット深度・ビットレート・ダイナミクス・高度フォレンジック",
            f"- 推定元コーデック指紋: `{fore.suspected_codec}` (`{fore.lossy_fingerprint_score:.0f}/100`) / Swiss-Cheese: `{fore.swiss_cheese_score:.1f}/100` / ディザ: `{b.dither_type}`",
            f"- Opus 20kHz崖 / 44.1k→48k崖: `{fore.opus_20k_cliff_db:.1f} dB` / `{fore.cd44_22k_cliff_db:.1f} dB` ({'44.1k→48kリサンプル検出' if fore.resampled_44k_to_48k_detected else '通常'}) / アコースティック救済: `{'適用' if fore.is_soft_acoustic_profile else '対象外'}`",
            f"- ビット深度: 公称 `{b.reported_bits} bit` / アクティブ `{b.active_bits} bit` / 動的ENOB `{b.dynamic_enob:.2f} bit` / 推定実効 `{b.estimated_effective_bits:.1f} bit` (`{b.bit_deviation:+.1f} bit`)",
            f"- ビットレート: 公称 `{br.reported_kbps:.1f} kbps` / 実効推定 `{br.estimated_kbps:.1f} kbps` (`{br.kbps_deviation_pct:+.1f}%`) — {br.bitrate_basis}",
            f"- EBU R128 / 波形: True Peak `{d.true_peak_dbtp:.2f} dBTP` (ISP `+{d.isp_overshoot_db:.2f} dB`) / 統合LUFS `{d.approx_lufs:.2f}` / LRA `{d.lra_lu:.2f} LU` / DR `{d.dr_score_db:.2f} dB`",
            f"- ステレオ / 時間一貫性: L/R相関 `{st.correlation:.4f}` (L/M/H `{st.low_corr:.2f}/{st.mid_corr:.2f}/{st.high_corr:.2f}`), 高域崩壊 `{st.hf_stereo_collapse_db:+.1f} dB` / 時間帯域標準偏差 `{fore.cutoff_stability_hz:,.0f} Hz`",
            "",
            "### 診断根拠",
        ])
        for f in dg.findings:
            lines.append(f"- **[{f.severity}] {f.category} - {f.title}**: {f.detail}")

    return "\n".join(lines) + "\n"


def export_for_analyst(reports: List[AnalysisReport], output_path: str | Path) -> Path:
    """
    Export analysis reports as an analyst-grade technical dossier.

    Supports `.html` (self-contained visual report with embedded PNG spectrograms,
    SVG spectrum & bit-plane charts, and print-ready CSS) and `.md`.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".md":
        target.write_text(_render_analyst_markdown(reports), encoding="utf-8")
    else:
        target.write_text(_render_analyst_html(reports), encoding="utf-8")
    return target
