"""Excel (.xlsx OOXML workbook & UTF-8-BOM .csv) exporter for AntiFakeHiRes."""

from __future__ import annotations

import csv
import math
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

from ..models import AnalysisReport, Verdict

_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _clean_xml_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return _ILLEGAL_XML_RE.sub("", text)


def _xml_attr(value: Any) -> str:
    return escape(_clean_xml_text(value), {'"': "&quot;", "'": "&apos;"})


def _xml_text(value: Any) -> str:
    return escape(_clean_xml_text(value))


def _col_letter(idx_1based: int) -> str:
    res = []
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        res.append(chr(65 + rem))
    return "".join(reversed(res))


def _safe_num(val: float, default: float = 0.0) -> float:
    if val is None or not math.isfinite(val):
        return default
    return float(val)


class _SharedStrings:
    def __init__(self) -> None:
        self._map: Dict[str, int] = {}
        self._items: List[str] = []

    def index(self, text: Any) -> int:
        clean = _clean_xml_text(text)
        idx = self._map.get(clean)
        if idx is None:
            idx = len(self._items)
            self._map[clean] = idx
            self._items.append(clean)
        return idx

    def to_xml(self) -> str:
        parts = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            f'count="{len(self._items)}" uniqueCount="{len(self._items)}">',
        ]
        for s in self._items:
            parts.append(f'<si><t xml:space="preserve">{escape(s)}</t></si>')
        parts.append("</sst>")
        return "".join(parts)


# Style indices (cellXfs)
STYLE_TEXT = 0
STYLE_TITLE = 1
STYLE_SUBTITLE = 2
STYLE_TBL_HEADER = 3
STYLE_INT = 4
STYLE_DEC1 = 5
STYLE_DEC2 = 6
STYLE_SIGNED1 = 7
STYLE_DEC3 = 8
STYLE_KPI_LABEL = 9
STYLE_KPI_VAL_DEC1 = 10
STYLE_KPI_VAL_INT = 11

# Semantic badge styles
STYLE_VERDICT_MAP = {
    Verdict.AUTHENTIC_HIRES: 12,
    Verdict.LIKELY_HIRES: 13,
    Verdict.SUSPICIOUS: 14,
    Verdict.FAKE_HIRES: 15,
    Verdict.FAKE_SPEC: 15,
    Verdict.LOSSY_TRANSCODE: 16,
    Verdict.AUTHENTIC_CD: 17,
    Verdict.LOSSY_NATIVE: 18,
}

STYLE_SEV_MAP = {
    "ALERT": 15,
    "WARN": 14,
    "OK": 12,
    "INFO": 17,
}


def _build_styles_xml() -> str:
    # Custom numFmts: 164..168
    num_fmts = [
        (164, "#,##0"),
        (165, "0.0"),
        (166, "0.00"),
        (167, "+0.0;-0.0;0.0"),
        (168, "0.000"),
    ]
    # Fonts: 0=body, 1=title, 2=white bold, 3=bold dark, 4..10=semantic colored bold
    fonts = [
        ('10', 'Calibri', 'FF111827', False),  # 0: body
        ('14', 'Calibri', 'FF0F172A', True),   # 1: title
        ('10', 'Calibri', 'FFFFFFFF', True),   # 2: white bold (table header)
        ('10', 'Calibri', 'FF1E293B', True),   # 3: bold dark
        ('10', 'Calibri', 'FF166534', True),   # 4: green dark
        ('10', 'Calibri', 'FF3F6212', True),   # 5: lime dark
        ('10', 'Calibri', 'FF92400E', True),   # 6: amber dark
        ('10', 'Calibri', 'FF991B1B', True),   # 7: red dark
        ('10', 'Calibri', 'FF6B21A8', True),   # 8: purple dark
        ('10', 'Calibri', 'FF1E40AF', True),   # 9: blue dark
        ('10', 'Calibri', 'FF334155', True),   # 10: slate dark
    ]
    # Fills: 0=none, 1=gray125 (required), 2..10=solid fills
    fills = [
        ("none", None),
        ("gray125", None),
        ("solid", "FF1E293B"),  # 2: dark navy header
        ("solid", "FFF1F5F9"),  # 3: slate light
        ("solid", "FFDCFCE7"),  # 4: green soft
        ("solid", "FFECFCCB"),  # 5: lime soft
        ("solid", "FFFEF3C7"),  # 6: amber soft
        ("solid", "FFFEE2E2"),  # 7: red soft
        ("solid", "FFF3E8FF"),  # 8: purple soft
        ("solid", "FFDBEAFE"),  # 9: blue soft
        ("solid", "FFE2E8F0"),  # 10: neutral gray soft
    ]

    # Borders: 0=none, 1=thin light gray
    borders_xml = (
        '<borders count="2">'
        "<border><left/><right/><top/><bottom/><diagonal/></border>"
        '<border>'
        '<left style="thin"><color rgb="FFCBD5E1"/></left>'
        '<right style="thin"><color rgb="FFCBD5E1"/></right>'
        '<top style="thin"><color rgb="FFCBD5E1"/></top>'
        '<bottom style="thin"><color rgb="FFCBD5E1"/></bottom>'
        "<diagonal/>"
        "</border>"
        "</borders>"
    )

    # cellXfs tuples: (numFmtId, fontId, fillId, borderId, h_align)
    xfs = [
        (0, 0, 0, 1, "left"),     # 0: STYLE_TEXT
        (0, 1, 0, 0, "left"),     # 1: STYLE_TITLE
        (0, 3, 3, 1, "left"),     # 2: STYLE_SUBTITLE
        (0, 2, 2, 1, "center"),   # 3: STYLE_TBL_HEADER
        (164, 0, 0, 1, "right"),  # 4: STYLE_INT
        (165, 0, 0, 1, "right"),  # 5: STYLE_DEC1
        (166, 0, 0, 1, "right"),  # 6: STYLE_DEC2
        (167, 0, 0, 1, "right"),  # 7: STYLE_SIGNED1
        (168, 0, 0, 1, "right"),  # 8: STYLE_DEC3
        (0, 3, 3, 1, "left"),     # 9: STYLE_KPI_LABEL
        (165, 3, 0, 1, "right"),  # 10: STYLE_KPI_VAL_DEC1
        (164, 3, 0, 1, "right"),  # 11: STYLE_KPI_VAL_INT
        (0, 4, 4, 1, "center"),   # 12: AUTHENTIC_HIRES / OK
        (0, 5, 5, 1, "center"),   # 13: LIKELY_HIRES
        (0, 6, 6, 1, "center"),   # 14: SUSPICIOUS / WARN
        (0, 7, 7, 1, "center"),   # 15: FAKE_HIRES / ALERT
        (0, 8, 8, 1, "center"),   # 16: LOSSY_TRANSCODE
        (0, 9, 9, 1, "center"),   # 17: AUTHENTIC_CD / INFO
        (0, 10, 10, 1, "center"), # 18: LOSSY_NATIVE
    ]

    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
        f'<numFmts count="{len(num_fmts)}">',
    ]
    for nid, code in num_fmts:
        parts.append(f'<numFmt numFmtId="{nid}" formatCode="{_xml_attr(code)}"/>')
    parts.append("</numFmts>")

    parts.append(f'<fonts count="{len(fonts)}">')
    for sz, name, rgb, bold in fonts:
        b_tag = "<b/>" if bold else ""
        parts.append(
            f'<font>{b_tag}<sz val="{sz}"/><color rgb="{rgb}"/><name val="{name}"/></font>'
        )
    parts.append("</fonts>")

    parts.append(f'<fills count="{len(fills)}">')
    for pat, rgb in fills:
        if rgb:
            parts.append(
                f'<fill><patternFill patternType="{pat}">'
                f'<fgColor rgb="{rgb}"/><bgColor indexed="64"/></patternFill></fill>'
            )
        else:
            parts.append(f'<fill><patternFill patternType="{pat}"/></fill>')
    parts.append("</fills>")

    parts.append(borders_xml)
    parts.append('<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>')
    parts.append(f'<cellXfs count="{len(xfs)}">')
    for nfid, fid, flid, bid, align in xfs:
        parts.append(
            f'<xf numFmtId="{nfid}" fontId="{fid}" fillId="{flid}" borderId="{bid}" '
            f'xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">'
            f'<alignment horizontal="{align}" vertical="center"/></xf>'
        )
    parts.append("</cellXfs>")
    parts.append('<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>')
    parts.append("</styleSheet>")
    return "".join(parts)


class _CellSpec:
    """Lightweight cell representation."""

    __slots__ = ("kind", "value", "style", "formula", "cached")

    def __init__(
        self,
        kind: str,
        value: Any,
        style: int = STYLE_TEXT,
        formula: Optional[str] = None,
        cached: Any = None,
    ) -> None:
        self.kind = kind  # "s", "n", "b", "f"
        self.value = value
        self.style = style
        self.formula = formula
        self.cached = cached


def _s(val: Any, style: int = STYLE_TEXT) -> _CellSpec:
    return _CellSpec("s", _clean_xml_text(val), style)


def _n(val: float, style: int = STYLE_DEC1) -> _CellSpec:
    return _CellSpec("n", _safe_num(val), style)


def _f(formula: str, cached: float, style: int = STYLE_KPI_VAL_DEC1) -> _CellSpec:
    return _CellSpec("f", None, style, formula=formula, cached=_safe_num(cached))


def _render_sheet_xml(
    rows: List[List[Optional[_CellSpec]]],
    ss: _SharedStrings,
    col_widths: Sequence[float],
    freeze_row: int = 0,
    table_rid: Optional[str] = None,
) -> str:
    max_row = max(1, len(rows))
    max_col = max([len(r) for r in rows] + [len(col_widths), 1])
    dim = f"A1:{_col_letter(max_col)}{max_row}"

    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        f'<dimension ref="{dim}"/>',
    ]

    if freeze_row > 0:
        parts.append(
            f'<sheetViews><sheetView tabSelected="0" workbookViewId="0">'
            f'<pane ySplit="{freeze_row}" topLeftCell="A{freeze_row + 1}" '
            f'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>'
        )
    else:
        parts.append('<sheetViews><sheetView workbookViewId="0"/></sheetViews>')

    parts.append('<sheetFormatPr defaultRowHeight="20"/>')
    if col_widths:
        parts.append("<cols>")
        for i, w in enumerate(col_widths, start=1):
            parts.append(
                f'<col min="{i}" max="{i}" width="{max(6.0, min(65.0, w)):.1f}" customWidth="1"/>'
            )
        parts.append("</cols>")

    parts.append("<sheetData>")
    for r_idx, row in enumerate(rows, start=1):
        ht = ' ht="24" customHeight="1"' if r_idx == 1 and freeze_row == 1 else ""
        parts.append(f'<row r="{r_idx}"{ht}>')
        for c_idx, cell in enumerate(row, start=1):
            if cell is None:
                continue
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if cell.kind == "s":
                s_idx = ss.index(cell.value)
                parts.append(f'<c r="{ref}" t="s" s="{cell.style}"><v>{s_idx}</v></c>')
            elif cell.kind == "n":
                parts.append(f'<c r="{ref}" s="{cell.style}"><v>{cell.value}</v></c>')
            elif cell.kind == "f":
                parts.append(
                    f'<c r="{ref}" s="{cell.style}"><f>{escape(cell.formula or "")}</f>'
                    f'<v>{cell.cached}</v></c>'
                )
        parts.append("</row>")
    parts.append("</sheetData>")

    if table_rid:
        parts.append(f'<tableParts count="1"><tablePart r:id="{table_rid}"/></tableParts>')
    parts.append("</worksheet>")
    return "".join(parts)


def _render_table_xml(
    table_id: int,
    table_name: str,
    headers: Sequence[str],
    row_count: int,
) -> str:
    end_col = _col_letter(len(headers))
    end_row = max(2, row_count)
    ref = f"A1:{end_col}{end_row}"
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        f'<table xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        f'id="{table_id}" name="{_xml_attr(table_name)}" displayName="{_xml_attr(table_name)}" '
        f'ref="{ref}" totalsRowShown="0">',
        f'<autoFilter ref="{ref}"/>',
        f'<tableColumns count="{len(headers)}">',
    ]
    for idx, h in enumerate(headers, start=1):
        parts.append(f'<tableColumn id="{idx}" name="{_xml_attr(h)}"/>')
    parts.append("</tableColumns>")
    parts.append(
        '<tableStyleInfo name="TableStyleMedium9" showFirstColumn="0" '
        'showLastColumn="0" showRowStripes="1" showColumnStripes="0"/>'
    )
    parts.append("</table>")
    return "".join(parts)


_ANALYSIS_HEADERS = [
    "No",
    "診断結果",
    "フェイクスコア",
    "HiRes Score",
    "HiRes Rank",
    "信頼度",
    "ハイレゾ公称",
    "ファイル名",
    "フォルダー",
    "コンテナ",
    "コーデック",
    "長さ(秒)",
    "サイズ(MB)",
    "ch",
    "公称SR(Hz)",
    "実効SR(Hz)",
    "カットオフ(Hz)",
    "SR乖離(%)",
    "公称bit",
    "アクティブbit",
    "実効bit",
    "bit乖離(bit)",
    "bit乖離(%)",
    "動的ENOB",
    "公称kbps",
    "実効kbps",
    "kbps乖離(kbps)",
    "kbps乖離(%)",
    "ロスィ由来確率(%)",
    "ブリックウォール(dB/kHz)",
    "超高域SNR(dB)",
    "超高域相関(r)",
    "ミラーエイリアス",
    "Peak(dBFS)",
    "TruePeak(dBTP)",
    "RMS(dBFS)",
    "LUFS",
    "DR(dB)",
    "クリップ率(%)",
    "L/R相関",
    "デュアルモノ",
    "推定元コーデック",
    "ロスィ指紋(%)",
    "SwissCheese",
    "ディザ種別",
    "遷移幅(Hz)",
    "シーム段差(dB)",
    "エキサイタ(%)",
    "時間一貫性(%)",
    "LRA(LU)",
    "ISP超過(dB)",
    "高域ステレオ崩壊(dB)",
    "重心(Hz)",
    "エンコーダ",
    "HS_帯域(3000)",
    "HS_bit(2500)",
    "HS_動的(1800)",
    "HS_kbps(1000)",
    "HS_空間(900)",
    "HS_完全性(800)",
    "診断サマリー",
]


def _analysis_col(header_name: str) -> str:
    return _col_letter(_ANALYSIS_HEADERS.index(header_name) + 1)


def _compute_col_widths(rows: List[List[Optional[_CellSpec]]], min_w: float = 10.0) -> List[float]:
    if not rows:
        return []
    n_cols = max(len(r) for r in rows)
    widths = [min_w] * n_cols
    for r in rows[:200]:
        for idx, c in enumerate(r):
            if c is None:
                continue
            if c.kind == "s":
                txt = str(c.value)
                # CJK characters occupy ~1.8 width units
                est = sum(1.8 if ord(ch) > 127 else 1.05 for ch in txt) + 3.5
                widths[idx] = max(widths[idx], min(52.0, est))
            else:
                widths[idx] = max(widths[idx], 13.0)
    return widths


def _build_analysis_rows(reports: List[AnalysisReport]) -> List[List[Optional[_CellSpec]]]:
    rows: List[List[Optional[_CellSpec]]] = [[_s(h, STYLE_TBL_HEADER) for h in _ANALYSIS_HEADERS]]
    if not reports:
        # Excel Tables require at least 1 data row
        empty: List[Optional[_CellSpec]] = [_s("", STYLE_TEXT) for _ in _ANALYSIS_HEADERS]
        rows.append(empty)
        return rows

    for idx, r in enumerate(reports, start=1):
        m = r.metadata
        s = r.spectrum
        b = r.bitdepth
        br = r.bitrate
        d = r.dynamics
        st = r.stereo
        dg = r.diagnosis
        fore = r.forensics
        v_style = STYLE_VERDICT_MAP.get(dg.verdict, STYLE_TEXT)
        score_style = STYLE_INT
        if dg.fake_score >= 60:
            score_style = 15
        elif dg.fake_score >= 30:
            score_style = 14
        grade_style = {
            "SSS": 12,
            "SS": 17,
            "S": 12,
            "A": 13,
            "B": 18,
            "C": 18,
            "D": 14,
            "F": 15,
        }.get(dg.hires_grade, 18)
        brk = dg.hires_score_breakdown

        rows.append(
            [
                _n(idx, STYLE_INT),
                _s(dg.verdict.label_ja, v_style),
                _n(dg.fake_score, score_style),
                _n(dg.hires_score, grade_style),
                _s(dg.hires_grade, grade_style),
                _s(dg.confidence, STYLE_TEXT),
                _s("Yes" if dg.claims_hires else "No", STYLE_TEXT),
                _s(m.file_name, STYLE_TEXT),
                _s(str(Path(m.file_path).parent), STYLE_TEXT),
                _s(m.container_format, STYLE_TEXT),
                _s(m.codec_name, STYLE_TEXT),
                _n(m.duration_sec, STYLE_DEC2),
                _n(m.file_size_bytes / (1024.0 * 1024.0), STYLE_DEC2),
                _n(m.channels, STYLE_INT),
                _n(m.sample_rate_hz, STYLE_INT),
                _n(s.effective_sr_hz, STYLE_INT),
                _n(s.cutoff_hz, STYLE_DEC1),
                _n(s.sr_deviation_pct, STYLE_SIGNED1),
                _n(m.reported_bit_depth, STYLE_INT),
                _n(b.active_bits, STYLE_INT),
                _n(b.estimated_effective_bits, STYLE_DEC1),
                _n(b.bit_deviation, STYLE_SIGNED1),
                _n(b.bit_deviation_pct, STYLE_SIGNED1),
                _n(b.dynamic_enob, STYLE_DEC2),
                _n(br.reported_kbps, STYLE_DEC1),
                _n(br.estimated_kbps, STYLE_DEC1),
                _n(br.kbps_deviation, STYLE_SIGNED1),
                _n(br.kbps_deviation_pct, STYLE_SIGNED1),
                _n(br.lossy_transcode_prob, STYLE_DEC1),
                _n(s.brickwall_slope_db_per_khz, STYLE_DEC1),
                _n(s.ultrasonic_snr_db, STYLE_DEC1),
                _n(s.ultrasonic_temporal_corr, STYLE_DEC3),
                _n(s.mirror_aliasing_score, STYLE_DEC3),
                _n(d.sample_peak_dbfs, STYLE_DEC2),
                _n(d.true_peak_dbtp, STYLE_DEC2),
                _n(d.integrated_rms_dbfs, STYLE_DEC2),
                _n(d.approx_lufs, STYLE_DEC2),
                _n(d.dr_score_db, STYLE_DEC2),
                _n(d.clipped_ratio_pct, STYLE_DEC3),
                _n(st.correlation, STYLE_DEC3),
                _s("Yes" if st.is_dual_mono else "No", STYLE_TEXT),
                _s(fore.suspected_codec, STYLE_TEXT),
                _n(fore.lossy_fingerprint_score, STYLE_DEC1),
                _n(fore.swiss_cheese_score, STYLE_DEC1),
                _s(b.dither_type, STYLE_TEXT),
                _n(fore.transition_width_hz, STYLE_DEC1),
                _n(fore.seam_discontinuity_db, STYLE_DEC1),
                _n(fore.exciter_score, STYLE_DEC1),
                _n(fore.ultrasonic_active_ratio_pct, STYLE_DEC1),
                _n(d.lra_lu, STYLE_DEC2),
                _n(d.isp_overshoot_db, STYLE_DEC2),
                _n(st.hf_stereo_collapse_db, STYLE_DEC2),
                _n(fore.spectral_centroid_hz, STYLE_DEC1),
                _s(m.encoder_tool or "", STYLE_TEXT),
                _n(brk.get("bandwidth_ultrasonic", 0), STYLE_INT),
                _n(brk.get("bitdepth_precision", 0), STYLE_INT),
                _n(brk.get("dynamics_mastering", 0), STYLE_INT),
                _n(brk.get("bitrate_efficiency", 0), STYLE_INT),
                _n(brk.get("spatial_phase", 0), STYLE_INT),
                _n(brk.get("forensic_integrity", 0), STYLE_INT),
                _s(dg.summary, STYLE_TEXT),
            ]
        )
    return rows


def _build_findings_rows(reports: List[AnalysisReport]) -> Tuple[List[str], List[List[Optional[_CellSpec]]]]:
    headers = ["ファイル名", "診断結果", "重要度", "カテゴリ", "診断ポイント", "詳細"]
    rows: List[List[Optional[_CellSpec]]] = [[_s(h, STYLE_TBL_HEADER) for h in headers]]
    for r in reports:
        v_style = STYLE_VERDICT_MAP.get(r.diagnosis.verdict, STYLE_TEXT)
        for f in r.diagnosis.findings:
            sev_style = STYLE_SEV_MAP.get(f.severity, STYLE_TEXT)
            rows.append(
                [
                    _s(r.metadata.file_name, STYLE_TEXT),
                    _s(r.diagnosis.verdict.label_ja, v_style),
                    _s(f.severity, sev_style),
                    _s(f.category, STYLE_TEXT),
                    _s(f.title, STYLE_TEXT),
                    _s(f.detail, STYLE_TEXT),
                ]
            )
    if len(rows) == 1:
        rows.append([_s("", STYLE_TEXT) for _ in headers])
    return headers, rows


def _build_band_rows(reports: List[AnalysisReport]) -> Tuple[List[str], List[List[Optional[_CellSpec]]]]:
    band_keys: List[str] = []
    seen = set()
    for r in reports:
        for k in r.spectrum.band_energy_dbfs.keys():
            if k not in seen:
                seen.add(k)
                band_keys.append(k)
    if not band_keys:
        band_keys = [
            "Sub-Bass (<60Hz)",
            "Bass (60-250Hz)",
            "Mid (250Hz-4kHz)",
            "High (4-16kHz)",
            "Air (16-20kHz)",
            "CD-Edge (20-22.05kHz)",
        ]
    headers = ["ファイル名", "診断結果", "カットオフ(Hz)"] + band_keys
    rows: List[List[Optional[_CellSpec]]] = [[_s(h, STYLE_TBL_HEADER) for h in headers]]
    for r in reports:
        v_style = STYLE_VERDICT_MAP.get(r.diagnosis.verdict, STYLE_TEXT)
        row: List[Optional[_CellSpec]] = [
            _s(r.metadata.file_name, STYLE_TEXT),
            _s(r.diagnosis.verdict.label_ja, v_style),
            _n(r.spectrum.cutoff_hz, STYLE_DEC1),
        ]
        for bk in band_keys:
            val = r.spectrum.band_energy_dbfs.get(bk)
            row.append(_n(val, STYLE_DEC2) if val is not None else _s("", STYLE_TEXT))
        rows.append(row)
    if len(rows) == 1:
        rows.append([_s("", STYLE_TEXT) for _ in headers])
    return headers, rows


def _build_summary_rows(reports: List[AnalysisReport], data_end_row: int) -> List[List[Optional[_CellSpec]]]:
    n = len(reports)
    end_r = max(2, data_end_row)
    rows: List[List[Optional[_CellSpec]]] = [
        [_s("AntiFakeHiRes 解析管理サマリー (for Excel)", STYLE_TITLE)],
        [_s(f"生成日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", STYLE_TEXT), _s(f"対象ファイル数: {n}", STYLE_TEXT)],
        [],
        [_s("バッチ KPI 指標", STYLE_TBL_HEADER), _s("値", STYLE_TBL_HEADER), _s("備考", STYLE_TBL_HEADER)],
    ]

    avg_score = sum(r.diagnosis.fake_score for r in reports) / n if n else 0.0
    max_score = max((r.diagnosis.fake_score for r in reports), default=0)
    avg_hs = sum(r.diagnosis.hires_score for r in reports) / n if n else 0.0
    max_hs = max((r.diagnosis.hires_score for r in reports), default=0)
    avg_kbps_dev = sum(r.bitrate.kbps_deviation_pct for r in reports) / n if n else 0.0
    min_kbps_dev = min((r.bitrate.kbps_deviation_pct for r in reports), default=0.0)
    avg_bit_dev = sum(r.bitdepth.bit_deviation for r in reports) / n if n else 0.0
    min_bit_dev = min((r.bitdepth.bit_deviation for r in reports), default=0.0)

    c_verdict = _analysis_col("診断結果")
    c_file = _analysis_col("ファイル名")
    c_fake = _analysis_col("フェイクスコア")
    c_hs = _analysis_col("HiRes Score")
    c_kbps_dev = _analysis_col("kbps乖離(%)")
    c_bit_dev = _analysis_col("bit乖離(bit)")

    kpis = [
        ("解析ファイル総数", f"COUNTA(AnalysisData!{c_file}2:{c_file}{end_r})", float(n), STYLE_KPI_VAL_INT, "AnalysisData シートの総レコード数"),
        ("平均 HiRes Score", f"AVERAGE(AnalysisData!{c_hs}2:{c_hs}{end_r})", avg_hs, STYLE_KPI_VAL_DEC1, "10,000点満点の厳格ハイレゾ総合評価"),
        ("最高 HiRes Score", f"MAX(AnalysisData!{c_hs}2:{c_hs}{end_r})", float(max_hs), STYLE_KPI_VAL_INT, "バッチ内の最高ハイレゾスコア"),
        ("平均フェイクスコア", f"AVERAGE(AnalysisData!{c_fake}2:{c_fake}{end_r})", avg_score, STYLE_KPI_VAL_DEC1, "0〜100 (高いほどアップコンバート疑い強)"),
        ("最大フェイクスコア", f"MAX(AnalysisData!{c_fake}2:{c_fake}{end_r})", float(max_score), STYLE_KPI_VAL_INT, "バッチ内で最も疑わしいスコア"),
        ("平均 kbps 乖離率 (%)", f"AVERAGE(AnalysisData!{c_kbps_dev}2:{c_kbps_dev}{end_r})", avg_kbps_dev, STYLE_SIGNED1, "マイナス値が大きいほど実効情報量が不足"),
        ("最小 kbps 乖離率 (%)", f"MIN(AnalysisData!{c_kbps_dev}2:{c_kbps_dev}{end_r})", min_kbps_dev, STYLE_SIGNED1, "最も乖離が大きいファイル"),
        ("平均 bit 乖離 (bit)", f"AVERAGE(AnalysisData!{c_bit_dev}2:{c_bit_dev}{end_r})", avg_bit_dev, STYLE_SIGNED1, "公称bit深度との差"),
        ("最小 bit 乖離 (bit)", f"MIN(AnalysisData!{c_bit_dev}2:{c_bit_dev}{end_r})", min_bit_dev, STYLE_SIGNED1, "ゼロパディング・再量子化による不足"),
    ]
    for label, formula, cached, st, note in kpis:
        rows.append([_s(label, STYLE_KPI_LABEL), _f(formula, cached, st), _s(note, STYLE_TEXT)])

    rows.append([])
    rows.append([_s("診断カテゴリ", STYLE_TBL_HEADER), _s("件数", STYLE_TBL_HEADER), _s("割合 (%)", STYLE_TBL_HEADER)])

    for idx, v in enumerate(Verdict):
        row_num = len(rows) + 1
        cnt = sum(1 for r in reports if r.diagnosis.verdict == v)
        pct = (cnt / float(n) * 100.0) if n > 0 else 0.0
        v_style = STYLE_VERDICT_MAP.get(v, STYLE_TEXT)
        rows.append(
            [
                _s(v.label_ja, v_style),
                _f(f'COUNTIF(AnalysisData!${c_verdict}$2:${c_verdict}${end_r}, A{row_num})', float(cnt), STYLE_INT),
                _f(f"IF($B$5>0, B{row_num}/$B$5*100, 0)", pct, STYLE_DEC1),
            ]
        )
    return rows


def export_for_excel_csv(reports: List[AnalysisReport], output_path: str | Path) -> Path:
    """Write Excel-friendly UTF-8-BOM CSV with all management columns."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = _build_analysis_rows(reports)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_ANALYSIS_HEADERS)
        for row in rows[1:]:
            if not reports:
                continue
            out = []
            for c in row:
                if c is None:
                    out.append("")
                elif c.kind == "n":
                    if c.style == STYLE_INT:
                        out.append(str(int(round(c.value))))
                    elif c.style == STYLE_DEC3:
                        out.append(f"{c.value:.3f}")
                    elif c.style == STYLE_DEC2:
                        out.append(f"{c.value:.2f}")
                    else:
                        out.append(f"{c.value:.1f}")
                else:
                    out.append(str(c.value))
            writer.writerow(out)
    return target


def export_for_excel(reports: List[AnalysisReport], output_path: str | Path) -> Path:
    """
    Export analysis reports in an Excel-optimized format.

    If `output_path` ends with `.csv`, writes UTF-8-BOM CSV.
    Otherwise writes a multi-sheet OOXML `.xlsx` workbook with Excel Tables,
    AutoFilter, frozen headers, semantic colors, and live formulas.
    """
    target = Path(output_path)
    if target.suffix.lower() == ".csv":
        return export_for_excel_csv(reports, target)

    target.parent.mkdir(parents=True, exist_ok=True)
    ss = _SharedStrings()

    analysis_rows = _build_analysis_rows(reports)
    findings_headers, findings_rows = _build_findings_rows(reports)
    band_headers, band_rows = _build_band_rows(reports)
    summary_rows = _build_summary_rows(reports, len(analysis_rows))

    summary_xml = _render_sheet_xml(summary_rows, ss, [30.0, 18.0, 48.0], freeze_row=0)
    analysis_xml = _render_sheet_xml(
        analysis_rows,
        ss,
        _compute_col_widths(analysis_rows, min_w=10.5),
        freeze_row=1,
        table_rid="rId1",
    )
    findings_xml = _render_sheet_xml(
        findings_rows,
        ss,
        _compute_col_widths(findings_rows, min_w=12.0),
        freeze_row=1,
        table_rid="rId1",
    )
    band_xml = _render_sheet_xml(
        band_rows,
        ss,
        _compute_col_widths(band_rows, min_w=15.0),
        freeze_row=1,
        table_rid="rId1",
    )

    table1_xml = _render_table_xml(1, "AnalysisTable", _ANALYSIS_HEADERS, len(analysis_rows))
    table2_xml = _render_table_xml(2, "FindingsTable", findings_headers, len(findings_rows))
    table3_xml = _render_table_xml(3, "BandEnergyTable", band_headers, len(band_rows))

    styles_xml = _build_styles_xml()
    shared_strings_xml = ss.to_xml()

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet4.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/tables/table1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.table+xml"/>'
        '<Override PartName="/xl/tables/table2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.table+xml"/>'
        '<Override PartName="/xl/tables/table3.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.table+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        "</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        '<sheet name="Summary" sheetId="1" r:id="rId1"/>'
        '<sheet name="AnalysisData" sheetId="2" r:id="rId2"/>'
        '<sheet name="Findings" sheetId="3" r:id="rId3"/>'
        '<sheet name="BandEnergy" sheetId="4" r:id="rId4"/>'
        "</sheets>"
        "</workbook>"
    )

    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet3.xml"/>'
        '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet4.xml"/>'
        '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '<Relationship Id="rId6" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        "</Relationships>"
    )

    def _sheet_table_rels(table_num: int) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/table" '
            f'Target="../tables/table{table_num}.xml"/>'
            "</Relationships>"
        )

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/sharedStrings.xml", shared_strings_xml)
        zf.writestr("xl/worksheets/sheet1.xml", summary_xml)
        zf.writestr("xl/worksheets/sheet2.xml", analysis_xml)
        zf.writestr("xl/worksheets/sheet3.xml", findings_xml)
        zf.writestr("xl/worksheets/sheet4.xml", band_xml)
        zf.writestr("xl/worksheets/_rels/sheet2.xml.rels", _sheet_table_rels(1))
        zf.writestr("xl/worksheets/_rels/sheet3.xml.rels", _sheet_table_rels(2))
        zf.writestr("xl/worksheets/_rels/sheet4.xml.rels", _sheet_table_rels(3))
        zf.writestr("xl/tables/table1.xml", table1_xml)
        zf.writestr("xl/tables/table2.xml", table2_xml)
        zf.writestr("xl/tables/table3.xml", table3_xml)

    return target
