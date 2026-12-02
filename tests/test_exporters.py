"""Verification tests for multi-audience exporters (for Excel, for AI, for Analyst)."""

from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf

from antifakehires.analyzer.pipeline import analyze_file
from antifakehires.exporter import (
    export_for_ai,
    export_for_ai_bundle,
    export_for_analyst,
    export_for_excel,
)
from antifakehires.models import AppSettings


class ExportersTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.settings = AppSettings(fft_size=4096)

        # 1. Genuine 24/96 track with '&' in filename to test XML/HTML escaping
        rng = np.random.default_rng(7)
        n96 = 96000 * 3
        t96 = np.arange(n96, dtype=np.float64) / 96000.0
        env96 = 0.25 + 0.55 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.25 * t96)) ** 2
        sig_l = np.zeros(n96, dtype=np.float64)
        sig_r = np.zeros(n96, dtype=np.float64)
        for idx, f in enumerate(np.geomspace(110.0, 42000.0, 42)):
            amp = (0.045 / (1.0 + 0.04 * idx)) * (1.0 if f < 22000 else 0.55)
            ph_l = rng.uniform(0, 2 * np.pi)
            sig_l += amp * np.sin(2.0 * np.pi * f * t96 + ph_l)
            sig_r += amp * np.sin(2.0 * np.pi * f * t96 + ph_l + 0.35)
        for ch_arr, out_arr in ((rng.normal(0.0, 1.0, n96), sig_l), (rng.normal(0.0, 1.0, n96), sig_r)):
            sp = np.fft.rfft(ch_arr)
            fr = np.fft.rfftfreq(n96, 1.0 / 96000.0)
            mask = (fr >= 300.0) & (fr <= 42000.0)
            sp[~mask] = 0.0
            sp[mask] *= 0.03 * np.exp(-fr[mask] / 33600.0)
            out_arr += np.fft.irfft(sp, n=n96)
        stereo96 = np.stack([sig_l * env96, sig_r * env96], axis=1) + rng.normal(0.0, 1e-6, (n96, 2))
        stereo96 *= 0.85 / max(1e-12, float(np.max(np.abs(stereo96))))
        p_gen = cls.dir / "Track01 & Test_96k.flac"
        sf.write(p_gen, stereo96, 96000, subtype="PCM_24")

        # 2. Zero-padded 16-in-24 44.1kHz WAV
        t44 = np.arange(44100 * 2, dtype=np.float64) / 44100.0
        s44 = 0.5 * np.sin(2.0 * np.pi * 880.0 * t44) + 0.1 * np.sin(2.0 * np.pi * 15000.0 * t44)
        i16 = np.clip(np.round(s44 * 32768.0), -32768, 32767).astype(np.int32)
        i32_zp = np.stack([i16 << 16, i16 << 16], axis=1)
        p_fake = cls.dir / "Track02_ZeroPad.wav"
        sf.write(p_fake, i32_zp, 44100, subtype="PCM_24")

        # 3. Silent edge case
        p_sil = cls.dir / "Track03_Silent.wav"
        sf.write(p_sil, np.zeros((44100, 2), dtype=np.float64), 44100, subtype="PCM_16")

        cls.reports = [
            analyze_file(str(p_gen), cls.settings),
            analyze_file(str(p_fake), cls.settings),
            analyze_file(str(p_sil), cls.settings),
        ]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_export_for_excel_xlsx_and_csv(self) -> None:
        xlsx_path = self.dir / "report_excel.xlsx"
        csv_path = self.dir / "report_excel.csv"

        out_x = export_for_excel(self.reports, xlsx_path)
        self.assertTrue(out_x.is_file() and out_x.stat().st_size > 2000)

        with zipfile.ZipFile(out_x, "r") as zf:
            self.assertIsNone(zf.testzip())
            names = set(zf.namelist())
            expected_parts = {
                "[Content_Types].xml",
                "_rels/.rels",
                "xl/workbook.xml",
                "xl/_rels/workbook.xml.rels",
                "xl/styles.xml",
                "xl/sharedStrings.xml",
                "xl/worksheets/sheet1.xml",
                "xl/worksheets/sheet2.xml",
                "xl/worksheets/sheet3.xml",
                "xl/worksheets/sheet4.xml",
                "xl/tables/table1.xml",
                "xl/tables/table2.xml",
                "xl/tables/table3.xml",
            }
            self.assertTrue(expected_parts.issubset(names))

            # Validate all XML / rels parts parse cleanly
            for name in names:
                if name.endswith(".xml") or name.endswith(".rels"):
                    ET.fromstring(zf.read(name))

            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            sheet_names = [el.attrib.get("name") for el in wb.iter() if el.tag.endswith("}sheet")]
            self.assertEqual(sheet_names, ["Summary", "AnalysisData", "Findings", "BandEnergy"])

            # Verify tables exist with expected displayName
            table_names = []
            for tname in ("xl/tables/table1.xml", "xl/tables/table2.xml", "xl/tables/table3.xml"):
                root = ET.fromstring(zf.read(tname))
                table_names.append(root.attrib.get("displayName"))
            self.assertEqual(table_names, ["AnalysisTable", "FindingsTable", "BandEnergyTable"])

            # Verify Summary has live formulas + cached <v> values (including HiRes Score)
            s1 = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
            formulas = [el.text for el in s1.iter() if el.tag.endswith("}f")]
            self.assertTrue(any(f and "COUNTIF(" in f for f in formulas))
            self.assertTrue(any(f and "AVERAGE(" in f for f in formulas))
            sst_txt = zf.read("xl/sharedStrings.xml").decode("utf-8", errors="ignore")
            self.assertIn("HiRes Score", sst_txt)
            self.assertIn("平均 HiRes Score", sst_txt)

        # Verify CSV fallback
        out_c = export_for_excel(self.reports, csv_path)
        raw_bytes = out_c.read_bytes()
        self.assertTrue(raw_bytes.startswith(b"\xef\xbb\xbf"))
        txt = raw_bytes.decode("utf-8-sig")
        self.assertIn("Track01 & Test_96k.flac", txt)
        self.assertIn("Track02_ZeroPad.wav", txt)

    def test_export_for_ai_compact_default_and_full_legacy(self) -> None:
        compact_json = self.dir / "report_ai_compact.json"
        compact_md = self.dir / "report_ai_compact.md"
        compact_jsonl = self.dir / "report_ai_compact.jsonl"
        full_json = self.dir / "report_ai_full.json"
        full_md = self.dir / "report_ai_full.md"

        # Default mode is compact
        out_cj = export_for_ai(self.reports, compact_json, settings=self.settings)
        cj_text = out_cj.read_text(encoding="utf-8")
        cj_data = json.loads(cj_text)
        self.assertEqual(cj_data["schema_version"], "antifakehires-ai/2.0")
        self.assertEqual(cj_data["detail_level"], "compact")
        self.assertIn("metric_glossary", cj_data)
        self.assertEqual(cj_data["batch_summary"]["total_tracks"], 3)
        self.assertEqual(len(cj_data["tracks"]), 3)

        t_zp = cj_data["tracks"][1]
        self.assertIn("is_zero_padded", t_zp["diag"]["flags"])
        self.assertIn("hs", cj_data["tracks"][0]["diag"])
        self.assertIn("grade", cj_data["tracks"][0]["diag"])
        self.assertIn("hs_brk", cj_data["tracks"][0]["diag"])
        self.assertGreater(len(t_zp["bit"]["dead_bits"]), 0)
        self.assertGreater(len(cj_data["tracks"][0]["spec"]["p95_khz_db"]), 6)
        self.assertIn("lra", cj_data["tracks"][0]["dyn"])
        self.assertIn("forensics", cj_data["tracks"][0])

        # Compact JSONL
        out_jl = export_for_ai(self.reports, compact_jsonl, settings=self.settings)
        jl_lines = [ln for ln in out_jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(jl_lines), 4)
        meta_obj = json.loads(jl_lines[0])
        self.assertEqual(meta_obj["type"], "batch_meta")
        row0 = json.loads(jl_lines[1])
        self.assertEqual(row0["type"], "track")
        self.assertEqual(row0["file"]["name"], "Track01 & Test_96k.flac")

        # Compact Markdown
        out_cm = export_for_ai(self.reports, compact_md, settings=self.settings)
        cm_txt = out_cm.read_text(encoding="utf-8")
        self.assertIn("AntiFakeHiRes AI Forensic Report", cm_txt)
        self.assertIn("Track01 & Test_96k.flac", cm_txt)
        self.assertIn("Sampled P95 Spectrum (kHz:dB)", cm_txt)

        # Full legacy mode still works cleanly and compact is much smaller (<35%)
        out_fj = export_for_ai(self.reports, full_json, settings=self.settings, detail_level="full")
        fj_text = out_fj.read_text(encoding="utf-8")
        fj_data = json.loads(fj_text)
        self.assertEqual(fj_data["schema_version"], "antifakehires-ai/1.0")
        self.assertEqual(fj_data["batch_summary"]["total_tracks"], 3)
        self.assertIn("hires_score_0_to_10000", fj_data["tracks"][0]["diagnosis"])
        self.assertIn("hires_grade", fj_data["tracks"][0]["diagnosis"])
        self.assertTrue(fj_data["tracks"][1]["diagnosis"]["flags"]["is_zero_padded"])
        self.assertGreater(len(fj_data["tracks"][1]["bitdepth"]["dead_bit_positions_1based"]), 0)
        self.assertGreater(len(fj_data["tracks"][0]["spectrum"]["spectral_profile_sampled"]), 8)
        self.assertIn("advanced_forensics", fj_data["tracks"][0])
        self.assertIn("lra_lu", fj_data["tracks"][0]["dynamics_and_stereo"])

        self.assertLess(len(cj_text), len(fj_text) * 0.35)

        out_fm = export_for_ai(self.reports, full_md, settings=self.settings, detail_level="full")
        fm_txt = out_fm.read_text(encoding="utf-8")
        self.assertIn("AntiFakeHiRes AI Forensic Context Report", fm_txt)
        self.assertLess(len(cm_txt), len(fm_txt) * 0.65)

    def test_export_for_ai_flagged_only_and_zero_flagged(self) -> None:
        flagged_json = self.dir / "report_ai_flagged.json"
        res = export_for_ai_bundle(
            self.reports,
            flagged_json,
            settings=self.settings,
            detail_level="flagged_only",
        )
        data = json.loads(res.files[0].read_text(encoding="utf-8"))
        self.assertEqual(data["batch_summary"]["total_tracks"], 3)
        self.assertLess(data["batch_summary"]["included_tracks"], 3)
        self.assertEqual(len(data["tracks"]), data["batch_summary"]["included_tracks"])
        self.assertGreater(data["batch_summary"]["omitted_clean_tracks"], 0)
        for tr in data["tracks"]:
            self.assertTrue(tr["diag"].get("is_flagged"))

        # Edge case: 0 flagged tracks (authentic 96k only)
        clean_only_md = self.dir / "report_ai_clean_only.md"
        res_clean = export_for_ai_bundle(
            [self.reports[0]],
            clean_only_md,
            settings=self.settings,
            detail_level="flagged_only",
        )
        self.assertEqual(res_clean.included_tracks, 0)
        clean_txt = res_clean.files[0].read_text(encoding="utf-8")
        self.assertIn("passed inspection with no fake or suspicious flags", clean_txt)

    def test_export_for_ai_auto_split_multiparts(self) -> None:
        many_reports = self.reports * 10  # 30 tracks

        for ext in (".json", ".md", ".jsonl"):
            base_path = self.dir / f"split_batch{ext}"
            res = export_for_ai_bundle(
                many_reports,
                base_path,
                settings=self.settings,
                detail_level="compact",
                max_chars_per_file=8000,
            )
            self.assertTrue(res.was_split, f"Expected auto-split for {ext}")
            self.assertGreaterEqual(len(res.files), 2)
            self.assertEqual(res.total_tracks, 30)
            self.assertEqual(res.included_tracks, 30)

            n_parts = len(res.files)
            reconstructed_count = 0
            for idx, part_path in enumerate(res.files, start=1):
                self.assertEqual(part_path.name, f"split_batch_part{idx}_of_{n_parts}{ext}")
                txt = part_path.read_text(encoding="utf-8")
                self.assertLessEqual(len(txt), 8000)

                if ext == ".json":
                    pdata = json.loads(txt)
                    self.assertEqual(pdata["part_info"]["part_index"], idx)
                    self.assertEqual(pdata["part_info"]["total_parts"], n_parts)
                    self.assertEqual(pdata["part_info"]["total_tracks_in_batch"], 30)
                    if idx == 1:
                        self.assertIn("metric_glossary", pdata)
                    else:
                        self.assertNotIn("metric_glossary", pdata)
                    reconstructed_count += len(pdata["tracks"])
                elif ext == ".jsonl":
                    lines = [json.loads(ln) for ln in txt.splitlines() if ln.strip()]
                    meta = lines[0]
                    self.assertEqual(meta["type"], "batch_meta")
                    self.assertEqual(meta["part_info"]["part_index"], idx)
                    if idx == 1:
                        self.assertIn("metric_glossary", meta)
                    else:
                        self.assertNotIn("metric_glossary", meta)
                    reconstructed_count += len(lines) - 1
                else:
                    self.assertIn(f"(Part {idx}/{n_parts}:", txt)
                    if idx == 1:
                        self.assertIn("- Glossary:", txt)
                    else:
                        self.assertNotIn("- Glossary:", txt)

            if ext in (".json", ".jsonl"):
                self.assertEqual(reconstructed_count, 30)

    def test_export_for_analyst_html_and_markdown(self) -> None:
        html_path = self.dir / "report_analyst.html"
        md_path = self.dir / "report_analyst.md"

        out_h = export_for_analyst(self.reports, html_path)
        html_txt = out_h.read_text(encoding="utf-8")
        self.assertIn("<!DOCTYPE html>", html_txt)
        self.assertIn("data:image/png;base64,", html_txt)
        self.assertIn("<svg", html_txt)
        self.assertIn("@media print", html_txt)
        # Escaping check for '&' in filename
        self.assertIn("Track01 &amp; Test_96k.flac", html_txt)
        self.assertIn("時間セグメント別 帯域一貫性", html_txt)
        self.assertIn("HiRes Score:", html_txt)

        out_m = export_for_analyst(self.reports, md_path)
        md_txt = out_m.read_text(encoding="utf-8")
        self.assertIn("AntiFakeHiRes 音響フォレンジック技術鑑定書", md_txt)
        self.assertIn("Track02_ZeroPad.wav", md_txt)
        self.assertIn("HiRes Score", md_txt)


if __name__ == "__main__":
    unittest.main()
