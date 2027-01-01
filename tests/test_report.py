"""Standalone reports: data correspondence, drawings and output safety."""

import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ringstrain import batch_csv
from ringstrain.report import render_report

BASE = Path(__file__).resolve().parents[1]


def content(html):
    page = html.read_text("utf-8")
    start = '<script type="application/json" id="data">'
    return json.loads(page.split(start)[1].split("</script>", 1)[0])


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "原始.csv"
        self.raw.write_text(
            "编号,化合物\n"
            "异构体,C1CCC2CCCCC2C1\n"
            "环氧乙烷,C1CO1\n"
            "含有</script><b>&的名称,C1CC1\n"
            "无环,CCC\n"
            "半个环,C1CC\n"
            "纯芳环,c1ccccc1\n",
            encoding="utf-8",
        )
        self.src = batch_csv(self.raw, column="化合物", include_details=True).output

    def test_data_consistency_and_stereochemistry(self):
        dest = render_report(self.src, name_column="编号", smiles_column="化合物")
        self.assertEqual(dest, self.src.with_suffix(".html"))
        data = content(dest)
        self.assertEqual(len(data), 6)
        row = data[0]
        self.assertTrue(row["image"].startswith("data:image/svg+xml;base64,"))
        self.assertIn("@", row["smiles"])
        self.assertTrue(row["assumed"])
        self.assertEqual(row["original"], "C1CCC2CCCCC2C1")
        self.assertEqual((row["low"], row["high"]), (1.0, 3.8))
        self.assertEqual(row["kind"], "known_isomers")
        self.assertIn("doi.org", row["url"])
        self.assertFalse(data[1]["assumed"])
        self.assertEqual(data[1]["value"], 26.55)
        self.assertEqual(data[3]["value"], 0.0)
        self.assertEqual(data[4]["smiles"], "C1CC")
        self.assertFalse(data[4]["image"])
        self.assertIsNone(data[5]["value"])
        self.assertTrue(data[5]["error"])

    def test_text_stays_literal_and_no_external_assets(self):
        with self.src.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        rows[1][rows[0].index("rse_source")] = "https://invalid.example/foo"
        with self.src.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows(rows)
        dest = render_report(self.src, name_column="编号")
        page, items = dest.read_text("utf-8"), content(dest)
        self.assertEqual(items[0]["url"], "")
        self.assertIn("</script><b>&", items[2]["name"])
        self.assertNotIn("</script><b>", page)
        self.assertNotIn("<script src", page)
        self.assertNotIn("<!--MOLECULE_DATA-->", page)
        self.assertIn("Content-Security-Policy", page)

    def test_cli_and_marked_bonds(self):
        dest = self.root / "报告 01.html"
        args = [
            sys.executable,
            "-m",
            "ringstrain.report",
            BASE / "examples/series.results.csv",
            "-o",
            dest,
        ]
        run = subprocess.run(
            args, cwd=BASE, capture_output=True, encoding="utf8", timeout=60, check=False
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        data = content(dest)
        self.assertEqual(len(data), 16)
        self.assertTrue(all(row["marked"] and row["image"] for row in data))
        self.assertTrue(all(row["value"] is not None for row in data))
        self.assertEqual(data[0]["name"], "环丙烷")
        self.assertEqual(data[0]["equation"], "C1CC1 + CC -> CCCCC")
        self.assertIn("螺环", data[-1]["types"])

    def test_malformed_input_and_conflicting_destinations(self):
        old = self.root / "old.html"
        old.write_text("previous", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            render_report(self.src, old)
        for bad, kw in [
            (self.raw, {}),
            (self.src, {"name_column": "不存在"}),
            (self.src, {"smiles_column": "不存在"}),
        ]:
            with self.assertRaises(ValueError):
                render_report(bad, old, overwrite=True, **kw)
            self.assertEqual(old.read_text("utf-8"), "previous")
        with self.assertRaises(ValueError):
            render_report(self.src, self.src, overwrite=True)
        with self.assertRaises(ValueError):
            render_report(self.src, self.root / "new.csv")
        self.assertFalse(list(self.root.glob(".rse-view-*")))
        render_report(self.src, old, overwrite=True)
        self.assertEqual(len(content(old)), 6)
