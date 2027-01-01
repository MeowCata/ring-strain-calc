"""CSV integrity and CLI behavior on both Python and native OS processes."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ringstrain import batch_csv

BASE = Path(__file__).resolve().parents[1]


def command(*args):
    return subprocess.run(
        [sys.executable, "-m", "ringstrain", *map(str, args)],
        cwd=BASE,
        capture_output=True,
        encoding="utf8",
        timeout=120,
        check=False,
    )


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "分子 表.csv"
        self.dest = self.root / "试验输出🧪.csv"
        self.rows = [
            ["001", "C1CC1", '中文,含"引号"'],
            ["002", "CCCC", "保留换行\n保留空白 "],
            ["003", "", ""],
            ["004", "C1CC", "闭环错误"],
            ["005", "c1ccccc1", "无适用方法"],
            ["006", "C1CO1", "最后一行"],
        ]
        with self.src.open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.writer(f)
            out.writerow(["ID", " SMILES ", "备注"])
            out.writerows(self.rows)

    def test_output_and_progress(self):
        log = []
        report = batch_csv(
            self.src,
            self.dest,
            include_details=True,
            progress=lambda n, r: log.append((n, r.status)),
        )
        self.assertEqual((report.total, report.successful, report.failed), (6, 3, 3))
        self.assertEqual(report.output, self.dest)
        self.assertEqual(log[-1], (6, "ok"))
        self.assertTrue(self.dest.read_bytes().startswith(b"\xef\xbb\xbf"))
        with self.dest.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.reader(f))
        self.assertEqual([r[:3] for r in records[1:]], self.rows)
        head, *data = records
        pos = head.index
        self.assertEqual(data[0][pos("rse_kcal_mol")], "27.600000")
        self.assertEqual(data[0][pos("rse_kj_mol")], "115.478400")
        self.assertEqual(data[1][pos("rse_kcal_mol")], "0.000000")
        self.assertEqual(data[2][pos("rse_kcal_mol")], "")
        self.assertTrue(data[3][pos("rse_error")])
        self.assertEqual(data[-1][pos("rse_method")], "rc4")
        self.assertIn("record", json.loads(data[-1][pos("rse_details")]))

    def test_no_overwriting_existing_or_source(self):
        original = self.src.read_bytes()
        self.dest.write_bytes(b"PREVIOUS")
        with self.assertRaises(FileExistsError):
            batch_csv(self.src, self.dest)
        with self.assertRaises(ValueError):
            batch_csv(self.src, self.src, overwrite=True)
        for kwargs in (
            {"overwrite": "false"},
            {"overwrite": 1},
            {"column": " "},
            {"include_details": "true"},
            {"progress": "disabled"},
        ):
            with self.assertRaises(ValueError):
                batch_csv(self.src, self.dest, **kwargs)
        self.assertEqual(self.src.read_bytes(), original)
        self.assertEqual(self.dest.read_bytes(), b"PREVIOUS")
        batch_csv(self.src, self.dest, overwrite=True)
        self.assertNotEqual(self.dest.read_bytes(), b"PREVIOUS")

    def test_no_overwriting_hardlink(self):
        try:
            os.link(self.src, self.dest)
        except OSError:
            self.skipTest("No hard links available")
        previous = self.src.read_bytes()
        with self.assertRaises(ValueError):
            batch_csv(self.src, self.dest, overwrite=True)
        self.assertEqual(self.src.read_bytes(), previous)

    def test_error_does_not_publish_partial_file(self):
        self.dest.write_bytes(b"old file")
        for inp in (
            b"smiles,id\nC1CC1,1\nC1CC1\n",
            b"SMILES, smiles \nCC,CC\n",
            b",x\nCC,CC\n",
            b"not-smiles\nC1CC1\n",
            b"smiles\n\x80\x81",
            b'smiles\n"C1CC1\n',
            b"",
            b"smiles,rse_method\nCC,old\n",
            b"smiles,rse_details\nCC,old\n",
        ):
            with self.subTest(inp=inp):
                self.src.write_bytes(inp)
                with self.assertRaises(ValueError):
                    batch_csv(self.src, self.dest, overwrite=True)
                self.assertEqual(self.dest.read_bytes(), b"old file")
                self.assertFalse(list(self.root.glob(".rse-*")))

    def test_callback_error_cleanup(self):
        def interrupt(n, result):
            if n == 2:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            batch_csv(self.src, self.dest, progress=interrupt)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.root.glob(".rse-*")))

    def test_callback_cannot_redirect_published_file(self):
        folder = self.root / "child"
        folder.mkdir()
        another = folder / self.dest.name
        another.write_bytes(b"untouched")
        cwd = Path.cwd()
        try:
            os.chdir(self.root)
            batch_csv(
                self.src.name, self.dest.name, overwrite=True, progress=lambda *_: os.chdir(folder)
            )
        finally:
            os.chdir(cwd)
        self.assertTrue(self.dest.is_file())
        self.assertEqual(another.read_bytes(), b"untouched")

    def test_custom_header_and_filename_defaults(self):
        self.src.write_text("名称,结构\n一,C1CC1\n二,C1CO1\n", encoding="utf8")
        report = batch_csv(self.src, column="结构")
        self.assertEqual(report.output, self.src.with_suffix(".rse.csv"))
        self.assertEqual((report.total, report.failed), (2, 0))

    def test_multiprocessing_preserves_order(self):
        serial = batch_csv(self.src, self.dest, include_details=True)
        other = self.src.with_suffix(".parallel.csv")
        parallel = batch_csv(self.src, other, include_details=True, jobs=2)
        self.assertEqual(self.dest.read_bytes(), other.read_bytes())
        self.assertEqual(serial.counts, parallel.counts)
        self.assertEqual(serial.methods, parallel.methods)

    def test_headers_only(self):
        self.src.write_text("smiles\n", encoding="utf-8")
        report = batch_csv(self.src, self.dest)
        self.assertEqual((report.total, report.failed), (0, 0))
        self.assertIn("rse_kj_mol", self.dest.read_text(encoding="utf-8-sig"))

    def test_cli_csv_encoding_and_exit_code(self):
        run = command("-i", self.src, "-o", self.dest, "--json", "--progress")
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertEqual(json.loads(run.stdout)["failed"], 3)
        self.assertIn("已处理 6 行", run.stderr)
        self.assertTrue(self.dest.is_file())
        again = command("-i", self.src, "-o", self.dest)
        self.assertEqual(again.returncode, 2)
        self.assertIn("--force", again.stderr)


class CLITests(unittest.TestCase):
    def test_cli_smiles_unicode_and_exit_codes(self):
        run = command("C1CC1", "--json", "C1CC")
        self.assertEqual(run.returncode, 1)
        good, bad = json.loads(run.stdout)
        self.assertEqual(good["method"], "textbook")
        self.assertIn("教材", "".join(good["warnings"]))
        self.assertEqual(bad["status"], "invalid")
        self.assertNotIn("Traceback", run.stderr)
        self.assertEqual(run.stderr, "")
        run = command("C1CCC1", "--method", "g4", "--details", "--json")
        self.assertEqual(run.returncode, 0)
        self.assertIn("record", json.loads(run.stdout)["details"])
        run = command("C1CC1", "-i", "input.csv")
        self.assertEqual(run.returncode, 2)

    def test_cli_references(self):
        run = command("C1CCCCC1", "--references", "--json")
        self.assertEqual(run.returncode, 0)
        self.assertEqual(len(json.loads(run.stdout)["references"]), 4)
        self.assertEqual(command("CC1CCN1", "--references").returncode, 1)

    def test_cli_parallel_single_batch(self):
        run = command("C1CC1", "C1CO1", "C1CCCCC1", "-j", "2", "--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([r["kcal_mol"] for r in json.loads(run.stdout)], [27.6, 26.55, 0])

    def test_help(self):
        run = command("--help")
        self.assertEqual(run.returncode, 0)
        self.assertIn("环张力能", run.stdout)
        self.assertIn("enthalpy", run.stdout)
        self.assertIn("--column", run.stdout)
