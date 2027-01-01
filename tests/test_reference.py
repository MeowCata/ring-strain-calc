"""Chemical input, literature identity, unit conversion and stereochemistry."""

from __future__ import annotations

import csv
import gzip
import json
import unittest
from pathlib import Path

from ringstrain import calculate, calculate_many, references
from ringstrain.reference import _atlas
from ringstrain.structure import _small_ring_trans, parse

DATA = Path(__file__).resolve().parents[1] / "ringstrain" / "data"


class ReferenceTests(unittest.TestCase):
    def test_textbook_sequence(self):
        for n, kcal in enumerate((27.6, 26.4, 6.5, 0.0, 6.3, 9.6, 11.7, 11.0), 3):
            smi = "C1" + "C" * (n - 1) + "1"
            r = calculate(smi).require()
            self.assertEqual(r.method, "textbook")
            self.assertEqual(r.kcal_mol, kcal)
            self.assertAlmostEqual(r.kj_mol, 4.184 * kcal)
            self.assertEqual(r.formula, f"C{n}H{2 * n}")
            self.assertEqual(r.ring_sizes, (n,))

    def test_refs_are_independent(self):
        all_values = references("C1CC1")
        self.assertEqual([x.method for x in all_values], ["textbook", "g4", "rc4", "atlas", "atlas-e"])
        self.assertEqual([r.kcal_mol for r in all_values[:3]], [27.6, 27.9, 27.86])
        self.assertAlmostEqual(all_values[3].kcal_mol, 27.13975732)
        self.assertAlmostEqual(all_values[4].kcal_mol, 29.23461410)
        self.assertTrue(all(x.url.startswith("https://") for x in all_values))

    def test_whole_molecule_cages(self):
        cases = [
            ("C1CC12CC2", 63.4, "spiro", 2),
            ("C1C2CC1C2", 66.8, "bridged", 2),
            ("C1C2CC12", 66.7, "fused", 2),
            ("C1CC2CCC1C2", 16.4, "bridged", 2),
            ("C12C3C4C1C5C2C3C45", 159.3, "polycyclic", 5),
        ]
        for s, val, typ, rank in cases:
            r = calculate(s).require()
            self.assertEqual(r.kcal_mol, val)
            self.assertEqual(r.method, "g4")
            self.assertIn(typ, r.ring_types)
            self.assertEqual(r.cycle_rank, rank)
        self.assertEqual(len(r.ring_sizes), 6)
        self.assertNotEqual(r.kcal_mol, sum(calculate("C1CCC1").kcal_mol for _ in r.ring_sizes))

    def test_heterocycle_and_alternate_smiles(self):
        for s in ["C1CO1", "O1CC1", "C2OC2", " C1OC1 ", "[CH2:3]1[CH2:4][O:5]1"]:
            r = calculate(s).require()
            self.assertEqual(r.canonical_smiles, "C1CO1")
            self.assertEqual((r.method, r.kcal_mol), ("rc4", 26.55))
            self.assertIn("heterocyclic", r.ring_types)
        self.assertEqual(calculate("O1CCNCC1").method, "atlas")

    def test_literature_every_row(self):
        checked = 0
        for file in ("reference.csv", "textbook.csv"):
            with (DATA / file).open(encoding="utf8", newline="") as f:
                for row in csv.DictReader(f):
                    method = {"Combustion": "textbook", "G4": "g4", "RC4": "rc4"}[
                        row["method"].split(" / ")[0]
                    ]
                    r = calculate(row["smiles"], method=method).require()
                    self.assertEqual(r.kcal_mol, float(row["kcal_mol"]), row)
                    self.assertEqual(r.source, row["url"])
                    self.assertIn(row["location"], r.reference)
                    checked += 1
        self.assertEqual(checked, 107)

    def test_atlas_integrity(self):
        good, excluded = _atlas()
        self.assertEqual(len(good), 13035)
        self.assertFalse(good.keys() & excluded)
        with gzip.open(DATA / "atlas.csv.gz", "rt", encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 16905)
        self.assertEqual(len(set(r["id"] for r in records)), 16905)
        self.assertEqual(sum(not r["flags"] for r in records), len(good))
        for row in records:
            s = row["smiles"]
            if row["flags"]:
                self.assertIn(s, excluded)
            else:
                self.assertEqual(good[s][0], row["id"])
                self.assertEqual(good[s][1], row["opened"])
                self.assertEqual(good[s][2], float(row["energy_kcal_mol"]))
                self.assertEqual(good[s][3], float(row["enthalpy_kcal_mol"]))

    def test_negative_values_not_clipped(self):
        r = calculate("C[C@H]1C[C@@H](C)C[C@@H](C)C1", method="g4").require()
        self.assertEqual(r.kcal_mol, -1.0)
        self.assertEqual(r.kj_mol, -4.184)
        self.assertTrue(any("负值" in x for x in r.warnings))

    def test_stereochemistry_matters(self):
        t = "C1CC[C@H]2CCCC[C@@H]2C1"
        c = "C1CC[C@H]2CCCC[C@H]2C1"
        for s, value in ((t, 1.0), (c, 3.8)):
            self.assertEqual(calculate(s, strict_stereo=True).require().kcal_mol, value)
        parent = "C1CCC2CCCCC2C1"
        self.assertEqual(calculate(parent, strict_stereo=True).status, "ambiguous")
        r = calculate(parent).require()
        self.assertEqual((r.low_kcal_mol, r.high_kcal_mol), (1.0, 3.8))
        self.assertEqual((r.match, r.range_kind), ("lowest_known_isomer", "known_isomers"))
        self.assertEqual({entry.smiles for entry in references(parent)}, {t, c})
        self.assertEqual(calculate("C1CC2CCC1C2").match, "source_geometry")

    def test_atom_maps_cannot_introduce_stereochemistry(self):
        raw = "[CH3:1][C@H:2]1[CH2:3][CH2:4][CH2:5][CH2:6][CH2:7]1"
        r = calculate(raw, method="lookup").require()
        self.assertEqual(r.canonical_smiles, "CC1CCCCC1")
        self.assertEqual(r.method, "g4")

    def test_explicit_trans_in_small_ring(self):
        for smi in (
            "C1CC/C=C/C1",
            "C1CC/C=C/CC1",
            "C1=C/CCCC/1",
            r"F/C1=C\CCCC1",
            "F/C1=C(/Cl)CCCC1",
            r"C/1=C\CCCC1",
            "[H]/C1=C(/[H])CCCC1",
        ):
            with self.subTest(smiles=smi):
                self.assertTrue(_small_ring_trans(smi))
                r = calculate(smi)
                self.assertIsNone(r.kcal_mol)
                self.assertEqual(r.status, "unsupported")
                self.assertIn("反式", r.error)
        for smi in (
            "C1=CCCCC1",
            "C1CCC/C=C/CC1",
            r"C1CC/C=C\C1",
            "F/C1=C/CCCC1",
            r"F/C1=C(\Cl)CCCC1",
            "C/1=C/CCCC1",
            "C/C=C/C1CC1",
            "F/C=C/CC1=CCC1",
        ):
            self.assertFalse(_small_ring_trans(smi))
        self.assertEqual(calculate(r"C1CC/C=C\C1").kcal_mol, 2.0)

    def test_graceful_invalid_and_unsupported(self):
        for s in (None, 4, "", " ", "invalid", "C1CC", "CC name", "C1CC1\0x", "C1CC1 |foo|"):
            r = calculate(s)
            self.assertFalse(r.ok)
            self.assertEqual(r.status, "invalid", s)
            self.assertIsNone(r.kcal_mol)
            self.assertIsNone(r.kj_mol)
            with self.assertRaises(ValueError):
                r.require()
        for s in (
            "[Na+].[O-]C1CC1",
            "C1CC1.C1CC1",
            "[13CH2]1CC1",
            "[CH]1CC1",
            "C1*C1",
            "c1ccccc1",
            "c1ccc2ccccc2c1",
            "C1[Fe]C1",
        ):
            with self.subTest(smiles=s):
                self.assertEqual(calculate(s).status, "unsupported")
                self.assertIsNone(calculate(s).kcal_mol)
        self.assertEqual(calculate("NC1CC1", method="textbook").status, "not_found")
        self.assertEqual(calculate("C1=CC=CC=CC=C1", method="compute").status, "unsupported")

    def test_api_contract(self):
        row = calculate("CCCCC")
        self.assertTrue(row.ok)
        self.assertEqual(row.status, "no_ring")
        self.assertEqual(row.kcal_mol, 0)
        self.assertEqual(row.ring_sizes, ())
        self.assertIsInstance(row.as_dict()["kj_mol"], float)
        json.dumps(row.as_dict(), allow_nan=False)
        self.assertNotIn("details", row.as_dict(include_details=False))
        self.assertEqual(
            [r.status for r in calculate_many(iter(["C1CC1", "", "CC"]))], ["ok", "invalid", "no_ring"]
        )
        self.assertEqual(list(calculate_many([])), [])
        with self.assertRaises(TypeError):
            calculate_many("C1CC1")
        for kwargs in (
            dict(method="x"),
            dict(search="x"),
            dict(strict_stereo=1),
            dict(seed=-1),
            dict(seed=2**31),
            dict(seed=True),
            dict(jobs=0),
            dict(jobs=33),
        ):
            with self.assertRaises(ValueError):
                list(calculate_many(["C1CC1"], **kwargs))

    def test_topology_independent_and_aromatic_rank(self):
        s = parse("c1ccc2c(c1)CC2")
        self.assertEqual((s.cycles, s.aromatic_cycles), (2, 1))
        self.assertIn("fused", s.ring_types)
        self.assertIn("separate_rings", parse("C1CC1C2CC2").ring_types)
        self.assertEqual(parse("c1ccc2ccccc2c1").aromatic_cycles, 2)
