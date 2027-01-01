"""Numerical regression, force/gradient and thermochemical consistency."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem
from scipy.constants import atomic_mass, elementary_charge
from threadpoolctl import threadpool_limits

from ringstrain import calculate
from ringstrain._aimnet import Potential
from ringstrain._geometry import EV_TO_KCAL, GeometryError, _verify
from ringstrain._thermal import modes, rrho
from ringstrain.groups import GroupError, derive, group_counts, reference_energy

HERE = Path(__file__).resolve().parent


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for name in ("aimnet_reference.json", "aimnet_stress.json"):
            data = json.loads((HERE / name).read_text(encoding="utf-8"))
            cls.cases.update(data)
        cls.limits = threadpool_limits(limits=1, user_api="blas")

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_official_potential(self):
        # Official AIMNet2Calculator, CPU, wB97M-D3_0, member hash in tools.
        self.assertEqual(len(self.cases), 35)
        for key, item in self.cases.items():
            with self.subTest(key=key):
                model = Potential(item["numbers"], item["charge"])
                energy, grad, charges = model.evaluate(item["coord"])
                self.assertAlmostEqual(energy, item["energy_ev"], delta=0.00005)
                np.testing.assert_allclose(grad, -np.array(item["forces_ev_ang"]), atol=5e-5, rtol=0)
                np.testing.assert_allclose(charges, item["charges_e"], atol=3e-6, rtol=0)

    def test_directional_derivatives_and_rigid_motion(self):
        rng = np.random.default_rng(1984)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        for key in ["water", "CC", "C1CO1", "O=C1NCC1", "ClC1CCC1C"]:
            item = self.cases[key]
            model = Potential(item["numbers"], item["charge"])
            xyz = np.asarray(item["coord"]).reshape(-1, 3)
            energy, grad, charges = model.evaluate(xyz)
            np.testing.assert_allclose(grad.sum(axis=0), 0.0, atol=5e-11)
            dx = rng.normal(size=xyz.shape)
            dx /= np.linalg.norm(dx)
            h = 1e-5
            de = (model.evaluate(xyz + h * dx)[0] - model.evaluate(xyz - h * dx)[0]) / (2 * h)
            self.assertAlmostEqual(de, np.sum(grad * dx), delta=1e-6)
            er, gr, qr = model.evaluate(xyz @ rotation + np.array([1.1, -0.34, 5.0]))
            self.assertAlmostEqual(energy, er, places=8)
            np.testing.assert_allclose(gr, grad @ rotation, atol=1e-9)
            np.testing.assert_allclose(charges, qr, atol=1e-9)

    def test_thermal_linear_oscillator(self):
        # A two-atom harmonic spring aligned with x has exactly one mode.
        xyz = np.array([[-0.7, 0, 0], [0.7, 0, 0]])
        m = np.array([12.0, 13.0])
        h = np.zeros((6, 6))
        h[0, 0] = h[3, 3] = 10
        h[0, 3] = h[3, 0] = -10
        omega, external = modes(xyz, m, h)
        self.assertEqual((len(omega), external), (1, 5))
        expected = np.sqrt(10 * elementary_charge * 1e20 * sum(1 / m) / atomic_mass)
        self.assertAlmostEqual(omega[0] / expected, 1.0, places=10)
        t = rrho(omega, external)
        self.assertGreater(t.total_ev, t.zpe_ev)
        with self.assertRaises(ValueError):
            rrho(-omega, 5)

    def test_non_linear_modes_and_thermal_limit(self):
        xyz = np.array([[0.0, 0.0, 0.1], [0.0, 0.763, -0.5], [0.0, -0.763, -0.5]])
        omega, ext = modes(xyz, np.array([16.0, 1, 1]), np.eye(9))
        self.assertEqual(len(omega), 3)
        self.assertEqual(ext, 6)
        t = rrho(np.zeros(3), 6)
        self.assertAlmostEqual(t.vibration_ev / t.translation_rotation_pv_ev, 0.75, places=8)

    def test_model_bond_checks(self):
        m = Chem.MolFromSmiles("CC")
        with self.assertRaises(GeometryError):
            _verify(m, np.array([[0, 0, 0], [1.96, 0, 0]]))
        with self.assertRaises(ValueError):
            Potential([6, 26])
        with self.assertRaises(ValueError):
            Potential([6, 6]).evaluate(np.zeros((2, 3)))

    def test_group_index_and_reference_cycle(self):
        self.assertEqual(group_counts(Chem.MolFromSmiles("C1C2CC1C2")), {"S-CCHH": 3, "S-CCCH": 2})
        with self.assertRaises(GroupError):
            group_counts(Chem.MolFromSmiles("C1CO1"))
        refs = json.loads((HERE.parent / "ringstrain/data/group_refs.json").read_text("utf-8"))
        values = {k: v["energy_ev"] for k, v in refs["references"].items()}
        inc = derive(values)
        self.assertAlmostEqual(inc["S-CCHH"], (values["CCCCCCC"] - values["CCC"]) / 4)
        for smiles in ("CC(C)C", "CC(C)(C)C", "C/C=C/C", "c1ccccc1", "C=C(C)c1ccccc1"):
            counts = group_counts(Chem.MolFromSmiles(smiles))
            self.assertAlmostEqual(reference_energy(counts), values[smiles], places=8)


class CalculationTests(unittest.TestCase):
    def test_derived_reaction(self):
        r = calculate("C1CC1", method="compute").require()
        self.assertEqual(r.method, "compute")
        self.assertEqual(r.equation, "C1CC1 + CC -> CCCCC")
        self.assertAlmostEqual(r.kcal_mol, 28.63, delta=0.20)
        refs = r.details["candidates"][0]["species"]
        diff = r.details["parent"]["energy_ev"] + refs["CC"]["energy_ev"] - refs["CCCCC"]["energy_ev"]
        self.assertAlmostEqual(r.kcal_mol, EV_TO_KCAL * diff, places=8)
        self.assertNotAlmostEqual(calculate("C1CC1").kcal_mol, r.kcal_mol)
        self.assertEqual(calculate("C2CC2", method="compute").kcal_mol, r.kcal_mol)
        json.dumps(r.as_dict(), allow_nan=False)

    def test_unknown_structures_compute(self):
        for smi in ("CC1CC1", "OC1CC1", "O=C1OCO1", "c1ccc(C2CC2)cc1"):
            with self.subTest(smiles=smi):
                r = calculate(smi, search="fast").require()
                self.assertEqual(r.method, "compute")
                self.assertIn("->", r.equation)
                self.assertGreater(r.kcal_mol, 10)
                self.assertLess(r.kcal_mol, 50)
        self.assertIn("c1ccccc1", r.equation)

    def test_enantiomer_consistency(self):
        a = calculate("O=C1C[C@@H](CO)N1", method="compute", search="fast").require()
        b = calculate("O=C1C[C@H](CO)N1", method="compute", search="fast").require()
        self.assertNotEqual(a.resolved_smiles, b.resolved_smiles)
        self.assertAlmostEqual(a.kcal_mol, b.kcal_mol, places=8)

    def test_298_enthalpy(self):
        r = calculate("C1CC1", method="enthalpy", search="fast").require()
        self.assertIn("298.15", r.quantity)
        self.assertAlmostEqual(r.kcal_mol, 26.40, delta=0.2)
        item = r.details["candidates"][0]
        self.assertAlmostEqual(r.kcal_mol, item["electronic_kcal_mol"] + item["correction_kcal_mol"])
        self.assertEqual(len(item["thermal"]["C1CC1"]["frequencies_cm1"]), 21)
        self.assertTrue(all(k["temperature_k"] == 298.15 for k in item["thermal"].values()))

    def test_secondary_methods(self):
        f = calculate("C1CC1", method="fragment", search="fast").require()
        self.assertEqual(f.equation, "C1CC1 + 3 CC -> 3 CCC")
        self.assertAlmostEqual(f.kcal_mol, 29.03, delta=0.2)
        g = calculate("C1CC1", method="groups", search="fast").require()
        self.assertAlmostEqual(g.kcal_mol, 28.65, delta=0.2)
        self.assertEqual(g.details["groups"], {"S-CCHH": 3})
        self.assertEqual(calculate("C1CO1", method="groups").status, "unsupported")

    def test_multi_cycle_without_lookup(self):
        r = calculate("C1C2CC1C2", method="compute", search="fast").require()
        self.assertEqual(len(r.details["cuts"]), 2)
        self.assertGreater(r.kcal_mol, 50)
        self.assertLess(r.kcal_mol, 80)
        check = r.details["group_crosscheck"]
        alternative = calculate("C1C2CC1C2", method="groups", search="fast").require()
        self.assertAlmostEqual(check["electronic_kcal_mol"], alternative.kcal_mol, places=9)
        self.assertAlmostEqual(check["difference_kcal_mol"], abs(r.kcal_mol - alternative.kcal_mol))
        self.assertEqual(check["flag_threshold_kcal_mol"], 5.0)

    def test_range_describes_candidate_sensitivity(self):
        r = calculate("CC1=CC1", method="compute").require()
        self.assertEqual(r.range_kind, "opening_candidates")
        values = [x["kcal_mol"] for x in r.details["candidates"]]
        self.assertEqual(r.kcal_mol, max(values))
        self.assertEqual(r.low_kcal_mol, min(values))
        self.assertEqual(r.high_kj_mol, r.kj_mol)
        self.assertAlmostEqual(r.low_kj_mol, min(values) * 4.184)
