"""Graph-level tests, independent of any electronic structure model."""

import unittest
from collections import Counter

from rdkit import Chem

from ringstrain.opening import RingOpeningError, fragmented_reaction, reactions


def signature(smiles):
    """Atom, charge and formal bond counts with all hydrogens made explicit."""
    total = Counter()
    for value in smiles:
        mol = Chem.AddHs(Chem.MolFromSmiles(value))
        for a in mol.GetAtoms():
            total["atom", a.GetAtomicNum(), a.GetFormalCharge()] += 1
        for b in mol.GetBonds():
            pair = sorted((b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()))
            total[("bond", *pair, b.GetBondTypeAsDouble())] += 1
    return total


class OpeningTests(unittest.TestCase):
    def test_cyclopropane(self):
        mol = Chem.MolFromSmiles("C1CC1")
        self.assertEqual(len(reactions(mol)), 1)
        smallest = reactions(mol)[0]
        self.assertEqual(smallest.quality, "ideal")
        self.assertEqual(smallest.balanced, ("CC",))
        self.assertEqual(smallest.products, ("CCCCC",))
        other = fragmented_reaction(mol)
        self.assertEqual(other.balanced, ("CC",) * 3)
        self.assertEqual(other.products, ("CCC",) * 3)

    def test_prefer_carbon_and_preserve_functional_groups(self):
        for smiles, product in [
            ("C1CO1", "CCOCC"),
            ("C1CN1", "CCNCC"),
            ("O=C1CCN1", "CCNC(=O)CC"),
            ("O=C1CCO1", "CCOC(=O)CC"),
            ("c1ccc2c(c1)CC2", "CCc1ccccc1CC"),
        ]:
            with self.subTest(smiles=smiles):
                rxn = reactions(Chem.MolFromSmiles(smiles))[0]
                self.assertEqual(rxn.quality, "relaxed")
                self.assertEqual(rxn.balanced, ("CC",))
                self.assertEqual(rxn.products, (product,))

    def test_heteroatom_fallback(self):
        candidates = reactions(Chem.MolFromSmiles("C1ON1"))
        self.assertEqual({r.balanced for r in candidates}, {("CO",), ("CN",)})
        self.assertTrue(all(r.quality == "hetero" and r.warnings for r in candidates))

    def test_element_and_bond_balance(self):
        for smiles in [
            "C1CC1",
            "C1=CC1",
            "COC1OC(C)C(O)C1N",
            "C1NN1",
            "C1OO1",
            "C1SCN1",
            "O=C1CO1",
            "C1CC2CCC1C2",
            "C1CC12CC2",
            "CC1CO1",
            "C1=CC2C=CC1C2",
            "c1ccc2c(c1)OCO2",
            "c1ccc2c(c1)CCCC2",
            "C12C3C4C1C5C2C3C45",
        ]:
            with self.subTest(smiles=smiles):
                mol = Chem.MolFromSmiles(smiles)
                original = Chem.MolToSmiles(mol)
                for r in [*reactions(mol), fragmented_reaction(mol)]:
                    self.assertEqual(signature((smiles,) + r.balanced), signature(r.products))
                    self.assertEqual(len(r.balanced), len(r.cuts))
                    for i, j in r.cuts:
                        b = mol.GetBondBetweenAtoms(i, j)
                        self.assertTrue(b.IsInRing())
                        self.assertFalse(b.GetIsAromatic() or b.GetIsConjugated())
                    for product in r.products:
                        self.assertFalse(
                            any(
                                b.IsInRing() and not b.GetIsAromatic()
                                for b in Chem.MolFromSmiles(product).GetBonds()
                            )
                        )
                self.assertEqual(original, Chem.MolToSmiles(mol))

    def test_minimal_cuts_are_cycle_rank_not_symmetric_ring_count(self):
        for smi, count in [
            ("C1CC12CC2", 2),
            ("C1C2CC1C2", 2),
            ("C1C2CC3CC1CC(C2)C3", 3),
            ("C12C3C4C1C5C2C3C45", 5),
            ("c1ccc2c(c1)CC2", 1),
        ]:
            with self.subTest(smiles=smi):
                for r in reactions(Chem.MolFromSmiles(smi)):
                    self.assertEqual(len(r.cuts), count)
                    self.assertEqual(len(r.products), 1)

    def test_alkene_geometry(self):
        for smi, stereo in [
            ("C1=CC1", Chem.BondStereo.STEREOZ),
            ("C1=CC=CCC1", Chem.BondStereo.STEREOZ),
            ("C1CCC/C=C/CC1", Chem.BondStereo.STEREOE),
            (r"C1CCC/C=C\CC1", Chem.BondStereo.STEREOZ),
        ]:
            with self.subTest(smiles=smi):
                for r in reactions(Chem.MolFromSmiles(smi)):
                    m = Chem.MolFromSmiles(r.products[0])
                    states = [
                        b.GetStereo() for b in m.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
                    ]
                    self.assertEqual(set(states), {stereo})

    def test_imine_directions(self):
        m = Chem.MolFromSmiles(r"[H]/N=C1\C=C/C=C\CC\C=C\1")
        self.assertEqual(reactions(m)[0].products, (r"[H]/N=C(\C=C/C=C\CC)/C=C/CC",))

    def test_tetrahedral_geometry(self):
        for tag in ("@", "@@"):
            m = Chem.MolFromSmiles(f"F[C{tag}H]1C(C)O1")
            self.assertEqual(reactions(m)[0].products, (f"CC(C)O[C{tag}H](C)F",))

    def test_options_are_unique_and_invariant_under_reordering(self):
        for smi in ("C1C2CC12", "COC1OC(C)C(O)C1N", "C12C3C4C1C5C2C3C45"):
            with self.subTest(smiles=smi):
                mol = Chem.MolFromSmiles(smi)
                reverse = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
                candidates = [r.products for r in reactions(mol, 2)]
                self.assertEqual(len(set(candidates)), 2)
                self.assertEqual(candidates, [r.products for r in reactions(reverse, 2)])

    def test_rejects_no_openable_cycle(self):
        for smi in ("CCC", "C1CC1.CC", "c1ccccc1", "C1=CC=CC=CC=C1", "C1CC1C2=CC=CC=CC=C2"):
            with self.subTest(smiles=smi), self.assertRaises(RingOpeningError):
                reactions(Chem.MolFromSmiles(smi))
        for limit in (True, 0, -1, 1.5):
            with self.assertRaises(RingOpeningError):
                reactions(Chem.MolFromSmiles("C1CC1"), limit)


if __name__ == "__main__":
    unittest.main()
