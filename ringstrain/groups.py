"""Hydrocarbon group equivalents, adapted from Rablen (2020), Tables 1–2.

Classify each atom by its carbon environment. All reference energies come
from the *same* AIMNet2 member as the target. No G4 increments enter this
electronic energy estimate.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from rdkit import Chem


class GroupError(ValueError):
    """Unknown group type or an environment outside the working set."""


# Each entry defines a new group from one or more small unstrained molecules.
# Keys S, D, T and B stand for an sp3, alkenic, alkynic and aromatic carbon.
# Letters after the dash list the single-bond neighbors, including H.
# All methyls share S-HHH. The first S groups are handled specially.
ALKANES = ("CC", "CCC", "CCCCCC", "CCCCCCC")
BUILDERS = {
    "S-C C C H": ("CC(C)C",),
    "S-C C C C": ("CC(C)(C)C",),
    "D-H H": ("C=C",),
    "D-C H": ("C/C=C/C",),
    "D-C C": ("C=C(C)C",),
    "D-D H": ("C=CC=C",),
    "D-C D": ("C=CC(=C)C",),
    "D-D D": ("C=CC(=C)C=C",),
    "B-H": ("c1ccccc1",),
    "B-C": ("Cc1ccccc1",),
    "B-D": ("C=Cc1ccccc1",),
    "B-B": ("c1ccc2ccccc2c1",),
    "D-B C": ("C=C(C)c1ccccc1",),
    "S-C D H H": ("C=CCC",),
    "S-D D H H": ("C=CCC=C",),
    "S-C D D H": ("C=CC(C)C=C",),
    "S-B D H H": ("C=CCc1ccccc1",),
    "S-B C H H": ("CCc1ccccc1",),
    "S-C C D H": ("C=CC(C)C",),
    "S-B C C H": ("CC(C)c1ccccc1",),
    "S-C C C D": ("C=CC(C)(C)C",),
    "S-B C C C": ("CC(C)(C)c1ccccc1",),
    "T-H": ("C#C",),
    "T-C": ("CC#CC", "C#CC"),
    "S-C H H T": ("CC#CCC", "C#CCC"),
    "S-C C H T": ("CC#CC(C)C", "C#CC(C)C"),
    "S-C C C T": ("CC#CC(C)(C)C", "C#CC(C)(C)C"),
}
BUILDERS = {key.replace(" ", ""): value for key, value in BUILDERS.items()}
GROUPS = frozenset(BUILDERS) | {"S-HHH", "S-CCHH"}


def _code(atom):
    if atom.GetAtomicNum() != 6 or atom.GetFormalCharge() or atom.GetNumRadicalElectrons():
        raise GroupError("基团等价法仅覆盖中性、闭壳层的烃。")
    if atom.GetIsAromatic():
        return "B"
    orders = [b.GetBondTypeAsDouble() for b in atom.GetBonds()]
    if 3.0 in orders:
        return "T"
    if orders.count(2.0) == 1:
        return "D"
    if all(n == 1.0 for n in orders):
        return "C"
    raise GroupError("基团库不含该累计双键或特殊碳原子环境。")


def group_counts(mol: Chem.Mol) -> dict[str, int]:
    """Count whole-molecule group equivalents, never add SSSR strain terms."""
    types = [_code(a) for a in mol.GetAtoms()]
    groups = Counter()
    for atom, kind in zip(mol.GetAtoms(), types, strict=True):
        h = atom.GetTotalNumHs()
        neighbors = [
            types[b.GetOtherAtomIdx(atom.GetIdx())]
            for b in atom.GetBonds()
            if b.GetBondType() == Chem.BondType.SINGLE
        ]
        if kind == "C" and h == 3:
            group = "S-HHH"
        elif kind == "B" and h == 0 and not neighbors:
            group = "B-B"
        else:
            if kind == "B" and neighbors == ["B"]:
                raise GroupError("不把联芳基间的单键视作稠芳环内的键。")
            group = ("S" if kind == "C" else kind) + "-" + "".join(sorted(neighbors + ["H"] * h))
        # Styrene and 1,3-butadiene share this conjugated CH increment.
        if group == "D-BH":
            group = "D-DH"
        if group not in GROUPS:
            raise GroupError(f"基团库未覆盖碳原子环境 {group}。")
        groups[group] += 1
    return dict(sorted(groups.items()))


def derive(energy: dict[str, float]) -> dict[str, float]:
    """Build increments from small-molecule energies at one level of theory."""
    ethane, propane, hexane, heptane = (energy[s] for s in ALKANES)
    ch2 = (heptane - propane) / 4
    methyl = (ethane + hexane + heptane - 9 * ch2) / 6
    values = {"S-CCHH": ch2, "S-HHH": methyl}
    for group, refs in BUILDERS.items():
        residual = 0.0
        atoms = 0
        for smiles in refs:
            counts = group_counts(Chem.MolFromSmiles(smiles))
            atoms += counts.pop(group)
            residual += energy[smiles] - sum(num * values[key] for key, num in counts.items())
        values[group] = residual / atoms
    return values


@lru_cache(maxsize=1)
def _increments():
    data = json.loads((Path(__file__).with_name("data") / "group_refs.json").read_text("utf-8"))
    return derive({key: val["energy_ev"] for key, val in data["references"].items()})


def reference_energy(counts: dict[str, int]) -> float:
    """Return the group-additive, hypothetical reference energy in eV."""
    increments = _increments()
    return sum(num * increments[key] for key, num in counts.items())
