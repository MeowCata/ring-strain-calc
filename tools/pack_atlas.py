"""Build the signed-energy RSE Atlas table from the authors' frozen CSV.

Run python tools/pack_atlas.py rse_atlas.csv ringstrain/data/atlas.csv.gz
or omit the arguments to fetch the pinned public file directly into memory.
The output includes every source row. An empty flags field selects the
conservative subset. Individual flags may overlap.

Source: Isayev Lab, RSE Atlas, MIT license (see data/RSE-Atlas-LICENSE.txt).
Study: https://doi.org/10.1021/jacsau.5c00667
The distributed snapshot was built with RDKit 2026.03.2. Canonical SMILES,
InChI and stereo perception may change between RDKit releases.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

from rdkit import Chem, rdBase

URL = (
    "https://raw.githubusercontent.com/isayevlab/RSE_Atlas/"
    "08ef10efbd74b6d027b5c1d6312d8604eebb9d16/rse_atlas.csv"
)
SHA256 = "d534e682d8553b6ddfe87cc89a6f7009bc31c22f3fe7da602d262196e5e50954"
DEFAULT = Path(__file__).resolve().parents[1] / "ringstrain" / "data" / "atlas.csv.gz"
FIELDS = (
    "id",
    "smiles",
    "original_smiles",
    "opened",
    "energy_kcal_mol",
    "enthalpy_kcal_mol",
    "flags",
)
TETRA = {Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 1, Chem.ChiralType.CHI_TETRAHEDRAL_CW: -1}
DOUBLE = {
    Chem.BondStereo.STEREOZ: 1,
    Chem.BondStereo.STEREOCIS: 1,
    Chem.BondStereo.STEREOE: -1,
    Chem.BondStereo.STEREOTRANS: -1,
}


def heavy_graph(mol):
    """Retain original indices separately so an imine's explicit H is harmless."""
    graph = Chem.RemoveAllHs(mol)
    Chem.RemoveStereochemistry(graph)
    indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    return graph, indices


def ring_neighbor(mol, i: int, skip: int) -> int:
    return next(
        a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors() if a.IsInRing() and a.GetIdx() != skip
    )


def stereo_flags(ring, product, mapping, caps) -> set[str]:
    """Compare local orientations, not R/S or E/Z labels that may change priority."""
    flags = set()

    def atom_id(mol, i):
        return -1 if mol.GetAtomWithIdx(i).GetAtomicNum() == 1 else i

    def mapped(center, neighbor):
        if atom_id(ring, neighbor) < 0:
            return -1
        # Across the cut, the original neighbor now corresponds to the new methyl.
        return caps.get((center, neighbor), mapping[neighbor])

    for atom in ring.GetAtoms():
        sign = TETRA.get(atom.GetChiralTag())
        if not sign:
            continue
        i = atom.GetIdx()
        target = product.GetAtomWithIdx(mapping[i])
        other = TETRA.get(target.GetChiralTag())
        if not other:
            flags.add("stereo_lost")
            continue
        order = [atom_id(product, n.GetIdx()) for n in target.GetNeighbors()]
        perm = [order.index(mapped(i, n.GetIdx())) for n in atom.GetNeighbors()]
        inversions = sum(x > y for x, y in combinations(perm, 2))
        if sign * (-1) ** inversions != other:
            flags.add("stereo_changed")

    for bond in ring.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        sign = DOUBLE.get(bond.GetStereo())
        if sign:
            a, b = bond.GetStereoAtoms()
        elif (
            bond.IsInRing()
            and len(ring.GetRingInfo().AtomRings()[0]) <= 7
            and bond.GetBeginAtom().GetAtomicNum() == bond.GetEndAtom().GetAtomicNum() == 6
        ):
            # Conservatively require the two ring branches to remain cis.
            # Cumulated bonds without assignable stereochemistry may be flagged too.
            a, b = ring_neighbor(ring, i, j), ring_neighbor(ring, j, i)
            sign = 1
        else:
            continue
        target = product.GetBondBetweenAtoms(mapping[i], mapping[j])
        other = DOUBLE.get(target.GetStereo())
        if not other:
            flags.add("stereo_lost")
            continue
        x, y = target.GetStereoAtoms()
        if target.GetBeginAtomIdx() != mapping[i]:
            x, y = y, x
        swap_i = mapped(i, a) != atom_id(product, x)
        swap_j = mapped(j, b) != atom_id(product, y)
        if sign * (-1) ** (swap_i + swap_j) != other:
            flags.add("stereo_changed")
    return flags


def possible_alignments(mol, opened):
    """Enumerate graph-consistent C–C cuts and symmetries of the open product."""
    ring, product = Chem.AddHs(mol), Chem.AddHs(opened)
    left, li = heavy_graph(ring)
    right, ri = heavy_graph(product)
    for bond in left.GetBonds():
        if not bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond.GetBeginAtom().GetAtomicNum() != 6 or bond.GetEndAtom().GetAtomicNum() != 6:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        trial = Chem.RWMol(left)
        trial.RemoveBond(i, j)
        c, d = trial.AddAtom(Chem.Atom("C")), trial.AddAtom(Chem.Atom("C"))
        trial.AddBond(i, c, Chem.BondType.SINGLE)
        trial.AddBond(j, d, Chem.BondType.SINGLE)
        Chem.SanitizeMol(trial)
        for match in right.GetSubstructMatches(trial, uniquify=False):
            mapping = {idx: ri[match[k]] for k, idx in enumerate(li)}
            caps = {(li[i], li[j]): ri[match[c]], (li[j], li[i]): ri[match[d]]}
            yield stereo_flags(ring, product, mapping, caps)


def atom_counts(mol):
    return Counter(a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms())


def convert(row: dict) -> tuple:
    original, opened = row["StdSMILES"], row["rings_b_x"]
    energy, enthalpy = row["E (kcal/mol)_x"], row["H (kcal/mol)_x"]
    m = Chem.MolFromSmiles(original)
    p = Chem.MolFromSmiles(opened)
    if (
        m is None
        or p is None
        or original != row["rings_x"]
        or len(Chem.GetMolFrags(m)) != 1
        or len(Chem.GetMolFrags(p)) != 1
        or m.GetRingInfo().NumRings() != 1
        or p.GetRingInfo().NumRings()
        or len(m.GetRingInfo().AtomRings()[0]) != int(row["RingSize"])
        or not all(math.isfinite(float(v)) for v in (energy, enthalpy))
        or atom_counts(m) + Counter({6: 2, 1: 6}) != atom_counts(p)
    ):
        raise ValueError(f"Source validation failed for ID {row['id']}")
    # An alignment preserving all assigned orientations wins. A missing
    # assignment is preferable to a demonstrably inconsistent one.
    flags = min(possible_alignments(m, p), default=None, key=lambda f: ("stereo_changed" in f, len(f)))
    if flags is None:
        raise ValueError(f"No methyl-capped C-C opening recovers ID {row['id']}")
    if any(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(m)):
        flags.add("unspecified_stereo")
    if Chem.MolToInchiKey(m) != row["InchiKey"]:
        flags.add("inchi_mismatch")
    canonical = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    return row["id"], canonical, original, opened, energy, enthalpy, flags


def pack(source: bytes) -> tuple[bytes, Counter]:
    if sha256(source).hexdigest() != SHA256:
        raise ValueError("Unexpected SHA-256. Supply the unmodified CSV from " + URL)
    records = csv.DictReader(io.StringIO(source.decode("utf-8-sig"), newline=""))
    with rdBase.BlockLogs():
        rows = [convert(row) for row in records]
    if len(rows) != 16905 or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Unexpected Atlas size or duplicate IDs")
    frequencies = Counter(r[1] for r in rows)
    counts = Counter()
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for *fields, flags in rows:
        if frequencies[fields[1]] > 1:
            flags.add("duplicate_smiles")
        counts.update(flags or {"eligible"})
        writer.writerow([*fields, "|".join(sorted(flags))])
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(out.getvalue().encode("utf-8"))
    return buf.getvalue(), counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and pack the MIT RSE Atlas CSV.")
    parser.add_argument(
        "source", type=Path, nargs="?", help="Local CSV. Default downloads the pinned revision."
    )
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT, help="Output .csv.gz file.")
    args = parser.parse_args()
    if args.source is None:
        with urlopen(URL, timeout=100) as response:
            source = response.read()
    else:
        if args.source.resolve() == args.output.resolve():
            parser.error("Input and output must differ")
        source = args.source.read_bytes()
    try:
        data, counts = pack(source)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    print(f"RDKit {rdBase.rdkitVersion}, 16905 rows, overlapping flags: {dict(sorted(counts.items()))}")
    print(args.output, sha256(data).hexdigest())


if __name__ == "__main__":
    main()
