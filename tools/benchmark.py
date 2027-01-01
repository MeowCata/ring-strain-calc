"""Re-run the supplied external comparisons. No lookup is used for predictions."""

from __future__ import annotations

import argparse
import csv
import gzip
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, rdBase

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from ringstrain import calculate_many, references

# A fixed, chemically familiar panel. This is not a random sample or a
# prospective measurement of accuracy on all possible rings.
PANEL = (
    "C1CC1",
    "C1CCC1",
    "C1CCCC1",
    "C1CCCCC1",
    "C1CCCCCC1",
    "C1CCCCCCC1",
    "C1=CC1",
    "C1=CCC1",
    "C1=CCCC1",
    "C1=CCCCC1",
    "C1CO1",
    "C1CN1",
    "C1CS1",
    "C1CCO1",
    "C1CCN1",
    "C1CCCO1",
    "C1CCCN1",
    "C1CCNCC1",
    "C1COCCN1",
    "O=C1CCN1",
    "O=C1CCO1",
    "O=C1CCCO1",
    "O=C1CCCC1",
    "O=C1CCCCC1",
)


def records(panel):
    if panel in ("literature", "groups"):
        with (BASE / "ringstrain/data/reference.csv").open(encoding="utf-8", newline="") as f:
            return [
                (r["name"], r["smiles"], r["method"], float(r["kcal_mol"]))
                for r in csv.DictReader(f)
                if panel == "literature" or r["method"].startswith("G4")
            ]
    if panel == "diverse":
        # Ten records per ring size sampled *before* computing. Use the same
        # model family as the Atlas, so this tests workflow agreement only.
        by_size = defaultdict(list)
        exclude = {Chem.MolToSmiles(Chem.MolFromSmiles(smi)) for smi in PANEL}
        with gzip.open(BASE / "ringstrain/data/atlas.csv.gz", "rt", encoding="utf8", newline="") as f:
            for r in csv.DictReader(f):
                if r["flags"] or r["smiles"] in exclude:
                    continue
                mol = Chem.MolFromSmiles(r["smiles"])
                size = len(mol.GetRingInfo().AtomRings()[0])
                by_size[size].append((r["id"], r["smiles"], "AIMNet2 / E", float(r["energy_kcal_mol"])))
        rng = random.Random(23063)
        return [row for n in range(3, 10) for row in rng.sample(by_size[n], 10)]
    key = "atlas" if panel == "thermal" else "atlas-e"
    rows = []
    for smi in PANEL:
        data = [x for x in references(smi) if x.method == key]
        if not data:
            raise ValueError("No Atlas entry for " + smi)
        row = data[0]
        rows.append((row.location, row.smiles, row.quantity, row.kcal_mol))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=["literature", "electronic", "thermal", "groups", "diverse"])
    parser.add_argument("out", type=Path)
    parser.add_argument("-j", "--jobs", type=int, default=1)
    args = parser.parse_args()
    rows = records(args.panel)
    method = {"thermal": "enthalpy", "groups": "groups"}.get(args.panel, "compute")
    results = calculate_many((x[1] for x in rows), method=method, jobs=args.jobs)
    diffs = []
    with args.out.open("x", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "name_or_id",
                "smiles",
                "source_quantity",
                "source_kcal_mol",
                "requested_method",
                "status",
                "estimated_kcal_mol",
                "absolute_difference_kcal_mol",
                "ring_types",
                "match",
                "equation",
                "error",
                "warnings",
                "rdkit",
            ]
        )
        for i, (record, result) in enumerate(zip(rows, results, strict=True), start=1):
            delta = None
            if result.ok:
                if result.method != method:
                    raise RuntimeError("Reference data leaked into structure-based computation")
                delta = abs(result.kcal_mol - record[3])
                diffs.append(delta)
            out.writerow(
                [
                    *record,
                    method,
                    result.status,
                    f"{result.kcal_mol:.6f}" if result.ok else "",
                    f"{delta:.6f}" if delta is not None else "",
                    "|".join(result.ring_types),
                    result.match,
                    result.equation,
                    result.error,
                    "|".join(result.warnings),
                    rdBase.rdkitVersion,
                ]
            )
            f.flush()
            print(i, len(rows), result.smiles, result.status, flush=True)
    if diffs:
        print(
            "n, total, mean, median, max",
            len(diffs),
            len(rows),
            statistics.mean(diffs),
            statistics.median(diffs),
            max(diffs),
        )


if __name__ == "__main__":
    main()
