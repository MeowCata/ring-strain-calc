"""Local structure-specific values, with explicit quantity and provenance."""

from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from rdkit import Chem

from .structure import Structure, mirror, parse

_DATA = Path(__file__).with_name("data")
ATLAS_URL = "https://doi.org/10.1021/jacsau.5c00667"
LOOKUPS = ("textbook", "g4", "rc4", "atlas", "atlas-e")


@dataclass(frozen=True)
class Reference:
    """A single literature record. Never an average of different methods."""

    method: str
    quantity: str
    name: str
    smiles: str
    kcal_mol: float
    citation: str
    location: str
    url: str
    match: str = "exact"
    notes: str = ""
    opened: str = ""

    @property
    def kj_mol(self) -> float:
        return self.kcal_mol * 4.184


@lru_cache(maxsize=1)
def _literature():
    indexes = {}
    for filename in ("textbook.csv", "reference.csv"):
        with (_DATA / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                method = {"Combustion": "textbook", "G4": "g4", "RC4": "rc4"}[
                    row["method"].split(" / ")[0]
                ]
                mol = Chem.MolFromSmiles(row["smiles"])
                smi = Chem.MolToSmiles(mol)
                index = indexes.setdefault(method, {})
                key = method, smi
                data = (
                    method,
                    row["method"],
                    row["name"],
                    smi,
                    float(row["kcal_mol"]),
                    row["citation"],
                    row["location"],
                    row["url"],
                )
                index[key] = Reference(*data, notes=row["notes"])
                reflected = Chem.MolToSmiles(mirror(mol))
                if reflected != smi:
                    index.setdefault(
                        (method, reflected), Reference(*data, match="enantiomer", notes=row["notes"])
                    )
                if row["match_policy"] == "source_geometry":
                    plain = Chem.MolToSmiles(mol, isomericSmiles=False)
                    if plain != smi:
                        index[(method, plain)] = Reference(
                            *data, match="source_geometry", notes=row["notes"]
                        )
    return indexes


@lru_cache(maxsize=1)
def _atlas():
    good = {}
    excluded = set()
    with gzip.open(_DATA / "atlas.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["flags"]:
                excluded.add(row["smiles"])
                continue
            good[row["smiles"]] = (
                row["id"],
                row["opened"],
                float(row["energy_kcal_mol"]),
                float(row["enthalpy_kcal_mol"]),
            )
    return good, excluded


def excluded_atlas(smiles: str) -> bool:
    return smiles in _atlas()[1]


def find(structure: Structure, methods, *, allow_geometry: bool) -> tuple[Reference, ...]:
    """Return matching records in priority order."""
    entries = []
    for method in methods:
        smi = structure.smiles
        if method in ("atlas", "atlas-e"):
            if structure.cycles != 1 or structure.aromatic_cycles:
                continue
            item = _atlas()[0].get(smi)
            if item is None:
                continue
            rid, opened, energy, enthalpy = item
            is_h = method == "atlas"
            entries.append(
                Reference(
                    method,
                    "AIMNet2 / " + ("H" if is_h else "E"),
                    "RSE Atlas",
                    smi,
                    enthalpy if is_h else energy,
                    "Z. Liu et al., JACS Au (2025)",
                    f"RSE Atlas id={rid}, {'H' if is_h else 'E'} (kcal/mol)_x",
                    ATLAS_URL,
                    opened=opened,
                )
            )
        else:
            entry = _literature()[method].get((method, smi))
            if entry and (entry.match != "source_geometry" or allow_geometry):
                entries.append(entry)
    return tuple(entries)


def known_isomers(structure: Structure) -> tuple[Reference, ...]:
    """Report alternatives without assigning an unchosen isomer's energy."""
    smi = structure.smiles
    if not structure.unassigned or smi != Chem.MolToSmiles(structure.mol, isomericSmiles=False):
        return ()
    records = []
    for ref in _literature()["g4"].values():
        if ref.match != "exact" or "@" not in ref.smiles:
            continue
        mol = Chem.MolFromSmiles(ref.smiles)
        if Chem.MolToSmiles(mol, isomericSmiles=False) == smi:
            records.append(ref)
    return tuple(records)


def references(smiles: str) -> tuple[Reference, ...]:
    """Return all eligible published values. Invalid inputs raise ValueError."""
    info = parse(smiles)
    found = find(info, LOOKUPS, allow_geometry=True)
    if any(r.method == "g4" for r in found):
        return found
    alternatives = tuple(
        replace(r, match="possible_isomer", notes="输入未指定构型，仅为可能的异构体。" + r.notes)
        for r in known_isomers(info)
    )
    return found + alternatives
