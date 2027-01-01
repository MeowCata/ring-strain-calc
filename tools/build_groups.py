"""Recalculate the small-molecule inputs for AIMNet2 group equivalents."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from rdkit import Chem, rdBase

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from ringstrain._geometry import minimum
from ringstrain.groups import ALKANES, BUILDERS, derive

SMILES = list(ALKANES) + [s for values in BUILDERS.values() for s in values]
SEED = 23063


def main():
    data = {
        "rdkit": rdBase.rdkitVersion,
        "search": "thorough",
        "seed": SEED,
        "model": "AIMNet2 wB97M-D3 member 0",
        "references": {},
    }
    derive(dict.fromkeys(SMILES, 0.0))
    for s in SMILES:
        canonical = Chem.MolToSmiles(Chem.MolFromSmiles(s))
        ref = minimum(canonical, SEED, "thorough")
        print(s, ref, flush=True)
        data["references"][s] = asdict(ref)
    file = BASE / "ringstrain" / "data" / "group_refs.json"
    file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
