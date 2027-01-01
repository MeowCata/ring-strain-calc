"""Convert the official MIT AIMNet2 weights to a non-pickled NumPy archive.

This maintainer utility is not imported by the calculator. It needs PyTorch
only for the one-time conversion of the two checksum-verified state dicts.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "ringstrain" / "data"
FILES = {
    "aimnet2_0.pt": (
        "https://storage.googleapis.com/aimnetcentral/aimnet2v2/AIMNet2/aimnet2_wb97m_d3_0.pt",
        "f0f7c054539ad3261bd36f9b11c56d12f87cb723e25bea7521755bbd3ec24e28",
    ),
    "dftd3_data.pt": (
        "https://raw.githubusercontent.com/isayevlab/aimnetcentral/main/aimnet/dftd3_data.pt",
        "83d1d0ff69de90cb3ded49c80c8151786106f2aea7eb3425abe625e4b1909ce2",
    ),
}


def load(directory: Path, name: str):
    file = directory / name
    url, checksum = FILES[name]
    if not file.is_file():
        with urlopen(url, timeout=100) as response:
            blob = response.read()
        if sha256(blob).hexdigest() != checksum:
            raise ValueError(f"Unexpected upstream data for {name}")
        file.write_bytes(blob)
    if sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {name}")
    return torch.load(file, weights_only=True, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    net = load(args.cache, "aimnet2_0.pt")
    d3 = load(args.cache, "dftd3_data.pt")
    Z = np.array(net["implemented_species"])
    arrays = {name: value.numpy() for name, value in net["state_dict"].items()}
    arrays["elements"] = Z
    arrays["rcov"] = d3["rcov"].numpy()
    arrays["r4r2"] = d3["r4r2"].numpy()
    arrays["c6ab"] = d3["c6ab"].numpy()[np.ix_(Z, Z)]
    dest = ROOT / "aimnet2.npz"
    np.savez_compressed(dest, **arrays)
    print(dest.name, sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
