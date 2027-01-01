"""Ring strain estimates from SMILES, for CSV workflows and Python scripts."""

from .batch import BatchReport, batch_csv
from .core import Result, calculate, calculate_many
from .reference import Reference, references

__all__ = [
    "calculate",
    "calculate_many",
    "batch_csv",
    "references",
    "Result",
    "BatchReport",
    "Reference",
]
__version__ = "1.0.0"
