"""Public calculator API. A bad molecule is one structured result, not a lost batch."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Iterable, Iterator

from .reference import LOOKUPS, Reference, excluded_atlas, find, known_isomers
from .structure import InputError, Structure, parse

METHODS = ("auto", "lookup", "compute", "enthalpy", "groups", "fragment", *LOOKUPS)
SEARCHES = ("fast", "standard", "thorough")
DEFAULT_SEED = 23063
KJ_PER_KCAL = 4.184


@dataclass(frozen=True)
class Options:
    method: str = "auto"
    search: str = "standard"
    seed: int = DEFAULT_SEED
    strict_stereo: bool = False

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError("未知方法，可选 " + ", ".join(METHODS))
        if self.search not in SEARCHES:
            raise ValueError("未知搜索级别，可选 " + ", ".join(SEARCHES))
        if type(self.seed) is not int or not 0 <= self.seed <= 2147483647:
            raise ValueError("seed 必须是 0 至 2147483647 之间的整数。")
        if type(self.strict_stereo) is not bool:
            raise ValueError("strict_stereo 必须为布尔值。")


@dataclass(frozen=True)
class Result:
    """A signed energy per mole of complete molecules and its interpretation."""

    smiles: str
    status: str
    method: str = ""
    kcal_mol: float | None = None
    canonical_smiles: str = ""
    resolved_smiles: str = ""
    formula: str = ""
    cycle_rank: int | None = None
    aromatic_rank: int | None = None
    ring_sizes: tuple[int, ...] = ()
    ring_types: tuple[str, ...] = ()
    quantity: str = ""
    match: str = ""
    range_kind: str = ""
    low_kcal_mol: float | None = None
    high_kcal_mol: float | None = None
    equation: str = ""
    reference: str = ""
    source: str = ""
    warnings: tuple[str, ...] = ()
    error: str = ""
    details: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "no_ring")

    @property
    def kj_mol(self) -> float | None:
        return None if self.kcal_mol is None else self.kcal_mol * KJ_PER_KCAL

    @property
    def low_kj_mol(self) -> float | None:
        return None if self.low_kcal_mol is None else self.low_kcal_mol * KJ_PER_KCAL

    @property
    def high_kj_mol(self) -> float | None:
        return None if self.high_kcal_mol is None else self.high_kcal_mol * KJ_PER_KCAL

    def as_dict(self, *, include_details: bool = True) -> dict:
        """Return a JSON-ready record. Missing values remain None, never zero."""
        result = asdict(self)
        result.update(kj_mol=self.kj_mol, low_kj_mol=self.low_kj_mol, high_kj_mol=self.high_kj_mol)
        if not include_details:
            result.pop("details")
        return result

    def require(self) -> Result:
        """Raise ValueError for failed records, convenient in single calculations."""
        if not self.ok:
            raise ValueError(f"{self.status}: {self.error}")
        return self


def _finish(base: Result, *, value: float, notes, bounds=None, kind="", **kwargs) -> Result:
    if not math.isfinite(value):
        return replace(base, status="failed", error="能量结果不是有限实数。")
    if value < 0:
        notes.append("负值表示相对于所选参考态较稳定。请核对参考反应和构象，未截断为零。")
    low, high = bounds if bounds else (None, None)
    return replace(
        base,
        status="ok",
        kcal_mol=value,
        warnings=tuple(dict.fromkeys(notes)),
        low_kcal_mol=low,
        high_kcal_mol=high,
        range_kind=kind if bounds else "",
        **kwargs,
    )


def _from_reference(base, entry: Reference, isomers=()):
    notes = list(base.warnings)
    if entry.notes:
        notes.append(entry.notes)
    if entry.match == "source_geometry":
        notes.append("输入未指定立体构型，采用文献给出的几何结构。请核对 resolved_smiles。")
    if entry.match == "enantiomer":
        notes.append("按非手性环境中对映体等能处理。")
    if entry.method.startswith("atlas"):
        notes.append("RSE Atlas 的 AIMNet2 单环计算值，参考物为甲基封端的开环分子。")
    bounds = None
    details = {"record": asdict(entry)}
    if isomers:
        values = [ref.kcal_mol for ref in isomers]
        bounds = min(values), max(values)
        notes.append("未指定顺反。按同一 G4 表中张力较低的已收录异构体报告，范围仅为这些异构体的表值。")
        notes.append("、".join(f"{ref.name} {ref.kcal_mol:g}" for ref in isomers) + " kcal/mol。")
        details["isomers"] = [asdict(ref) for ref in isomers]
    resolved = base.canonical_smiles if entry.match == "enantiomer" else entry.smiles
    return _finish(
        base,
        value=entry.kcal_mol,
        method=entry.method,
        match=entry.match,
        quantity=entry.quantity,
        resolved_smiles=resolved,
        notes=notes,
        source=entry.url,
        reference=f"{entry.name} | {entry.citation} | {entry.location}",
        equation=f"{entry.smiles} + CC -> {entry.opened}" if entry.opened else "",
        bounds=bounds,
        kind="known_isomers",
        details=details,
    )


def _calculate(info: Structure, opts: Options) -> Result:
    base = Result(
        info.smiles,
        "unsupported",
        canonical_smiles=info.smiles,
        formula=info.formula,
        cycle_rank=info.cycles,
        aromatic_rank=info.aromatic_cycles,
        ring_sizes=info.ring_sizes,
        ring_types=info.ring_types,
        warnings=info.warnings,
    )
    if not info.cycles:
        return replace(
            base,
            status="no_ring",
            kcal_mol=0.0,
            method="acyclic",
            quantity="no cyclic contribution",
            resolved_smiles=info.smiles,
            warnings=(*base.warnings, "无环结构，环张力项按定义取零，不代表总内能为零。"),
        )
    if opts.strict_stereo and info.unassigned:
        return replace(
            base,
            status="ambiguous",
            error=f"RDKit 识别到 {info.unassigned} 处未指定的潜在立体信息，严格模式不作假设。",
        )
    if opts.method in ("auto", "lookup", *LOOKUPS):
        methods = LOOKUPS[:-1] if opts.method in ("auto", "lookup") else (opts.method,)
        records = find(info, methods, allow_geometry=not opts.strict_stereo)
        if records:
            return _from_reference(base, records[0])
        if "g4" in methods and not opts.strict_stereo:
            isomers = known_isomers(info)
            if len(isomers) > 1:
                chosen = min(isomers, key=lambda ref: ref.kcal_mol)
                return _from_reference(base, replace(chosen, match="lowest_known_isomer"), isomers)
        if info.cycles == 1 and set(methods) & {"atlas", "atlas-e"} and excluded_atlas(info.smiles):
            base = replace(
                base, warnings=(*base.warnings, "Atlas 对应记录未通过保守匹配筛选，已跳过。")
            )
    if info.aromatic_cycles == info.cycles:
        return replace(base, error="所有环均为芳香环。开环会同时改变芳香稳定性，无法单独报告环张力。")
    if opts.method not in ("auto", "compute", "enthalpy", "fragment", "groups"):
        return replace(
            base, status="not_found", error="所选数据源没有可用的结构匹配，请使用 auto 或 compute。"
        )

    # Avoid importing SciPy and loading the weights during a table-only query.
    from ._compute import GROUP_URL, OPEN_URL, POTENTIAL, compute
    from ._geometry import GeometryError
    from .groups import GroupError
    from .opening import RingOpeningError

    method = "compute" if opts.method == "auto" else opts.method
    try:
        try:
            estimate = compute(info, method, opts.seed, opts.search)
        except RingOpeningError:
            if opts.method != "auto" or any(a.GetAtomicNum() != 6 for a in info.mol.GetAtoms()):
                raise
            estimate = compute(info, "groups", opts.seed, opts.search)
    except (RingOpeningError, GroupError) as exc:
        return replace(base, error=str(exc))
    except GeometryError as exc:
        return replace(base, status="failed", error=str(exc))
    notes = [*base.warnings, *estimate.notes]
    if opts.method == "auto" and estimate.method == "groups":
        notes.append("未找到合适的开环切口，自动改用烃类基团等价法。")
    return _finish(
        base,
        value=estimate.kcal_mol,
        method=estimate.method,
        notes=notes,
        resolved_smiles=estimate.resolved,
        quantity=(
            "H(298.15 K) / gas phase / RRHO"
            if estimate.method == "enthalpy"
            else "electronic energy / gas phase"
        ),
        reference=POTENTIAL,
        source=GROUP_URL if estimate.method == "groups" else OPEN_URL,
        equation=estimate.equation,
        match=estimate.quality,
        bounds=estimate.bounds,
        kind="opening_candidates",
        details=estimate.details,
    )


def _one(smiles, options):
    raw = smiles if isinstance(smiles, str) else ""
    try:
        info = parse(smiles)
        return replace(_calculate(info, options), smiles=raw)
    except InputError as exc:
        return Result(raw, exc.status, error=str(exc))
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        return Result(raw, "failed", error=f"结构或能量计算失败。{exc}")


def calculate(
    smiles: str,
    *,
    method: str = "auto",
    search: str = "standard",
    seed: int = DEFAULT_SEED,
    strict_stereo: bool = False,
) -> Result:
    """Calculate ring strain for one SMILES. Use .require() for raising behavior."""
    return _one(smiles, Options(method, search, seed, strict_stereo))


def calculate_many(
    smiles: Iterable[str],
    *,
    method: str = "auto",
    search: str = "standard",
    seed: int = DEFAULT_SEED,
    strict_stereo: bool = False,
    jobs: int = 1,
) -> Iterator[Result]:
    """Yield one result per input in order, with bounded memory and reusable minima."""
    if isinstance(smiles, (str, bytes)):
        raise TypeError("calculate_many 需要 SMILES 序列，单条请使用 calculate。")
    if type(jobs) is not int or not 1 <= jobs <= 32:
        raise ValueError("jobs 必须是 1 至 32 的整数。")
    opts = Options(method, search, seed, strict_stereo)
    if jobs == 1:
        return (_one(smi, opts) for smi in smiles)
    return _parallel(smiles, opts, jobs)


def _parallel(smiles, options, jobs):
    # Bound the number of submitted jobs even on Python <3.14. Do not send
    # an open file, a generator or an RDKit object to a child process.
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor
    from itertools import islice

    iterator = iter(smiles)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        queue = deque(pool.submit(_one, s, options) for s in islice(iterator, jobs * 2))
        for s in iterator:
            result = queue.popleft().result()
            queue.append(pool.submit(_one, s, options))
            yield result
        while queue:
            yield queue.popleft().result()
