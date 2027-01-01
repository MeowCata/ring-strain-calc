"""Whole-molecule AIMNet2 estimates for structures outside the tables."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from ._geometry import EV_TO_KCAL, GeometryError, Minimum, minimum, thermal_correction
from .groups import GroupError, group_counts, reference_energy
from .opening import Reaction, RingOpeningError, fragmented_reaction, reactions
from .structure import Structure

POTENTIAL = "AIMNet2 wB97M-D3 / member 0"
MODEL_URL = "https://doi.org/10.1039/D4SC08572H"
GROUP_URL = "https://doi.org/10.3390/chemistry2020022"
OPEN_URL = "https://doi.org/10.1021/jacsau.5c00667"


@dataclass(frozen=True)
class Estimate:
    method: str
    resolved: str
    kcal_mol: float
    bounds: tuple[float, float] | None
    equation: str
    quality: str
    notes: tuple[str, ...]
    details: dict


def _warnings(info: Structure, search: str, parent: Minimum):
    notes = ["气相电子能估算，未加零点能或温度校正。"]
    if info.unassigned:
        notes.append("输入的立体化学未指定完整。仅计算所采样的低能构型，请核对 resolved_smiles。")
    if info.cycles - info.aromatic_cycles > 1:
        notes.append("多环总量对断键位置及参考结构的拥挤程度敏感。")
    if info.aromatic_cycles:
        notes.append("保留芳香骨架，只估算其余环的开环能差。")
    if max(info.ring_sizes, default=0) >= 10 or rdMolDescriptors.CalcNumRotatableBonds(info.mol) >= 6:
        notes.append("大环或柔性分子可能漏掉低能构象，建议用 thorough 并更换种子复核。")
    if any(a.GetFormalCharge() for a in info.mol.GetAtoms()):
        notes.append("含形式电荷，未考虑溶剂和对离子，结果仅用于初筛。")
    if any(
        a.GetHybridization() == Chem.HybridizationType.SP and a.IsInRing() for a in info.mol.GetAtoms()
    ):
        notes.append("环内含 sp 杂化原子，高度弯曲的炔键或累积双键需用更高精度方法复核。")
    if any(a.GetAtomicNum() not in (1, 6, 7, 8, 9, 16, 17) for a in info.mol.GetAtoms()):
        notes.append("含较少验证的元素，需额外核对参考反应。")
    if rdMolDescriptors.CalcNumHBD(info.mol) > 0 and rdMolDescriptors.CalcNumHBA(info.mol) >= 2:
        notes.append("开环可能改变分子内氢键，能差可能包含非环张力贡献。")
    if search == "fast":
        notes.append("快速模式仅精修每个物种的一个合格构象。")
    if parent.fallback:
        notes.append("目标分子使用了备用三维构象生成方法。")
    if parent.attempted > parent.optimized:
        notes.append(
            f"目标分子精修的 {parent.attempted} 个构象中有 {parent.optimized} 个通过检查。"
            "其余构象未纳入能量比较。"
        )
    return notes


@lru_cache(maxsize=512)
def _signature(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    count = Counter()
    for a in mol.GetAtoms():
        count["atom", a.GetAtomicNum(), a.GetFormalCharge()] += 1
    for b in mol.GetBonds():
        z = sorted((b.GetBeginAtom().GetAtomicNum(), b.GetEndAtom().GetAtomicNum()))
        count[("bond", *z, b.GetBondTypeAsDouble())] += 1
    return count


def _side(species):
    return " + ".join(f"{count} {s}" if count != 1 else s for s, count in Counter(species).items())


def _evaluate(reaction: Reaction, parent: Minimum, seed: int, search: str, thermal: bool):
    left = (parent.resolved_smiles, *reaction.balanced)
    right = reaction.products
    if sum((_signature(s) for s in left), Counter()) != sum((_signature(s) for s in right), Counter()):
        raise RingOpeningError("参考反应未通过原子数、电荷及键类型守恒检查。")
    refs = {s: minimum(s, seed, search, thermal) for s in dict.fromkeys((*reaction.balanced, *right))}
    energy = math.fsum(
        [
            parent.energy_ev,
            *(refs[s].energy_ev for s in reaction.balanced),
            *(-refs[s].energy_ev for s in right),
        ]
    )
    result = {
        "kcal_mol": energy * EV_TO_KCAL,
        "equation": f"{_side(left)} -> {_side(right)}",
        "cuts": reaction.cuts,
        "balanced": reaction.balanced,
        "products": right,
        "quality": reaction.quality,
        "species": {s: asdict(m) for s, m in refs.items()},
        "warnings": reaction.warnings,
    }
    if thermal:
        corrections = {s: thermal_correction(s, seed, search) for s in (parent.smiles, *refs)}
        weight = Counter((parent.smiles, *reaction.balanced))
        weight.subtract(right)
        zpe = math.fsum(weight[s] * c.zpe_ev for s, c in corrections.items())
        delta = math.fsum(weight[s] * c.total_ev for s, c in corrections.items())
        result.update(
            electronic_kcal_mol=energy * EV_TO_KCAL,
            zero_kelvin_kcal_mol=(energy + zpe) * EV_TO_KCAL,
            correction_kcal_mol=delta * EV_TO_KCAL,
            kcal_mol=(energy + delta) * EV_TO_KCAL,
            thermal={s: asdict(c) for s, c in corrections.items()},
        )
    return result


def compute(info: Structure, method: str, seed: int, search: str) -> Estimate:
    """Compute a signed strain-energy difference, with full audit details."""
    limit = {"fast": 1, "standard": 3, "thorough": 8}[search]
    if method == "groups":
        counts = group_counts(info.mol)
        reference_ev = reference_energy(counts)
    else:
        # Reject protected cycles before the expensive geometry search.
        reactions(info.mol, 1)

    thermal = method == "enthalpy"
    parent = minimum(info.smiles, seed, search, thermal)
    notes = _warnings(info, search, parent)
    if thermal:
        notes[0] = "298.15 K 理想气体焓差，含零点能与刚性转子、谐振子校正。"
    details = {
        "potential": POTENTIAL,
        "model_url": MODEL_URL,
        "seed": seed,
        "search": search,
        "parent": asdict(parent),
        "ev_to_kcal_mol": EV_TO_KCAL,
    }
    if method == "groups":
        energy = (parent.energy_ev - reference_ev) * EV_TO_KCAL
        details.update(groups=counts, reference_ev=reference_ev)
        eq = "E(target) - [" + " + ".join(f"{num} {k}" for k, num in counts.items()) + "]"
        notes = [n for n in notes if "断键位置" not in n and "保留芳香骨架" not in n]
        notes.append("烃类基团等价估算，可能包含侧链拥挤或共轭的贡献。")
        return Estimate(
            method, parent.resolved_smiles, energy, None, eq, "groups", tuple(notes), details
        )

    # Transfer any newly resolved stereochemistry to the opened reference.
    model_mol = Chem.MolFromSmiles(parent.resolved_smiles)
    if Chem.MolToSmiles(model_mol, isomericSmiles=False) != Chem.MolToSmiles(
        info.mol, isomericSmiles=False
    ):
        raise GeometryError("优化后目标分子的连接关系发生改变。")
    if method == "fragment":
        choices = [fragmented_reaction(model_mol)]
        notes.append("多键拆分使用不同的参考片段，不宜与最小开环值直接混用。")
    else:
        choices = reactions(model_mol, limit + 1)
    candidates, rejected = [], []
    for rxn in choices[:limit]:
        try:
            candidates.append(_evaluate(rxn, parent, seed, search, thermal))
        except (GeometryError, RingOpeningError) as exc:
            rejected.append(str(exc))
    if not candidates:
        raise GeometryError("所有开环参考物均计算失败。" + rejected[0])

    # Maximize strain released. Compare complete balanced differences even
    # if a heteroatom cut changes the species on the left-hand side.
    best = max(candidates, key=lambda r: r["kcal_mol"])
    energy = best["kcal_mol"]
    if info.cycles > 1 and all(a.GetAtomicNum() == 6 for a in info.mol.GetAtoms()):
        # The same target energy, but an independent construction of the
        # reference. A 5 kcal/mol flag is a screening rule, not a confidence
        # bound. Always compare like quantities, including in enthalpy mode.
        try:
            group_ev = reference_energy(group_counts(info.mol))
        except GroupError:
            pass
        else:
            group_value = (parent.energy_ev - group_ev) * EV_TO_KCAL
            gap = abs(best.get("electronic_kcal_mol", energy) - group_value)
            details["group_crosscheck"] = {
                "electronic_kcal_mol": group_value,
                "difference_kcal_mol": gap,
                "flag_threshold_kcal_mol": 5.0,
            }
            if gap > 5.0:
                notes.append(
                    f"参考态敏感。与基团法的电子能估算相差 {gap:.1f} kcal/mol，"
                    "请复核拥挤的开环参考物并查阅独立数据。"
                )
    bounds = None
    if len(candidates) > 1:
        bounds = min(r["kcal_mol"] for r in candidates), energy
        notes.append("范围为已计算的不同开环反应所得的最小至最大值，不代表置信区间。")
    if len(choices) > limit:
        notes.append(f"同级开环候选较多，本次只尝试了前 {limit} 个不同的参考反应。")
    if rejected:
        notes.append(f"{len(rejected)} 个开环候选未通过计算或几何检查，已排除。")
    if best["quality"] == "forced":
        notes.append("使用取代碳或不饱和碳相邻的切口，参考物可能有额外位阻或电子效应。")
    if best["quality"] == "hetero":
        notes.append("使用扩展杂键封端规则，结果仅供探索。")
    notes.extend(best["warnings"])
    if thermal:
        wn = [f for corr in best["thermal"].values() for f in corr["frequencies_cm1"]]
        if min(wn) < 0:
            notes.append("存在不超过 25 cm⁻¹ 的小虚频，按绝对值处理，建议人工核对。")
        elif min(wn) < 50:
            notes.append("存在低于 50 cm⁻¹ 的低频模式，谐振近似可能不充分。")
    if any(m["starting_method"] != "MMFF94s" for m in [details["parent"], *best["species"].values()]):
        notes.append("部分初始构象未使用 MMFF94s 预筛，已用相同的 AIMNet2 势能精修。")
    if any(m["attempted"] > m["optimized"] for m in best["species"].values()):
        notes.append("部分参考物构象未通过优化或几何检查，结果可能受构象采样影响。")
    details.update(
        candidates=candidates,
        rejected=rejected,
        cuts=best["cuts"],
        cut_indices="zero-based atoms of resolved_smiles",
        candidate_limit=limit,
        selection="maximum_balanced_release",
    )
    return Estimate(
        method,
        parent.resolved_smiles,
        energy,
        bounds,
        best["equation"],
        best["quality"],
        tuple(notes),
        details,
    )
