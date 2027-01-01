"""SMILES normalization and cycle topology, independent of the energy model."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

ATOM_STEREO = frozenset(
    (
        Chem.ChiralType.CHI_UNSPECIFIED,
        Chem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
    )
)


class InputError(ValueError):
    """An invalid SMILES or an input outside the calculator's scope."""

    def __init__(self, status: str, message: str):
        self.status = status
        super().__init__(message)


@dataclass(frozen=True)
class Structure:
    mol: Chem.Mol
    smiles: str
    formula: str
    cycles: int
    aromatic_cycles: int
    ring_sizes: tuple[int, ...]
    ring_types: tuple[str, ...]
    unassigned: int
    warnings: tuple[str, ...]


def mirror(mol):
    """Invert all tetrahedral centers. Retain bond geometry and atom order."""
    reflected = Chem.Mol(mol)
    for atom in reflected.GetAtoms():
        if atom.GetChiralTag() in (
            Chem.ChiralType.CHI_TETRAHEDRAL_CW,
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        ):
            atom.InvertChirality()
    Chem.AssignStereochemistry(reflected, cleanIt=True, force=True)
    return reflected


def _aromatic_rank(mol):
    """Cycle rank of the aromatic subgraph, independent of SSSR choices."""
    adj: dict[int, set[int]] = {}
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adj.setdefault(i, set()).add(j)
            adj.setdefault(j, set()).add(i)
    remaining = set(adj)
    rank = sum(map(len, adj.values())) // 2 - len(adj)
    while remaining:
        rank += 1
        stack = [remaining.pop()]
        while stack:
            for j in adj[stack.pop()]:
                if j in remaining:
                    remaining.remove(j)
                    stack.append(j)
    return rank


def _ring_types(mol, rank, aromatic):
    """Descriptive labels, not a decomposition into independent energies."""
    if not rank:
        return ()
    labels = ["monocyclic" if rank == 1 else "polycyclic"]
    if aromatic:
        labels.append("aromatic")
    if rank > aromatic:
        labels.append("nonaromatic")
    if any(a.IsInRing() and a.GetAtomicNum() not in (1, 6) for a in mol.GetAtoms()):
        labels.append("heterocyclic")
    if any(not a.IsInRing() and a.GetAtomicNum() > 1 for a in mol.GetAtoms()):
        labels.append("substituted")
    if rank > 1:
        if rdMolDescriptors.CalcNumSpiroAtoms(mol):
            labels.append("spiro")
        if rdMolDescriptors.CalcNumBridgeheadAtoms(mol):
            labels.append("bridged")
        bond_sets = [set(r) for r in mol.GetRingInfo().BondRings()]
        # Two rings sharing exactly one full bond form a fused junction.
        if any(len(a & b) == 1 for i, a in enumerate(bond_sets) for b in bond_sets[i + 1 :]):
            labels.append("fused")
        ring_atoms = [set(r) for r in mol.GetRingInfo().AtomRings()]
        systems = []
        for ring in ring_atoms:
            merged = set(ring)
            for system in list(systems):
                if system & merged:
                    merged.update(system)
                    systems.remove(system)
            systems.append(merged)
        if len(systems) > 1:
            labels.append("separate_rings")
    return tuple(labels)


def _small_ring_trans(raw: str) -> bool:
    if "/" not in raw and "\\" not in raw:
        return False
    # Default RDKit cleanup silently discards E/Z for endocyclic double
    # bonds in small rings. Inspect directions before that cleanup occurs.
    params = Chem.SmilesParserParams()
    params.sanitize = params.removeHs = False
    params.parseName = params.allowCXSMILES = False
    mol = Chem.MolFromSmiles(raw, params)
    if mol is None:
        return False
    Chem.SanitizeMol(mol)
    Chem.SetBondStereoFromDirections(mol)
    for ring in mol.GetRingInfo().AtomRings():
        n = len(ring)
        if n > 7:
            continue
        for i, atom in enumerate(ring):
            b = mol.GetBondBetweenAtoms(atom, ring[(i + 1) % n])
            if b.GetStereo() not in (Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS):
                continue
            left, right = b.GetStereoAtoms()
            if b.GetBeginAtomIdx() != atom:
                left, right = right, left
            # The explicit markers can point at exocyclic substituents.
            flip = (left != ring[i - 1]) ^ (right != ring[(i + 2) % n])
            if (b.GetStereo() == Chem.BondStereo.STEREOTRANS) ^ flip:
                return True
    return False


def parse(smiles: str) -> Structure:
    if not isinstance(smiles, str) or not smiles.strip():
        raise InputError("invalid", "SMILES 为空或类型不是字符串。")
    raw = smiles.strip()
    if len(raw) > 4096:
        raise InputError("unsupported", "SMILES 超过 4096 个字符，超出小分子计算范围。")
    if not raw.isascii() or any(c.isspace() or ord(c) < 32 for c in raw):
        raise InputError("invalid", "仅接受单条 SMILES，请将分子名称或备注放在其他列。")
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(raw, params)
    if mol is None or mol.GetNumAtoms() == 0:
        raise InputError("invalid", "无法解析 SMILES，请检查闭环编号、括号、价态和芳香性。")
    with rdBase.BlockLogs():
        if _small_ring_trans(raw):
            raise InputError("unsupported", "七元或更小环上的反式双键无法可靠保留，已拒绝按顺式计算。")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise InputError("unsupported", "含多个不连通片段。请分别输入目标分子，盐和溶剂不会自动移除。")
    if mol.GetNumHeavyAtoms() > 64:
        raise InputError("unsupported", "超过 64 个重原子，超出本版小分子计算范围。")
    if any(a.GetAtomicNum() == 0 or a.HasQuery() for a in mol.GetAtoms()):
        raise InputError("unsupported", "存在通配符或查询原子，请输入具体分子。")
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        raise InputError("unsupported", "暂不处理同位素标记，参考热化学量可能随同位素改变。")
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise InputError("unsupported", "当前模型只适用于闭壳层，不能处理自由基。")
    if abs(Chem.GetFormalCharge(mol)) > 1:
        raise InputError("unsupported", "本版仅处理总电荷为 0、+1 或 -1 的单个分子。")
    allowed = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
    unknown = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomicNum() not in allowed})
    if unknown:
        raise InputError("unsupported", "未覆盖的元素有 " + "、".join(unknown) + "。")
    if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        raise InputError("unsupported", "本计算器面向含碳有机分子。")
    if any(
        b.GetBondType()
        not in (
            Chem.BondType.SINGLE,
            Chem.BondType.DOUBLE,
            Chem.BondType.TRIPLE,
            Chem.BondType.AROMATIC,
        )
        for b in mol.GetBonds()
    ):
        raise InputError("unsupported", "含非常规键，无法构造配平的参考反应。")
    notes = []
    if any(a.GetAtomMapNum() for a in mol.GetAtoms()):
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        notes.append("已忽略原子映射编号。")
    if any(a.GetChiralTag() not in ATOM_STEREO for a in mol.GetAtoms()):
        raise InputError("unsupported", "不支持非四面体中心的手性标注。")
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    # Reparse so atom order, conformer seeds, and candidate ranking depend
    # only on the normalized structure, not on how the user traversed it.
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        raise InputError("invalid", "规范化后的 SMILES 无法重新读入。")
    normalized = Chem.MolToSmiles(mol)
    if normalized != canonical:
        canonical = normalized
        mol = Chem.MolFromSmiles(canonical)
    cycles = mol.GetNumBonds() - mol.GetNumAtoms() + 1
    aromatic = _aromatic_rank(mol)
    sizes = tuple(sorted(map(len, mol.GetRingInfo().AtomRings())))
    unassigned = sum(
        s.specified != Chem.StereoSpecified.Specified for s in Chem.FindPotentialStereo(mol)
    )
    return Structure(
        mol,
        canonical,
        rdMolDescriptors.CalcMolFormula(mol),
        cycles,
        aromatic,
        sizes,
        _ring_types(mol, cycles, aromatic),
        unassigned,
        tuple(notes),
    )
