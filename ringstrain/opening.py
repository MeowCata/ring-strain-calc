"""Build balanced, non-aromatic ring-opening reactions from sanitized RDKit graphs.

The default reference adds one ethane per opened C–C bond. A fallback for
non-conjugated C(sp³)–X bonds preserves each element's local neighbours by
adding CH3–XHn (X = N, O or divalent S). Candidate enumeration is bounded.
No energy evaluation is performed in this module.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from rdkit import Chem

from .structure import mirror


class RingOpeningError(ValueError):
    """There is no usable balanced reference for the supplied structure."""


@dataclass(frozen=True)
class Reaction:
    """Target + balanced → products. Repeated SMILES encode stoichiometry."""

    cuts: tuple[tuple[int, int], ...]  # input atom indices, zero based
    balanced: tuple[str, ...]
    products: tuple[str, ...]
    quality: str
    warnings: tuple[str, ...] = ()


_SP3 = Chem.HybridizationType.SP3
_SINGLE = Chem.BondType.SINGLE
_QUALITY = ("ideal", "relaxed", "forced", "forced", "hetero")


def _ends(bond):
    return bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()


def _tier(bond):
    """Smaller numbers are preferable cuts. Protected bonds get no tier."""
    if (
        not bond.IsInRing()
        or bond.GetBondType() != _SINGLE
        or bond.GetIsAromatic()
        or bond.GetIsConjugated()
    ):
        return None
    atoms = (bond.GetBeginAtom(), bond.GetEndAtom())
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in atoms):
        return None
    if not any(a.GetAtomicNum() == 6 and a.GetHybridization() == _SP3 for a in atoms):
        return None
    for a in atoms:
        if a.GetAtomicNum() != 6:
            if a.GetIsAromatic():
                return None
            if a.GetAtomicNum() in (7, 8) or (a.GetAtomicNum() == 16 and a.GetTotalValence() == 2):
                return 4
            return None
    if any(a.GetHybridization() != _SP3 for a in atoms):
        return 3
    if any(a.GetTotalNumHs(includeNeighbors=True) != 2 for a in atoms):
        return 2
    for a in atoms:
        for edge in a.GetBonds():
            other = edge.GetOtherAtom(a)
            if other.GetAtomicNum() == 1 or edge.GetIdx() == bond.GetIdx():
                continue
            if (
                other.GetAtomicNum() != 6
                or other.GetHybridization() != _SP3
                or edge.GetBondType() != _SINGLE
                or other.GetTotalNumHs(includeNeighbors=True) != 2
            ):
                return 1
    return 0


class _Forest:
    def __init__(self, size):
        self.parent = list(range(size))

    def root(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i, j):
        a, b = self.root(i), self.root(j)
        self.parent[a] = b
        return a != b


def _plan(mol):
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise RingOpeningError("需要单个连通的分子。")
    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
        raise RingOpeningError("分子中含未定义原子，无法构造开环参照物。")
    graph = _Forest(mol.GetNumAtoms())
    tiers, protected, edges = {}, [], {}
    # Contract aromatic systems first. Aromatic cycles must remain intact.
    for b in mol.GetBonds():
        if b.GetIsAromatic():
            graph.join(*_ends(b))
        elif (t := _tier(b)) is not None:
            tiers[b.GetIdx()] = t
            edges[b.GetIdx()] = _ends(b)
        else:
            protected.append(_ends(b))
    if any(not graph.join(*edge) for edge in protected):
        raise RingOpeningError("至少一个非芳香环只能通过断开受保护的键打开，无法构造可靠参照物。")
    if not tiers:
        raise RingOpeningError("没有可打开的非芳香环。")
    # Reverse Kruskal: retain the least desirable cuts first, yielding exactly
    # one removal per independent non-aromatic cycle, even for fused cages.
    # Enantiomers should explore mirror-related candidate sets with the
    # same budget. Reflection leaves the input atom indices unchanged.
    reflected = mirror(mol)
    ranked = min((mol, reflected), key=Chem.MolToSmiles)
    ranks = Chem.CanonicalRankAtoms(ranked)
    order = sorted(tiers, key=lambda k: (-tiers[k], sorted(ranks[i] for i in edges[k])))
    fixed = tuple(graph.root(i) for i in range(mol.GetNumAtoms()))
    cuts = frozenset(k for k in order if not graph.join(*edges[k]))
    if not cuts:
        raise RingOpeningError("没有可打开的非芳香环。")
    return cuts, tiers, order, edges, fixed


def _candidates(plan, limit):
    """Bounded traversal of equal-cost spanning trees by single-edge swaps."""
    cuts, tiers, order, edges, fixed = plan
    queue, seen = deque([cuts]), {cuts}
    budget = max(32, 12 * limit)
    order_no = {k: j for j, k in enumerate(order)}
    while queue:
        state = queue.popleft()
        yield state
        if len(seen) >= budget:
            continue
        # An additional edge creates a unique path in the contracted tree.
        adj = [[] for _ in fixed]
        for k in order:
            if k not in state:
                u, v = (fixed[i] for i in edges[k])
                adj[u].append((v, k))
                adj[v].append((u, k))
        for k in sorted(state, key=order_no.get):
            start, end = (fixed[i] for i in edges[k])
            todo, parents = [start], {start: None}
            while todo and end not in parents:
                v = todo.pop()
                for w, j in adj[v]:
                    if w not in parents:
                        parents[w] = (v, j)
                        todo.append(w)
            path = []
            while end != start:
                end, j = parents[end]
                if tiers[j] == tiers[k]:
                    path.append(j)
            # An equivalent SMILES can reverse the original bond direction.
            # Use canonical edge ranks rather than either direction of the path.
            for j in sorted(path, key=order_no.get):
                alt = (state - {k}) | {j}
                if alt not in seen:
                    seen.add(alt)
                    queue.append(alt)
                    if len(seen) >= budget:
                        break
            if len(seen) >= budget:
                break


def _restore_cis(mol, opened, replacements):
    """An endocyclic double bond in a 3–7 membered ring has implicit cis geometry.

    Encode the relative orientation of its two ring neighbours *after* cutting,
    because the prior positions can now contain caps with different CIP ranks.
    """
    possible = {
        s.centeredOn for s in Chem.FindPotentialStereo(opened) if s.type == Chem.StereoType.Bond_Double
    }
    changed = False
    for b in mol.GetBonds():
        if (
            b.GetBondType() != Chem.BondType.DOUBLE
            or not b.IsInRing()
            or b.GetStereo() != Chem.BondStereo.STEREONONE
        ):
            continue
        i, j = _ends(b)
        new = opened.GetBondBetweenAtoms(i, j)
        if new.GetIdx() not in possible:
            continue
        pairs = []
        for ring in mol.GetRingInfo().AtomRings():
            if len(ring) > 7 or i not in ring or j not in ring:
                continue
            p, q = ring.index(i), ring.index(j)
            n = len(ring)
            if (q - p) % n not in (1, n - 1):
                continue
            pairs.append((ring[(2 * p - q) % n], ring[(2 * q - p) % n]))
        if pairs:
            a, d = pairs[0]
            if any((u == a) != (v == d) for u, v in pairs):
                raise RingOpeningError("多个小环对同一双键给出矛盾的顺反关系。")
            new.SetStereoAtoms(replacements.get((i, a), a), replacements.get((j, d), d))
            new.SetStereo(Chem.BondStereo.STEREOCIS)
            changed = True
    # Regenerating an existing set of directions needlessly can flip a
    # remote stereobond in polyenes with an imine (RDKit 2026.03).
    if changed:
        Chem.SetDoubleBondNeighborDirections(opened)
        Chem.AssignStereochemistry(opened, cleanIt=True, force=True)


def _reaction(mol, cut_ids, tiers):
    ids = sorted(cut_ids)
    ends = [tuple(sorted(_ends(mol.GetBondWithIdx(k)))) for k in ids]
    reagents = []
    for i, j in ends:
        a, b = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
        reagents.append("C" + (a if b.GetAtomicNum() == 6 else b).GetSymbol())

    # FragmentOnBonds keeps tetrahedral parity and maps every dummy isotope
    # to the index of the atom it replaces. Use a neutral saturated terminal
    # copy of that element, giving CH3–CH3, CH3–OH, CH3–NH2 or CH3–SH balance.
    opened = Chem.FragmentOnBonds(mol, ids, addDummies=True)
    replacements = {}
    for atom in opened.GetAtoms():
        if atom.GetAtomicNum() == 0:
            parent, old = atom.GetNeighbors()[0].GetIdx(), atom.GetIsotope()
            replacements[parent, old] = atom.GetIdx()
            atom.SetAtomicNum(mol.GetAtomWithIdx(old).GetAtomicNum())
            atom.SetIsotope(0)
            atom.SetNoImplicit(False)
    Chem.SanitizeMol(opened)
    Chem.AssignStereochemistry(opened, cleanIt=True, force=True)
    _restore_cis(mol, opened, replacements)
    if any(b.IsInRing() and not b.GetIsAromatic() for b in opened.GetBonds()):
        raise RingOpeningError("开环后仍存在非芳香环。")
    products = tuple(sorted(Chem.MolToSmiles(f) for f in Chem.GetMolFrags(opened, asMols=True)))
    quality = _QUALITY[max(tiers[k] for k in ids)]
    warnings = []
    if quality == "hetero":
        warnings.append("开环涉及碳与杂原子之间的单键，结果对封端和分子内氢键敏感。")
    if any(s.specified == Chem.StereoSpecified.Unspecified for s in Chem.FindPotentialStereo(opened)):
        warnings.append("开环参照物存在未指定的立体化学，结果可能受异构体选择影响。")
    return Reaction(tuple(sorted(ends)), tuple(sorted(reagents)), products, quality, tuple(warnings))


def reactions(mol: Chem.Mol, limit: int = 3) -> list[Reaction]:
    """Return up to limit distinct balanced references at the best available tier.

    The input must be a sanitized, connected RDKit molecule. This function
    leaves it unmodified and reports cut positions in its original atom order.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise RingOpeningError("开环候选数必须为正整数。")
    plan = _plan(mol)
    unique = {}
    for state in _candidates(plan, limit):
        rxn = _reaction(mol, state, plan[1])
        unique.setdefault((rxn.balanced, rxn.products), rxn)
        if len(unique) == limit:
            break
    return list(unique.values())


def fragmented_reaction(mol: Chem.Mol) -> Reaction:
    """Alternative reference cutting all ring C(sp³)–C(sp³) single bonds.

    Keep any extra cuts needed to open residual cycles. Unlike reactions(),
    the products can comprise multiple separate molecules.
    """
    cuts, tiers, *_ = _plan(mol)
    return _reaction(mol, cuts | {k for k, tier in tiers.items() if tier <= 2}, tiers)
