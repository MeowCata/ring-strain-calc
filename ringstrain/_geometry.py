"""Deterministic conformer search and local minimization in vacuum."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from threading import RLock

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolDescriptors, rdMolTransforms
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from ._aimnet import Potential
from .structure import ATOM_STEREO, mirror

# Exact SI elementary charge and Avogadro constant, thermochemical kcal.
EV_TO_KCAL = 96.48533212331002 / 4.184
# BLAS thread counts are process-wide. Serialize contexts inside one process.
_LOCK = RLock()


class GeometryError(ValueError):
    """A safe local minimum was not found."""


@dataclass(frozen=True)
class Minimum:
    smiles: str
    resolved_smiles: str
    energy_ev: float
    max_force: float
    generated: int
    attempted: int
    optimized: int
    starting_method: str
    fallback: bool


def _embed(mol, seed, count, *, random_first=False):
    """ETKDGv3, then distance geometry with random coordinates for tight rings."""
    for retry in (False, True):
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        p.numThreads = 1
        p.enforceChirality = True
        p.pruneRmsThresh = 0.16
        p.maxIterations = 22 if retry else 20
        p.useSmallRingTorsions = False
        p.useRandomCoords = random_first
        if retry:
            p.useRandomCoords = True
            p.useBasicKnowledge = False
            p.useExpTorsionAnglePrefs = False
            p.useMacrocycleTorsions = False
            p.useMacrocycle14config = False
        try:
            with rdBase.BlockLogs():
                tries = min(8, count) if retry else count
                ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=tries, params=p))
        except (RuntimeError, ValueError):
            ids = []
        if ids:
            return ids, retry
    raise GeometryError("未能生成满足环闭合与立体化学要求的三维构象。")


def _initial_geometries(parsed, target, seed, count, search):
    # An alkene forced into a trans ring is easier to embed without H–H
    # distance bounds. Preserve its double bond specification throughout.
    trans = any(
        b.IsInRing() and b.GetStereo() in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
        for b in parsed.GetBonds()
    )
    rings = parsed.GetRingInfo().AtomRings()
    flexible_ring = len(rings) > 1 or any(len(r) >= 7 for r in rings)
    work = Chem.Mol(target)
    ids = []
    fallback = False
    if not trans:
        try:
            ids, fallback = _embed(work, seed, count)
        except GeometryError:
            pass
    if not ids or (flexible_ring and search != "fast"):
        # Sampling with and without explicit hydrogens avoids missing the
        # low-energy chair/chair arrangement in some small fused systems.
        try:
            heavy = Chem.Mol(parsed)
            _embed(heavy, seed, min(32, count), random_first=trans)
            extra = Chem.AddHs(heavy, addCoords=True)
            if not ids:
                fallback = True
            for conf in extra.GetConformers():
                ids.append(work.AddConformer(conf, assignId=True))
        except (RuntimeError, ValueError):
            if not ids:
                ids, fallback = _embed(work, seed, count)
    # Give straight n-alkanes an all-anti starting point, while keeping
    # folded conformers as candidates. No dihedral is held fixed.
    if (
        not rings
        and parsed.GetNumAtoms() >= 4
        and all(
            a.GetAtomicNum() == 6
            and a.GetDegree() <= 2
            and a.GetHybridization() == Chem.HybridizationType.SP3
            for a in parsed.GetAtoms()
        )
    ):
        ends = [a.GetIdx() for a in parsed.GetAtoms() if a.GetDegree() == 1]
        path = Chem.GetShortestPath(parsed, *ends)
        conf = Chem.Conformer(work.GetConformer(ids[0]))
        for i in range(len(path) - 3):
            rdMolTransforms.SetDihedralDeg(conf, *path[i : i + 4], 180.0)
        ids.append(work.AddConformer(conf, assignId=True))
    return work, ids, fallback


def _prescreen(mol, ids):
    """The force field only ranks plausible starting structures."""
    with rdBase.BlockLogs():
        for name in ("MMFF94s", "UFF"):
            try:
                if name == "MMFF94s":
                    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=name)
                    if props is None:
                        continue
                    values = AllChem.MMFFOptimizeMoleculeConfs(
                        mol, numThreads=1, maxIters=500, mmffVariant=name
                    )
                else:
                    if not AllChem.UFFHasAllMoleculeParams(mol):
                        continue
                    props = None
                    values = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
                order = sorted(
                    (float(e), cid)
                    for cid, (flag, e) in zip(ids, values, strict=True)
                    if flag >= 0 and np.isfinite(e)
                )
                if order:
                    return name, props, order
            except (RuntimeError, ValueError):
                continue
    return "DG", None, [(float(k), cid) for k, cid in enumerate(ids)]


def _precondition(mol, cid, name, props, x):
    """Approximate curvature from the cheap force field, in eV / Å².

    This positive definite coordinate transform accelerates optimization.
    It contributes no energy or restraints to the AIMNet2 result.
    """
    if name == "DG" or len(x) > 330:
        return None
    try:
        if name == "MMFF94s":
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
        else:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
        if ff is None:
            return None
        step = 1e-4
        # CalcEnergy refreshes RDKit's cached pair distances. CalcGrad on
        # its own can otherwise use distances from the previous geometry.
        ff.CalcEnergy(x.tolist())
        grad = np.asarray(ff.CalcGrad(x.tolist()))
        h = np.empty((x.size, x.size))
        for i in range(x.size):
            trial = x.copy()
            trial[i] += step
            ff.CalcEnergy(trial.tolist())
            h[i] = (ff.CalcGrad(trial.tolist()) - grad) / (step * EV_TO_KCAL)
        if not np.isfinite(h).all():
            return None
        vals, vecs = np.linalg.eigh((h + h.T) * 0.5)
        return vecs / np.sqrt(np.clip(vals, 0.24, 200.0))
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return None


def _minimize(potential, mol, cid, name, props, tight, thermal=False):
    x0 = mol.GetConformer(cid).GetPositions().ravel()
    transform = _precondition(mol, cid, name, props, x0)

    def unscale(u):
        return x0 + (transform @ u if transform is not None else u)

    def objective(u):
        e, g, _ = potential.evaluate(unscale(u))
        grad = transform.T @ g.ravel() if transform is not None else g.ravel()
        return e - potential.shift, grad

    # Remove the constant atomic offsets during the line search.
    result = minimize(
        objective,
        np.zeros_like(x0),
        jac=True,
        method="BFGS",
        options={"maxiter": 180, "gtol": 0.00001 if thermal else (0.00025 if tight else 0.0013)},
    )
    xyz = unscale(result.x).reshape(-1, 3)
    e, grad, _ = potential.evaluate(xyz)
    fmax = float(np.max(np.linalg.norm(grad, axis=1)))
    cutoff = 0.001 if thermal else (0.015 if tight else 0.04)
    if not np.isfinite(e + fmax) or fmax > cutoff:
        raise GeometryError("几何优化未达到受力收敛条件。")
    return e, xyz, fmax


def _verify(mol, xyz):
    """Reject probable bond changes and loss of specified stereochemistry."""
    pt = Chem.GetPeriodicTable()
    radii = np.array([pt.GetRcovalent(a.GetAtomicNum()) for a in mol.GetAtoms()])
    distances = np.linalg.norm(xyz[:, None] - xyz, axis=2)
    ratios = distances / (radii[:, None] + radii)
    bonded = Chem.GetAdjacencyMatrix(mol).astype(bool)
    np.fill_diagonal(ratios, 2.0)
    if np.any(ratios[bonded] > 1.36) or np.any(ratios[bonded] < 0.66):
        raise GeometryError("优化后出现异常键长，可能发生了断键。")
    if np.any(ratios[~bonded] < 1.06):
        raise GeometryError("出现异常近的非键接触，分子连接关系可能已改变。")
    # Highly bent cyclic alkynes may relax to a different connectivity.
    # Keep normal short transannular contacts (e.g. bicyclo[1.1.1]pentane).
    carbon = np.array([a.GetAtomicNum() == 6 for a in mol.GetAtoms()])
    cc = carbon[:, None] & carbon[None, :] & ~np.eye(len(carbon), dtype=bool)
    if np.any(distances[cc & bonded] > 1.90) or np.any(distances[cc & ~bonded] < 1.68):
        raise GeometryError("优化后碳碳距离异常，疑似连接关系改变，已排除此构象。")

    test = Chem.Mol(mol)
    test.RemoveAllConformers()
    conf = Chem.Conformer(test.GetNumAtoms())
    conf.Set3D(True)
    for i, position in enumerate(xyz):
        conf.SetAtomPosition(i, position.tolist())
    test.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(test, replaceExistingTags=True)
    for ref, new in zip(mol.GetAtoms(), test.GetAtoms(), strict=True):
        if new.GetChiralTag() not in ATOM_STEREO:
            # A hypervalent atom can acquire a square-planar tag in 3D. RDKit
            # may retain an explicit H next to that atom on writing SMILES,
            # which must not be misdiagnosed as a changing bond graph.
            raise GeometryError(f"优化后 {new.GetSymbol()} 原子呈现不支持的非四面体立体构型。")
        if (
            ref.GetChiralTag()
            in (Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            and ref.GetChiralTag() != new.GetChiralTag()
        ):
            raise GeometryError("三维构象与指定的手性中心不一致。")
    # Compare the geometry of the *specified pair of substituents*. The
    # CIP priorities of neighboring stereocenters may change after assignment.
    for b in mol.GetBonds():
        if b.GetStereo() not in (
            Chem.BondStereo.STEREOE,
            Chem.BondStereo.STEREOZ,
            Chem.BondStereo.STEREOTRANS,
            Chem.BondStereo.STEREOCIS,
        ):
            continue
        a, d = b.GetStereoAtoms()
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        axis = xyz[j] - xyz[i]
        va = np.cross(axis, xyz[a] - xyz[i])
        vd = np.cross(axis, xyz[d] - xyz[j])
        cosine = np.dot(va, vd) / max(np.linalg.norm(va) * np.linalg.norm(vd), 1e-10)
        cis = b.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
        if (cosine if cis else -cosine) < 0.15:
            raise GeometryError("三维构象与指定的双键构型不一致。")
    return Chem.MolToSmiles(Chem.RemoveHs(test))


@lru_cache(maxsize=1024)
def _find_minimum(smiles: str, seed: int, search: str, thermal: bool):
    """Find a low-energy conformer. Reuse common reference species in a batch."""
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None:
        raise GeometryError("无法读取参考物结构。")
    rotors = rdMolDescriptors.CalcNumRotatableBonds(parsed)
    n_try, n_refine = {
        "fast": (8, 1),
        "standard": (min(48, 15 + 4 * rotors), 2),
        "thorough": (min(160, 50 + 9 * rotors), 6),
    }[search]
    target = Chem.AddHs(parsed)
    if target.GetNumAtoms() > 160:
        raise GeometryError("分子或开环参考物超过 160 个原子（含氢），超出本地优化范围。")
    # MMFF sanitization can change aromaticity flags. Keep the input untouched.
    work, ids, fallback = _initial_geometries(parsed, target, seed, n_try, search)
    method, props, order = _prescreen(work, ids)
    best = None
    seen = []
    refined = attempted = 0
    issue = "没有可用构象。"
    numbers = [a.GetAtomicNum() for a in target.GetAtoms()]
    with _LOCK, threadpool_limits(limits=1, user_api="blas"):
        potential = Potential(numbers, Chem.GetFormalCharge(target))
        for ff_energy, cid in order:
            if refined >= n_refine:
                break
            if any(abs(ff_energy - e) < 0.008 for e in seen):
                continue
            if best is not None and method != "DG" and ff_energy - order[0][0] > 8:
                break
            attempted += 1
            try:
                e, xyz, fmax = _minimize(
                    potential, work, cid, method, props, search == "thorough", thermal
                )
                resolved = _verify(target, xyz)
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                issue = str(exc)
                continue
            refined += 1
            seen.append(ff_energy)
            if best is None or e < best[0]:
                best = e, resolved, fmax, xyz
    if best is None:
        raise GeometryError(f"{smiles} 的 {attempted} 个精修构象均未通过检查。{issue}")
    state = Minimum(smiles, best[1], best[0], best[2], len(ids), attempted, refined, method, fallback)
    return state, best[3]


def _representative(smiles: str) -> str:
    if "@" not in smiles:
        return smiles
    reflected = Chem.MolToSmiles(mirror(Chem.MolFromSmiles(smiles)))
    return min(smiles, reflected)


def minimum(smiles: str, seed: int, search: str, thermal: bool = False) -> Minimum:
    """Sample each pair of enantiomers once in the achiral gas phase."""
    key = _representative(smiles)
    state = _find_minimum(key, seed, search, thermal)[0]
    if key == smiles:
        return state
    resolved = Chem.MolToSmiles(mirror(Chem.MolFromSmiles(state.resolved_smiles)))
    return replace(state, smiles=smiles, resolved_smiles=resolved)


@lru_cache(maxsize=512)
def thermal_correction(smiles: str, seed: int, search: str):
    from ._thermal import correction

    key = _representative(smiles)
    _, xyz = _find_minimum(key, seed, search, True)
    mol = Chem.AddHs(Chem.MolFromSmiles(key))
    z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    masses = np.array([a.GetMass() for a in mol.GetAtoms()])
    with _LOCK, threadpool_limits(limits=1, user_api="blas"):
        try:
            return correction(Potential(z, Chem.GetFormalCharge(mol)), xyz, masses)
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise GeometryError(f"{smiles} 的振动分析失败。{exc}") from exc
