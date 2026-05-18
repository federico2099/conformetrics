"""Atom-correspondence solvers.

When you compare two conformers of the same molecule produced by different
codes (RDKit and CREST), there is **no guarantee** that the atom ordering is
identical.  A naive pairwise RMSD on the raw coordinate arrays therefore
gives a meaningless answer.

This module provides several algorithms to find the permutation that maps
atoms of one conformer to atoms of the other:

* ``"graph"``  - molecular-graph isomorphism (recommended).  Uses RDKit to
  perceive bonds, then finds all isomorphisms with NetworkX (or RDKit's
  ``GetSubstructMatch`` for speed).  All chemically equivalent permutations
  are tried and the lowest-RMSD one is returned.
* ``"hungarian"`` - a coordinate-only Hungarian assignment on the inter-atom
  distance matrix between the two conformers (groups atoms of the same
  element).  Works without bond perception.
* ``"usr"`` / ``"usrcat"`` - shape descriptors (no atom matching, returns a
  dissimilarity instead of an RMSD).
* ``"inchi"`` - reorder both conformers using the canonical atom order from
  their InChI (very fast, but assumes well-defined connectivity).

The default is ``"graph"``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from conformetrics.core.conformer import Conformer


@dataclass
class AtomMatch:
    """Result of matching atoms of ``target`` onto ``reference``.

    Attributes
    ----------
    permutation
        ``permutation[i]`` is the index in ``target`` of the atom that
        corresponds to atom ``i`` in ``reference``.  Length = n_atoms.
        For descriptor-based matchers this is ``None``.
    rmsd
        RMSD in Angstrom after applying the permutation and Kabsch
        superposition.  For descriptor-based matchers this holds the
        descriptor distance instead.
    method
        Name of the matcher used.
    """

    permutation: Optional[np.ndarray]
    rmsd: float
    method: str


class AtomMatcher:
    """Solve the atom correspondence problem between two conformers.

    Parameters
    ----------
    method
        One of ``"graph"`` (default), ``"hungarian"``, ``"usr"``,
        ``"usrcat"``, ``"inchi"``.
    max_matches
        For graph isomorphism: cap on the number of automorphisms to try
        before returning the best one found.  Default 1000.
    """

    METHODS = ("graph", "hungarian", "usr", "usrcat", "inchi")

    def __init__(self, method: str = "graph", max_matches: int = 1000):
        if method not in self.METHODS:
            raise ValueError(
                f"Unknown method {method!r}; expected one of {self.METHODS}"
            )
        self.method = method
        self.max_matches = max_matches

    # ------------------------------------------------------------------
    def match(self, reference: Conformer, target: Conformer) -> AtomMatch:
        if reference.n_atoms != target.n_atoms:
            raise ValueError("Conformers have different atom counts.")
        if self.method == "graph":
            return self._match_graph(reference, target)
        if self.method == "hungarian":
            return self._match_hungarian(reference, target)
        if self.method == "inchi":
            return self._match_inchi(reference, target)
        if self.method in ("usr", "usrcat"):
            return self._match_descriptor(reference, target, self.method)
        raise AssertionError(f"unhandled method {self.method}")

    # ------------------------------------------------------------------
    # graph isomorphism (recommended)
    # ------------------------------------------------------------------
    def _match_graph(self, reference: Conformer, target: Conformer) -> AtomMatch:
        """Find atom mapping by molecular-graph isomorphism."""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RDKit is required for graph-isomorphism atom matching. "
                "Install with `conda install -c conda-forge rdkit` or use a different method."
            ) from exc

        ref_mol = _conformer_to_rdkit(reference)
        tgt_mol = _conformer_to_rdkit(target)

        # Use RDKit's substructure matching with full chirality off for symmetry handling.
        matches = ref_mol.GetSubstructMatches(
            tgt_mol, uniquify=False, useChirality=False, maxMatches=self.max_matches
        )
        if not matches:
            # try the reverse direction in case bond perception differs
            matches = tgt_mol.GetSubstructMatches(
                ref_mol, uniquify=False, useChirality=False, maxMatches=self.max_matches
            )
            matches = [tuple(np.argsort(m).tolist()) for m in matches]

        if not matches:
            # bond perception failed -> fall back to Hungarian
            return self._match_hungarian(reference, target)

        ref_xyz = reference.coordinates
        tgt_xyz = target.coordinates

        best_perm: Optional[np.ndarray] = None
        best_rmsd = np.inf
        for m in matches:
            perm = np.asarray(m, dtype=int)
            # ref atom i corresponds to tgt atom perm[i]
            r = compute_kabsch_rmsd(ref_xyz, tgt_xyz[perm])
            if r < best_rmsd:
                best_rmsd = r
                best_perm = perm

        return AtomMatch(permutation=best_perm, rmsd=float(best_rmsd), method="graph")

    # ------------------------------------------------------------------
    # Hungarian on coordinates, by element
    # ------------------------------------------------------------------
    def _match_hungarian(self, reference: Conformer, target: Conformer) -> AtomMatch:
        """Coordinate-only matching: Hungarian assignment within each element.

        The two conformers can be in very different orientations, so we run
        the iterative align-and-reassign loop from several initial orientations
        (identity + the seven axis-flip rotations) and keep the best result.
        This avoids getting stuck in local minima where the molecule is
        "upside-down" relative to the reference.
        """
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            from conformetrics.matching._lap import linear_sum_assignment

        ref_xyz = reference.coordinates
        tgt_xyz = target.coordinates
        n = reference.n_atoms
        elements = np.array(reference.elements)
        tgt_elements = np.array(target.elements)
        for el in np.unique(elements):
            if (elements == el).sum() != (tgt_elements == el).sum():
                raise ValueError(f"Element {el} count differs between conformers.")

        # Centre both for the inner loop
        ref_c = ref_xyz - ref_xyz.mean(axis=0)
        tgt0  = tgt_xyz - tgt_xyz.mean(axis=0)

        # Initial rotations to try
        init_rots = []
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    init_rots.append(np.diag([float(sx), float(sy), float(sz)]))

        best_perm = np.arange(n)
        best_rmsd = np.inf
        for R0 in init_rots:
            tgt_curr = tgt0 @ R0.T
            perm = np.arange(n)
            prev = np.inf
            for _ in range(30):
                # --- assign per element --------------------------------
                new_perm = np.empty(n, dtype=int)
                for el in np.unique(elements):
                    ref_idx = np.where(elements == el)[0]
                    tgt_idx = np.where(tgt_elements == el)[0]
                    cost = np.linalg.norm(
                        ref_c[ref_idx, None, :] - tgt_curr[tgt_idx, :], axis=2
                    )
                    row_ind, col_ind = linear_sum_assignment(cost)
                    new_perm[ref_idx[row_ind]] = tgt_idx[col_ind]

                # --- Kabsch on the current permutation -----------------
                permuted = tgt0[new_perm]  # already centred
                R = _kabsch_rotation(ref_c, permuted)
                tgt_curr = tgt0 @ R.T  # rotate the entire target by R, in original ordering

                rmsd = compute_kabsch_rmsd(ref_xyz, tgt_xyz[new_perm])
                perm = new_perm
                if abs(prev - rmsd) < 1e-7:
                    break
                prev = rmsd

            if rmsd < best_rmsd:
                best_rmsd = rmsd
                best_perm = perm

        return AtomMatch(permutation=best_perm, rmsd=float(best_rmsd), method="hungarian")

    # ------------------------------------------------------------------
    # InChI-canonical reordering
    # ------------------------------------------------------------------
    def _match_inchi(self, reference: Conformer, target: Conformer) -> AtomMatch:
        try:
            from rdkit import Chem
            from rdkit.Chem.inchi import MolToInchiAndAuxInfo
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RDKit (with InChI support) is required for InChI-based matching."
            ) from exc

        ref_mol = _conformer_to_rdkit(reference)
        tgt_mol = _conformer_to_rdkit(target)

        ref_perm = _inchi_atom_order(ref_mol)
        tgt_perm = _inchi_atom_order(tgt_mol)
        # Map ref atom i -> tgt atom that has the same canonical InChI position
        if ref_perm is None or tgt_perm is None:
            return self._match_hungarian(reference, target)

        # build a permutation 'perm' such that target[perm] is in same order as reference
        # both perms tell us "InChI position k -> atom index" in their molecules
        # invert to get atom -> InChI position
        ref_inv = np.argsort(ref_perm)
        tgt_inv = np.argsort(tgt_perm)
        # for each ref atom i, its InChI position is ref_inv[i]; we want the
        # tgt atom whose InChI position equals that, which is tgt_perm[ref_inv[i]]
        perm = tgt_perm[ref_inv]
        rmsd = compute_kabsch_rmsd(reference.coordinates, target.coordinates[perm])
        return AtomMatch(permutation=perm, rmsd=float(rmsd), method="inchi")

    # ------------------------------------------------------------------
    # USR / USRCAT (shape descriptors, no atom matching)
    # ------------------------------------------------------------------
    def _match_descriptor(
        self, reference: Conformer, target: Conformer, kind: str
    ) -> AtomMatch:
        try:
            from rdkit import Chem
            from rdkit.Chem import rdMolDescriptors
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RDKit is required for USR/USRCAT descriptors."
            ) from exc

        ref_mol = _conformer_to_rdkit(reference)
        tgt_mol = _conformer_to_rdkit(target)

        if kind == "usr":
            ref_desc = rdMolDescriptors.GetUSR(ref_mol)
            tgt_desc = rdMolDescriptors.GetUSR(tgt_mol)
            sim = rdMolDescriptors.GetUSRScore(ref_desc, tgt_desc)
        else:  # usrcat
            ref_desc = rdMolDescriptors.GetUSRCAT(ref_mol)
            tgt_desc = rdMolDescriptors.GetUSRCAT(tgt_mol)
            sim = rdMolDescriptors.GetUSRScore(ref_desc, tgt_desc)
        # Convert similarity in [0,1] to a dissimilarity 1 - sim
        return AtomMatch(permutation=None, rmsd=float(1.0 - sim), method=kind)


# ----------------------------------------------------------------------
# RMSD utilities (numpy-only Kabsch -- no scipy dependency)
# ----------------------------------------------------------------------
def kabsch_align(ref: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotate+translate ``target`` onto ``ref`` (both ``(n,3)``) and return the result."""
    ref_c = ref.mean(axis=0)
    tgt_c = target.mean(axis=0)
    R = _kabsch_rotation(ref - ref_c, target - tgt_c)
    return (target - tgt_c) @ R.T + ref_c


def _kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Optimal rotation matrix mapping ``Q`` onto ``P`` (already centered)."""
    H = Q.T @ P
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    return Vt.T @ D @ U.T


def compute_kabsch_rmsd(ref: np.ndarray, target: np.ndarray) -> float:
    """RMSD between two coordinate arrays after optimal Kabsch superposition.

    Atom ordering must already match.
    """
    ref = np.asarray(ref, dtype=float)
    target = np.asarray(target, dtype=float)
    if ref.shape != target.shape:
        raise ValueError(f"Shape mismatch: {ref.shape} vs {target.shape}")
    aligned = kabsch_align(ref, target)
    diff = ref - aligned
    return float(np.sqrt(np.sum(diff * diff) / ref.shape[0]))


# ----------------------------------------------------------------------
# RDKit helpers
# ----------------------------------------------------------------------
def _conformer_to_rdkit(c: Conformer):
    """Build an RDKit Mol with explicit Hs and 3D coords from a Conformer.

    Bonds are perceived from coordinates using RDKit's bond perception.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    rw = Chem.RWMol()
    for el in c.elements:
        rw.AddAtom(Chem.Atom(el))
    mol = rw.GetMol()
    mol = Chem.RWMol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(c.coordinates):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    # Perceive bonds from 3D
    Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_NONE)
    Chem.rdDetermineBonds.DetermineBonds(mol, charge=0)
    return mol.GetMol() if hasattr(mol, "GetMol") else mol


def _inchi_atom_order(mol):
    from rdkit.Chem.inchi import MolToInchiAndAuxInfo

    _, aux = MolToInchiAndAuxInfo(mol)
    # AuxInfo contains an "/N:" block with the canonical atom order (1-based)
    for token in aux.split("/"):
        if token.startswith("N:"):
            order = [int(x) - 1 for x in token[2:].split(",") if x]
            if len(order) == mol.GetNumAtoms():
                return np.asarray(order, dtype=int)
    return None
