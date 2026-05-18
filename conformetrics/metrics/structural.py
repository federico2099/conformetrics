"""Structural metrics: pairwise RMSD with atom-correspondence handling."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from conformetrics.core.conformer import Conformer
from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.matching.atom_matcher import AtomMatcher, AtomMatch


def compute_rmsd(
    reference: Conformer,
    target: Conformer,
    matcher: Optional[AtomMatcher] = None,
) -> AtomMatch:
    """RMSD between two conformers, solving the atom-correspondence problem.

    Parameters
    ----------
    reference, target
        The two :class:`Conformer` objects to compare.
    matcher
        :class:`AtomMatcher` instance.  If ``None``, a graph-isomorphism
        matcher is used.

    Returns
    -------
    :class:`~conformetrics.matching.atom_matcher.AtomMatch`
        Holds the optimal permutation and the RMSD in Angstrom.
    """
    if matcher is None:
        matcher = AtomMatcher(method="graph")
    return matcher.match(reference, target)


def rmsd_matrix(
    a: ConformerEnsemble,
    b: ConformerEnsemble,
    matcher: Optional[AtomMatcher] = None,
    progress: bool = False,
) -> np.ndarray:
    """Compute the full RMSD matrix between two ensembles.

    Returns an ``(len(a), len(b))`` array where ``M[i, j]`` is the RMSD
    between conformer ``i`` of ensemble ``a`` and conformer ``j`` of
    ensemble ``b`` after solving the atom correspondence with ``matcher``.

    Parameters
    ----------
    a, b
        Two ensembles of conformers of the same molecule.
    matcher
        :class:`AtomMatcher` instance (default: graph isomorphism).
    progress
        If ``True``, print a progress line every 10% of work done.
    """
    if matcher is None:
        matcher = AtomMatcher(method="graph")

    n_a, n_b = len(a), len(b)
    M = np.full((n_a, n_b), np.nan, dtype=float)

    total = n_a * n_b
    step = max(1, total // 10)
    for i, ci in enumerate(a):
        for j, cj in enumerate(b):
            try:
                m = matcher.match(ci, cj)
                M[i, j] = m.rmsd
            except Exception as exc:  # pragma: no cover - defensive
                M[i, j] = np.nan
            if progress and (i * n_b + j) % step == 0:
                pct = 100.0 * (i * n_b + j) / total
                print(f"[rmsd_matrix] {pct:5.1f}% done", flush=True)
    return M
