"""Boltzmann-population comparison metrics.

These metrics quantify *how well* the RDKit ensemble reproduces the
Boltzmann distribution that CREST produces.  They are useful as secondary
diagnostics in single-molecule comparisons and as aggregated statistics
across many molecules (see :class:`conformetrics.batch.BatchComparator`).

Most of these require the matched-pair information from an
:class:`EnsembleMatch`; the helpers therefore take a
:class:`ComparisonResult` (the bundle produced by ``EnsembleComparator``)
as input.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from conformetrics.comparator import ComparisonResult


# ----------------------------------------------------------------------
def top_k_agreement(result: "ComparisonResult", k: int = 1) -> bool:
    """Did both methods identify the same top-k most-populated conformer?

    Returns ``True`` if the *k-th most populated* conformer in CREST has its
    matched RDKit partner in the top-k of RDKit's own population ranking.

    For ``k=1`` (default), this answers the practical question: "does RDKit
    pick the same lowest-energy conformer as CREST?".
    """
    pop_c = result.populations_crest
    pop_r = result.populations_rdkit

    # rank conformers by population (descending), NaNs sink to the end
    def _topk(arr):
        idx = np.argsort(-np.where(np.isnan(arr), -np.inf, arr))
        return set(int(i) for i in idx[:k])

    crest_topk = _topk(pop_c)
    rdkit_topk = _topk(pop_r)

    # for each CREST top-k conformer, find its matched RDKit partner
    pair_lookup = {i: j for i, j, _ in result.primary_match.pairs}
    for i in crest_topk:
        if i not in pair_lookup:
            return False
        if pair_lookup[i] not in rdkit_topk:
            return False
    return True


# ----------------------------------------------------------------------
def population_recovery(result: "ComparisonResult") -> float:
    """Fraction of the CREST Boltzmann weight carried by matched conformers.

    Returns the sum of CREST populations over the matched-pair indices.
    A value of 1.0 means *all* the chemically relevant population (at the
    chosen temperature) has been recovered by RDKit; a value of 0.6 means
    RDKit missed conformers carrying 40 % of the total Boltzmann weight.

    This is often more informative than the raw "number of matched
    conformers" because high-energy conformers carry negligible weight at
    room temperature.
    """
    pop_c = result.populations_crest
    matched_i = [i for i, _, _ in result.primary_match.pairs]
    if not matched_i:
        return 0.0
    return float(np.nansum(pop_c[matched_i]))


# ----------------------------------------------------------------------
def kl_divergence_matched(result: "ComparisonResult", epsilon: float = 1e-12) -> float:
    """KL divergence between matched-pair populations (CREST || RDKit).

    Uses only the matched pairs; both population vectors are renormalised
    over the matched subset.  Returns ``+inf`` if any matched RDKit
    population is exactly zero (extremely unlikely in practice).

    Smaller is better: 0 means perfect agreement on the matched
    distribution.  This complements :func:`top_k_agreement`, which is a
    binary check.
    """
    pop_c = result.populations_crest
    pop_r = result.populations_rdkit
    if not result.primary_match.pairs:
        return float("nan")

    p = np.array([pop_c[i] for i, _, _ in result.primary_match.pairs], dtype=float)
    q = np.array([pop_r[j] for _, j, _ in result.primary_match.pairs], dtype=float)

    # renormalise
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q

    # KL(p || q)
    p_safe = np.where(p > 0, p, epsilon)
    q_safe = np.where(q > 0, q, epsilon)
    return float(np.sum(p_safe * np.log(p_safe / q_safe)))


# ----------------------------------------------------------------------
def population_mae(result: "ComparisonResult") -> float:
    """Mean absolute error on the matched-pair Boltzmann populations."""
    if not result.primary_match.pairs:
        return float("nan")
    pop_c = result.populations_crest
    pop_r = result.populations_rdkit
    diffs = [abs(pop_c[i] - pop_r[j]) for i, j, _ in result.primary_match.pairs]
    return float(np.mean(diffs))
