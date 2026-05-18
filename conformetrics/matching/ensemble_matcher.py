"""Ensemble-to-ensemble matching strategies.

Once we know how to compute an RMSD between any two conformers, we still
need to decide *which* CREST conformer corresponds to *which* RDKit
conformer.  Three strategies are implemented:

* ``"best"`` (default) - for every CREST conformer, take the closest RDKit
  conformer (greedy 1-to-many; an RDKit conformer can be the partner of
  several CREST conformers).
* ``"hungarian"`` - solve the bipartite assignment so the *total* RMSD is
  minimised, with a 1-to-1 pairing.  Surplus conformers in the larger
  ensemble are reported as unmatched.
* ``"cluster"`` - cluster each ensemble independently by RMSD and compare
  cluster centroids and populations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.matching.atom_matcher import AtomMatcher


@dataclass
class EnsembleMatch:
    """Result of matching two ensembles.

    Attributes
    ----------
    pairs
        List of ``(i, j, rmsd)`` triples.  ``i`` is an index in ``a``,
        ``j`` is an index in ``b`` (or ``-1`` if unmatched, for cluster mode).
    unmatched_a
        Indices in ``a`` that were not paired.
    unmatched_b
        Indices in ``b`` that were not paired.
    rmsd_matrix
        Full RMSD matrix used to compute the matching.
    method
        ``"best"``, ``"hungarian"`` or ``"cluster"``.
    extra
        Method-specific extra info.
    """

    pairs: List[Tuple[int, int, float]]
    unmatched_a: List[int]
    unmatched_b: List[int]
    rmsd_matrix: np.ndarray
    method: str
    extra: dict = field(default_factory=dict)

    @property
    def n_matched(self) -> int:
        return len(self.pairs)

    def matched_rmsds(self) -> np.ndarray:
        return np.array([p[2] for p in self.pairs], dtype=float)


class EnsembleMatcher:
    """Match conformers between two ensembles.

    Parameters
    ----------
    method
        One of ``"best"`` (default), ``"hungarian"``, ``"cluster"``.
    rmsd_threshold
        For ``"best"``: a CREST conformer with no RDKit partner closer than
        this RMSD (in Angstrom) is reported as unmatched.  Default 1.0 A.
        For ``"cluster"``: clusters are merged below this threshold.
    matcher
        Underlying :class:`AtomMatcher` to use for the pairwise RMSDs.
        Default: graph isomorphism.
    """

    METHODS = ("best", "hungarian", "cluster")

    def __init__(
        self,
        method: str = "best",
        rmsd_threshold: float = 1.0,
        matcher: Optional[AtomMatcher] = None,
    ):
        if method not in self.METHODS:
            raise ValueError(
                f"Unknown method {method!r}; expected one of {self.METHODS}"
            )
        self.method = method
        self.rmsd_threshold = float(rmsd_threshold)
        self.atom_matcher = matcher or AtomMatcher(method="graph")

    # ------------------------------------------------------------------
    def match(
        self,
        a: ConformerEnsemble,
        b: ConformerEnsemble,
        rmsd_matrix: Optional[np.ndarray] = None,
    ) -> EnsembleMatch:
        """Run the matching.

        Parameters
        ----------
        a, b
            The two ensembles to compare.
        rmsd_matrix
            Pre-computed RMSD matrix (shape ``(len(a), len(b))``).  If
            given, no fresh atom matching is performed.  Useful to avoid
            recomputation when calling several methods.
        """
        if rmsd_matrix is None:
            from conformetrics.metrics.structural import rmsd_matrix as _rm

            rmsd_matrix = _rm(a, b, matcher=self.atom_matcher)

        if self.method == "best":
            return self._match_best(rmsd_matrix)
        if self.method == "hungarian":
            return self._match_hungarian(rmsd_matrix)
        if self.method == "cluster":
            return self._match_cluster(a, b, rmsd_matrix)
        raise AssertionError(self.method)

    # ------------------------------------------------------------------
    def _match_best(self, M: np.ndarray) -> EnsembleMatch:
        """For each row of M, pick the lowest column.

        A row whose best partner exceeds ``rmsd_threshold`` is treated as
        unmatched.  ``a`` is the *reference* (CREST), ``b`` the *target* (RDKit).
        """
        n_a, n_b = M.shape
        pairs: List[Tuple[int, int, float]] = []
        unmatched_a: List[int] = []
        used_b = set()
        for i in range(n_a):
            row = M[i]
            if np.all(np.isnan(row)):
                unmatched_a.append(i)
                continue
            j = int(np.nanargmin(row))
            r = float(row[j])
            if r > self.rmsd_threshold:
                unmatched_a.append(i)
            else:
                pairs.append((i, j, r))
                used_b.add(j)
        unmatched_b = [j for j in range(n_b) if j not in used_b]
        return EnsembleMatch(
            pairs=pairs,
            unmatched_a=unmatched_a,
            unmatched_b=unmatched_b,
            rmsd_matrix=M,
            method="best",
        )

    # ------------------------------------------------------------------
    def _match_hungarian(self, M: np.ndarray) -> EnsembleMatch:
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError:
            from conformetrics.matching._lap import linear_sum_assignment

        # pad to a square matrix with high cost so unmatched rows/cols stay unpaired
        n_a, n_b = M.shape
        n = max(n_a, n_b)
        big = np.where(np.isnan(M), 1e6, M)
        cost = np.full((n, n), 1e6)
        cost[:n_a, :n_b] = big

        row_ind, col_ind = linear_sum_assignment(cost)
        pairs: List[Tuple[int, int, float]] = []
        unmatched_a: List[int] = []
        unmatched_b: List[int] = list(range(n_b))
        for r, c in zip(row_ind, col_ind):
            if r >= n_a or c >= n_b:
                continue
            r_val = M[r, c]
            if np.isnan(r_val) or r_val > self.rmsd_threshold:
                unmatched_a.append(int(r))
            else:
                pairs.append((int(r), int(c), float(r_val)))
                if c in unmatched_b:
                    unmatched_b.remove(c)
        return EnsembleMatch(
            pairs=pairs,
            unmatched_a=unmatched_a,
            unmatched_b=unmatched_b,
            rmsd_matrix=M,
            method="hungarian",
        )

    # ------------------------------------------------------------------
    def _match_cluster(
        self,
        a: ConformerEnsemble,
        b: ConformerEnsemble,
        cross_M: np.ndarray,
    ) -> EnsembleMatch:
        """Cluster each ensemble independently, then pair cluster centroids.

        Uses simple hierarchical agglomerative clustering with single linkage
        below ``rmsd_threshold``.  No scipy dependency required.
        """
        labels_a = _cluster_ensemble(a, threshold=self.rmsd_threshold,
                                     atom_matcher=self.atom_matcher)
        labels_b = _cluster_ensemble(b, threshold=self.rmsd_threshold,
                                     atom_matcher=self.atom_matcher)

        centroids_a = _cluster_centroids(labels_a)
        centroids_b = _cluster_centroids(labels_b)

        # Build cluster-by-cluster RMSD using minimum cross-RMSD between members
        n_clu_a = len(centroids_a)
        n_clu_b = len(centroids_b)
        cluster_M = np.full((n_clu_a, n_clu_b), np.nan)
        for ai, members_a in enumerate(centroids_a):
            for bj, members_b in enumerate(centroids_b):
                vals = cross_M[np.ix_(members_a, members_b)]
                if np.all(np.isnan(vals)):
                    continue
                cluster_M[ai, bj] = float(np.nanmin(vals))

        # Now best-match on cluster matrix
        pairs: List[Tuple[int, int, float]] = []
        unmatched_a: List[int] = []
        used_b = set()
        for i in range(n_clu_a):
            row = cluster_M[i]
            if np.all(np.isnan(row)):
                unmatched_a.extend(centroids_a[i])
                continue
            j = int(np.nanargmin(row))
            r = float(row[j])
            if r > self.rmsd_threshold:
                unmatched_a.extend(centroids_a[i])
            else:
                # represent each cluster pair by its lowest-energy member pair
                ai_members = centroids_a[i]
                bj_members = centroids_b[j]
                # pick the pair with the smallest RMSD
                sub = cross_M[np.ix_(ai_members, bj_members)]
                ii, jj = np.unravel_index(np.nanargmin(sub), sub.shape)
                pairs.append(
                    (int(ai_members[ii]), int(bj_members[jj]), r)
                )
                used_b.add(j)
        unmatched_b: List[int] = []
        for j in range(n_clu_b):
            if j not in used_b:
                unmatched_b.extend(centroids_b[j])

        return EnsembleMatch(
            pairs=pairs,
            unmatched_a=unmatched_a,
            unmatched_b=unmatched_b,
            rmsd_matrix=cross_M,
            method="cluster",
            extra={
                "n_clusters_a": n_clu_a,
                "n_clusters_b": n_clu_b,
                "labels_a": labels_a.tolist(),
                "labels_b": labels_b.tolist(),
            },
        )


# ----------------------------------------------------------------------
def _cluster_ensemble(
    e: ConformerEnsemble,
    threshold: float,
    atom_matcher: AtomMatcher,
) -> np.ndarray:
    """Single-linkage agglomerative clustering by intra-ensemble RMSD."""
    from conformetrics.metrics.structural import rmsd_matrix as _rm

    M = _rm(e, e, matcher=atom_matcher)
    n = len(e)
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if not np.isnan(M[i, j]) and M[i, j] <= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    labels = np.array([find(i) for i in range(n)])
    # remap labels to 0..k-1
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse


def _cluster_centroids(labels: np.ndarray) -> List[List[int]]:
    """Return list-of-lists where the i-th sublist contains the indices in cluster i."""
    out: List[List[int]] = []
    for k in range(int(labels.max()) + 1):
        out.append(np.where(labels == k)[0].tolist())
    return out
