"""High-level facade tying parsers, matchers, and metrics together."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Optional, Union

import numpy as np

from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.core.units import EnergyUnit, convert_energy
from conformetrics.matching.atom_matcher import AtomMatcher
from conformetrics.matching.ensemble_matcher import EnsembleMatcher, EnsembleMatch
from conformetrics.metrics.structural import rmsd_matrix
from conformetrics.metrics.energetic import (
    boltzmann_populations,
    energy_statistics,
    EnergyStatistics,
)


@dataclass
class ComparisonResult:
    """Bundle of everything produced by :class:`EnsembleComparator`."""

    crest: ConformerEnsemble
    rdkit: ConformerEnsemble
    rmsd_matrix: np.ndarray
    matches: dict                  # method -> EnsembleMatch
    energy_stats: EnergyStatistics  # for the default ("best") matching
    populations_crest: np.ndarray
    populations_rdkit: np.ndarray
    temperature: float
    rmsd_threshold: float

    # ------------------------------------------------------------------
    @property
    def primary_match(self) -> EnsembleMatch:
        """The matching used for headline statistics (default ``"best"``)."""
        # Prefer 'best' if present, else pick whichever was computed.
        if "best" in self.matches:
            return self.matches["best"]
        return next(iter(self.matches.values()))

    # ------------------------------------------------------------------
    def recovery_rate(self) -> float:
        """Fraction of CREST conformers with at least one RDKit partner
        within ``rmsd_threshold``."""
        m = self.primary_match
        n_crest = len(self.crest)
        return m.n_matched / n_crest if n_crest else 0.0

    # ------------------------------------------------------------------
    def summary(self) -> str:
        m = self.primary_match
        rmsds = m.matched_rmsds()
        lines = [
            f"=== conformetrics comparison summary ===",
            f"  CREST ensemble : {len(self.crest)} conformers",
            f"  RDKit ensemble : {len(self.rdkit)} conformers",
            f"  Temperature    : {self.temperature} K",
            f"  RMSD threshold : {self.rmsd_threshold} A",
            f"",
            f"  matching strategy : {m.method}",
            f"    matched pairs   : {m.n_matched}",
            f"    unmatched CREST : {len(m.unmatched_a)}",
            f"    unmatched RDKit : {len(m.unmatched_b)}",
            f"    mean matched RMSD : "
            f"{np.mean(rmsds) if rmsds.size else float('nan'):.3f} A",
            f"    max  matched RMSD : "
            f"{np.max(rmsds)  if rmsds.size else float('nan'):.3f} A",
            f"    recovery rate     : {100 * self.recovery_rate():.1f}%",
            f"",
            f"  energy comparison (matched pairs, kcal/mol):",
            f"    n      : {self.energy_stats.n}",
            f"    MAE    : {self.energy_stats.mae:.3f}",
            f"    RMSE   : {self.energy_stats.rmse:.3f}",
            f"    max    : {self.energy_stats.max_error:.3f}",
            f"    Pearson  r : {self.energy_stats.pearson_r:+.3f}",
            f"    Spearman r : {self.energy_stats.spearman_r:+.3f}",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        out = {
            "crest": {
                "n_conformers": len(self.crest),
                "formula": self.crest.formula,
                "energies_hartree": self.crest.energies("hartree").tolist(),
                "rel_energies_kcalmol": self.crest.relative_energies("kcal/mol").tolist(),
                "boltzmann_populations": self.populations_crest.tolist(),
            },
            "rdkit": {
                "n_conformers": len(self.rdkit),
                "formula": self.rdkit.formula,
                "energies_hartree": self.rdkit.energies("hartree").tolist(),
                "rel_energies_kcalmol": self.rdkit.relative_energies("kcal/mol").tolist(),
                "boltzmann_populations": self.populations_rdkit.tolist(),
            },
            "settings": {
                "temperature_K": self.temperature,
                "rmsd_threshold_A": self.rmsd_threshold,
            },
            "matchings": {},
            "energy_stats": self.energy_stats.to_dict(),
            "rmsd_matrix": self.rmsd_matrix.tolist(),
        }
        for name, m in self.matches.items():
            out["matchings"][name] = {
                "pairs": [list(p) for p in m.pairs],
                "unmatched_crest": list(m.unmatched_a),
                "unmatched_rdkit": list(m.unmatched_b),
                "extra": m.extra,
            }
        return out

    def save_json(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=_json_default))


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Type {type(obj)} not JSON serialisable")


# ======================================================================
class EnsembleComparator:
    """Glue object that runs the full RDKit-vs-CREST comparison.

    Parameters
    ----------
    crest, rdkit
        :class:`ConformerEnsemble` objects to compare.  ``crest`` is treated
        as the *reference* (we ask "did RDKit recover what CREST found?").
    temperature
        Temperature for Boltzmann populations.  Default 298.15 K.
    rmsd_threshold
        Distance threshold (Angstrom) for the "matched" classification.
    matching_methods
        List of ensemble-matching strategies to run.  Default
        ``("best", "hungarian", "cluster")``.
    atom_matching_method
        Method used by the underlying :class:`AtomMatcher`.
        Default ``"graph"``.
    """

    def __init__(
        self,
        crest: ConformerEnsemble,
        rdkit: ConformerEnsemble,
        temperature: float = 298.15,
        rmsd_threshold: float = 1.0,
        matching_methods=("best", "hungarian", "cluster"),
        atom_matching_method: str = "graph",
    ):
        if crest.n_atoms != rdkit.n_atoms:
            raise ValueError(
                f"Atom-count mismatch: CREST {crest.n_atoms}, RDKit {rdkit.n_atoms}"
            )
        from collections import Counter

        if Counter(crest.elements) != Counter(rdkit.elements):
            raise ValueError(
                "Element composition differs between CREST and RDKit ensembles."
            )
        self.crest = crest
        self.rdkit = rdkit
        self.temperature = float(temperature)
        self.rmsd_threshold = float(rmsd_threshold)
        self.matching_methods = tuple(matching_methods)
        self.atom_matching_method = atom_matching_method

    # ------------------------------------------------------------------
    def run(self, progress: bool = False) -> ComparisonResult:
        atom_matcher = AtomMatcher(method=self.atom_matching_method)
        # one heavy computation, reused by every matching strategy
        M = rmsd_matrix(self.crest, self.rdkit, matcher=atom_matcher, progress=progress)

        matches: dict = {}
        for name in self.matching_methods:
            em = EnsembleMatcher(
                method=name,
                rmsd_threshold=self.rmsd_threshold,
                matcher=atom_matcher,
            )
            try:
                matches[name] = em.match(self.crest, self.rdkit, rmsd_matrix=M)
            except ImportError as exc:
                # method needs an unavailable optional dep (e.g. scipy)
                print(f"[warn] skipping matching method {name!r}: {exc}")

        if not matches:
            raise RuntimeError("No matching methods could be run.")

        # primary match for energy stats
        primary = matches.get("best") or next(iter(matches.values()))
        crest_E = self.crest.energies("hartree")
        rdkit_E = self.rdkit.energies("hartree")
        ref_E = np.array([crest_E[i] for i, _, _ in primary.pairs])
        tgt_E = np.array([rdkit_E[j] for _, j, _ in primary.pairs])
        stats = energy_statistics(ref_E, tgt_E, unit="kcal/mol")

        # populations
        pop_crest = boltzmann_populations(crest_E, self.temperature, "hartree")
        pop_rdkit = boltzmann_populations(rdkit_E, self.temperature, "hartree")

        return ComparisonResult(
            crest=self.crest,
            rdkit=self.rdkit,
            rmsd_matrix=M,
            matches=matches,
            energy_stats=stats,
            populations_crest=pop_crest,
            populations_rdkit=pop_rdkit,
            temperature=self.temperature,
            rmsd_threshold=self.rmsd_threshold,
        )
