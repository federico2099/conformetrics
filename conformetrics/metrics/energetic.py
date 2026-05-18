"""Energetic metrics: Boltzmann populations and stat comparisons."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional, Sequence, Union

import numpy as np

from conformetrics.core.units import EnergyUnit, convert_energy

# Boltzmann constant in Hartree / Kelvin
K_B_HARTREE_PER_K = 3.166811563e-6  # CODATA: k_B = 1.380649e-23 J/K -> /Eh


def boltzmann_populations(
    energies,
    temperature: float = 298.15,
    unit: Union[str, EnergyUnit] = "hartree",
) -> np.ndarray:
    """Compute the Boltzmann populations of a set of conformers.

    Parameters
    ----------
    energies
        Sequence of absolute energies (any non-NaN values, NaNs ignored).
    temperature
        Temperature in Kelvin.  Default 298.15 K.
    unit
        Unit of ``energies``.  Default ``"hartree"``.

    Returns
    -------
    numpy.ndarray
        Populations summing to 1 over the non-NaN entries.  NaNs in the
        input become NaNs in the output.
    """
    e = np.asarray(energies, dtype=float)
    e_h = convert_energy(e, unit, EnergyUnit.HARTREE)
    pops = np.full_like(e_h, np.nan)
    mask = ~np.isnan(e_h)
    if not mask.any():
        return pops
    e_rel = e_h[mask] - np.min(e_h[mask])
    w = np.exp(-e_rel / (K_B_HARTREE_PER_K * temperature))
    pops[mask] = w / w.sum()
    return pops


@dataclass
class EnergyStatistics:
    """Summary statistics comparing two paired energy series.

    Attributes
    ----------
    n
        Number of paired (non-NaN) data points.
    mae
        Mean absolute error in kcal/mol.
    rmse
        Root-mean-square error in kcal/mol.
    max_error
        Maximum absolute error in kcal/mol.
    mean_signed_error
        Mean signed error (target - reference) in kcal/mol.
    pearson_r
        Pearson correlation coefficient of the *relative* energies.
    spearman_r
        Spearman rank correlation coefficient of the *relative* energies.
    """

    n: int
    mae: float
    rmse: float
    max_error: float
    mean_signed_error: float
    pearson_r: float
    spearman_r: float

    def to_dict(self) -> dict:
        return asdict(self)


def energy_statistics(
    reference,
    target,
    unit: Union[str, EnergyUnit] = "kcal/mol",
) -> EnergyStatistics:
    """Compare two paired energy series.

    Both inputs must be sequences of the *same length*.  NaN entries are
    excluded from all metrics.

    Energies are first converted to ``unit`` (default kcal/mol) and then
    expressed *relative to the minimum* of the reference series, so the
    metrics are invariant to constant shifts.
    """
    ref = np.asarray(reference, dtype=float)
    tgt = np.asarray(target, dtype=float)
    if ref.shape != tgt.shape:
        raise ValueError(f"Shape mismatch: ref {ref.shape} vs tgt {tgt.shape}")

    mask = ~(np.isnan(ref) | np.isnan(tgt))
    if mask.sum() < 2:
        return EnergyStatistics(
            n=int(mask.sum()),
            mae=float("nan"),
            rmse=float("nan"),
            max_error=float("nan"),
            mean_signed_error=float("nan"),
            pearson_r=float("nan"),
            spearman_r=float("nan"),
        )

    ref_u = convert_energy(ref[mask], EnergyUnit.HARTREE, unit) \
        if EnergyUnit.parse(unit) != EnergyUnit.HARTREE else ref[mask]
    tgt_u = convert_energy(tgt[mask], EnergyUnit.HARTREE, unit) \
        if EnergyUnit.parse(unit) != EnergyUnit.HARTREE else tgt[mask]

    # express both relative to their own minima (constant shifts removed)
    ref_rel = ref_u - np.min(ref_u)
    tgt_rel = tgt_u - np.min(tgt_u)

    err = tgt_rel - ref_rel
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    max_err = float(np.max(np.abs(err)))
    mse = float(np.mean(err))

    # Pearson
    pearson = float(_pearson(ref_rel, tgt_rel))
    # Spearman (rank-based) - implement without scipy
    spearman = float(_spearman(ref_rel, tgt_rel))

    return EnergyStatistics(
        n=int(mask.sum()),
        mae=mae,
        rmse=rmse,
        max_error=max_err,
        mean_signed_error=mse,
        pearson_r=pearson,
        spearman_r=spearman,
    )


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    rx = _rank(x)
    ry = _rank(y)
    return _pearson(rx, ry)


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (handles ties), like scipy.stats.rankdata(method='average')."""
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=float)
    n = x.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1  # 1-based
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks
