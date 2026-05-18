"""Matplotlib plots for the comparison report."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

# matplotlib is imported lazily so the package is importable in headless setups
def _plt():
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    return plt


# ----------------------------------------------------------------------
def plot_energy_ladder(
    result,
    ax=None,
    save: Optional[Union[str, Path]] = None,
    sort: bool = True,
):
    """Side-by-side ladder plot of relative conformer energies (kcal/mol)."""
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = ax.figure

    crest_e = result.crest.relative_energies("kcal/mol")
    rdkit_e = result.rdkit.relative_energies("kcal/mol")
    if sort:
        crest_e = np.sort(crest_e)
        rdkit_e = np.sort(rdkit_e)

    for e in crest_e:
        ax.hlines(e, 0.05, 0.45, colors="tab:blue", linewidth=2)
    for e in rdkit_e:
        ax.hlines(e, 0.55, 0.95, colors="tab:orange", linewidth=2)

    ax.set_xticks([0.25, 0.75])
    ax.set_xticklabels(["CREST", "RDKit"])
    ax.set_xlim(0, 1)
    ax.set_ylabel("Relative energy / kcal mol$^{-1}$")
    ax.set_title("Conformer energy ladder")
    ax.grid(axis="y", alpha=0.3)
    if save:
        fig.tight_layout()
        fig.savefig(save, dpi=150)
    return fig, ax


# ----------------------------------------------------------------------
def plot_population_bars(
    result,
    ax=None,
    save: Optional[Union[str, Path]] = None,
    sort_by: str = "energy",
):
    """Two side-by-side bar charts of Boltzmann populations."""
    plt = _plt()
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    else:
        fig = ax.figure
        axes = ax

    for ax, label, ensemble, pop in (
        (axes[0], "CREST", result.crest, result.populations_crest),
        (axes[1], "RDKit", result.rdkit, result.populations_rdkit),
    ):
        rel = ensemble.relative_energies("kcal/mol")
        if sort_by == "energy":
            order = np.argsort(rel)
        else:
            order = np.argsort(-pop)
        idx = np.arange(len(pop))
        ax.bar(idx, pop[order] * 100, color="steelblue", alpha=0.8)
        ax.set_xlabel(f"{label} conformer index (sorted)")
        ax.set_title(f"{label} ({len(ensemble)} conformers)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Boltzmann population / %")
    fig.suptitle(f"Boltzmann populations at T = {result.temperature} K")
    if save:
        fig.tight_layout()
        fig.savefig(save, dpi=150)
    return fig, axes


# ----------------------------------------------------------------------
def plot_rmsd_heatmap(
    result,
    ax=None,
    save: Optional[Union[str, Path]] = None,
    annotate: bool = False,
    vmax: Optional[float] = None,
):
    """Color-coded heatmap of the (CREST x RDKit) RMSD matrix."""
    plt = _plt()
    M = result.rmsd_matrix
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure
    if vmax is None:
        finite = M[np.isfinite(M)]
        vmax = float(np.percentile(finite, 95)) if finite.size else 1.0
    im = ax.imshow(M, aspect="auto", cmap="viridis_r", vmin=0, vmax=vmax,
                   interpolation="nearest")
    fig.colorbar(im, ax=ax, label="RMSD / A")
    ax.set_xlabel("RDKit conformer index")
    ax.set_ylabel("CREST conformer index")
    ax.set_title("Pairwise heavy-atom RMSD (graph-matched)")

    # mark matched pairs
    for i, j, _ in result.primary_match.pairs:
        ax.plot(j, i, marker="o", mfc="none", mec="white", ms=10, mew=1.4)

    if annotate and M.size <= 400:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="white" if v > vmax / 2 else "black", fontsize=7)
    if save:
        fig.tight_layout()
        fig.savefig(save, dpi=150)
    return fig, ax


# ----------------------------------------------------------------------
def plot_cumulative_population(
    result,
    ax=None,
    save: Optional[Union[str, Path]] = None,
):
    """Cumulative Boltzmann population vs number of conformers used."""
    plt = _plt()
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure

    for label, pop, color in (
        ("CREST", result.populations_crest, "tab:blue"),
        ("RDKit", result.populations_rdkit, "tab:orange"),
    ):
        sorted_pop = np.sort(pop)[::-1]
        cum = np.cumsum(sorted_pop)
        ax.plot(np.arange(1, cum.size + 1), cum * 100,
                marker="o", color=color, label=label)
    ax.axhline(95, color="grey", linestyle="--", alpha=0.5)
    ax.text(1, 95.5, "95%", color="grey", fontsize=9)
    ax.set_xlabel("Number of conformers (most populated first)")
    ax.set_ylabel("Cumulative Boltzmann population / %")
    ax.set_title(f"Cumulative population at T = {result.temperature} K")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend()
    if save:
        fig.tight_layout()
        fig.savefig(save, dpi=150)
    return fig, ax


# ----------------------------------------------------------------------
def plot_all(result, out_dir: Union[str, Path]) -> dict:
    """Render every standard plot to ``out_dir`` and return a name->path dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    plot_energy_ladder(result, save=out_dir / "energy_ladder.png")
    paths["energy_ladder"] = out_dir / "energy_ladder.png"
    plot_population_bars(result, save=out_dir / "populations.png")
    paths["populations"] = out_dir / "populations.png"
    plot_rmsd_heatmap(result, save=out_dir / "rmsd_heatmap.png")
    paths["rmsd_heatmap"] = out_dir / "rmsd_heatmap.png"
    plot_cumulative_population(result, save=out_dir / "cumulative_population.png")
    paths["cumulative_population"] = out_dir / "cumulative_population.png"
    return paths
