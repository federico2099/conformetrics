"""Benchmark a series of molecules: run the CREST-vs-RDKit comparison on
each system, then aggregate the per-molecule metrics into population-level
statistics.

The main entry point is :class:`BatchComparator`.  You give it a list of
:class:`MoleculeJob` objects describing each system; it returns a
:class:`BatchResult` carrying both the per-molecule :class:`MoleculeReport`
records and convenience methods for cross-molecule statistics, plots, and
HTML/CSV reports.

Example
-------
>>> from conformetrics import MoleculeJob, BatchComparator
>>> jobs = [
...     MoleculeJob(name="indole",
...                 crest_dir="benchmark/indole/crest_run",
...                 rdkit_smiles="c1ccc2[nH]ccc2c1"),
...     MoleculeJob(name="aniline",
...                 crest_dir="benchmark/aniline/crest_run",
...                 rdkit_xyz_file="benchmark/aniline/rdkit_conformers.xyz",
...                 rdkit_energies_file="benchmark/aniline/rdkit_energies.txt"),
...     ...
... ]
>>> result = BatchComparator(jobs, temperature=298.15).run()
>>> print(result.summary())
>>> result.save_csv("benchmark_per_molecule.csv")
>>> result.save_html("benchmark_report.html")
"""
from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Union

import numpy as np

from conformetrics.comparator import ComparisonResult, EnsembleComparator
from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.parsers.crest import CrestParser
from conformetrics.parsers.rdkit_parser import RDKitParser
from conformetrics.generators.rdkit_generator import RDKitGenerator, ConformerGenSettings
from conformetrics.metrics.population import (
    top_k_agreement, population_recovery, kl_divergence_matched, population_mae,
)


# ======================================================================
# MoleculeJob: one row of the benchmark manifest
# ======================================================================
@dataclass
class MoleculeJob:
    """One entry in a benchmark: how to obtain CREST and RDKit ensembles for
    one molecule.

    The CREST side is always parsed from a directory (or explicit files).
    The RDKit side can be supplied in one of three mutually-exclusive ways:

    * ``rdkit_xyz_file`` (+ optional ``rdkit_energies_file``) - parse an
      existing RDKit run, like a normal :class:`RDKitParser`.
    * ``rdkit_smiles`` - generate the ensemble in-process with
      :class:`RDKitGenerator.from_smiles`.
    * ``rdkit_xyz_starting`` - generate the ensemble in-process with
      :class:`RDKitGenerator.from_xyz` (bonds perceived from coordinates).

    Attributes
    ----------
    name
        Free-form identifier (e.g. "mol_007" or "phenol").  Must be unique
        across the batch.
    crest_dir, crest_xyz, crest_energies
        CREST input.  Either ``crest_dir`` or ``crest_xyz`` is required.
    crest_use_rotamers
        Pass to ``CrestParser(use_rotamers=...)``.
    rdkit_xyz_file, rdkit_energies_file
        Existing RDKit multi-XYZ + energies (parse mode).
    rdkit_smiles
        SMILES to embed (generate mode).
    rdkit_xyz_starting
        XYZ starting geometry to embed (generate mode).
    rdkit_charge
        Net charge for XYZ-based generation.  Default 0.
    rdkit_gen_settings
        :class:`ConformerGenSettings` override for this molecule.  If
        ``None``, the batch-level default is used.
    rdkit_energy_unit
        Unit for RDKit energies in parse mode.  Default ``"kcal/mol"``.
    metadata
        Free-form dict you can attach (chemical class, source, etc.); it is
        propagated into the :class:`MoleculeReport`.
    """

    name: str

    crest_dir: Optional[Union[str, Path]] = None
    crest_xyz: Optional[Union[str, Path]] = None
    crest_energies: Optional[Union[str, Path]] = None
    crest_use_rotamers: bool = False

    rdkit_xyz_file: Optional[Union[str, Path]] = None
    rdkit_energies_file: Optional[Union[str, Path]] = None
    rdkit_smiles: Optional[str] = None
    rdkit_xyz_starting: Optional[Union[str, Path]] = None
    rdkit_charge: int = 0
    rdkit_gen_settings: Optional[ConformerGenSettings] = None
    rdkit_energy_unit: str = "kcal/mol"

    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def __post_init__(self):
        if not (self.crest_dir or self.crest_xyz):
            raise ValueError(
                f"{self.name}: provide crest_dir or crest_xyz."
            )
        rdkit_sources = [
            self.rdkit_xyz_file, self.rdkit_smiles, self.rdkit_xyz_starting,
        ]
        if sum(x is not None for x in rdkit_sources) != 1:
            raise ValueError(
                f"{self.name}: provide exactly one of rdkit_xyz_file=, "
                f"rdkit_smiles= or rdkit_xyz_starting=."
            )

    # ------------------------------------------------------------------
    def parse_crest(self) -> ConformerEnsemble:
        return CrestParser(
            directory=self.crest_dir,
            conformers_xyz=self.crest_xyz,
            energies_file=self.crest_energies,
            use_rotamers=self.crest_use_rotamers,
        ).parse()

    def parse_or_generate_rdkit(
        self, default_settings: Optional[ConformerGenSettings] = None,
    ) -> ConformerEnsemble:
        if self.rdkit_xyz_file is not None:
            return RDKitParser(
                xyz=self.rdkit_xyz_file,
                energies=self.rdkit_energies_file,
                energy_unit=self.rdkit_energy_unit,
            ).parse()

        settings = self.rdkit_gen_settings or default_settings or ConformerGenSettings()
        if self.rdkit_smiles is not None:
            return RDKitGenerator(smiles=self.rdkit_smiles,
                                  settings=settings).generate()
        return RDKitGenerator(xyz=self.rdkit_xyz_starting,
                              charge=self.rdkit_charge,
                              settings=settings).generate()


# ======================================================================
# Per-molecule report
# ======================================================================
@dataclass
class MoleculeReport:
    """Per-molecule outcome of the batch run.

    Successful runs have ``ok=True`` and all metric fields populated.
    Failures have ``ok=False`` and ``error`` set; metric fields are NaN.
    """

    name: str
    ok: bool = True
    error: Optional[str] = None

    formula: Optional[str] = None
    n_atoms: Optional[int] = None
    n_crest: Optional[int] = None
    n_rdkit: Optional[int] = None

    # structural
    recovery_rate: float = float("nan")
    matched_pairs: int = 0
    unmatched_crest: int = 0
    unmatched_rdkit: int = 0
    mean_matched_rmsd: float = float("nan")
    max_matched_rmsd: float = float("nan")

    # energetic
    energy_mae_kcalmol: float = float("nan")
    energy_rmse_kcalmol: float = float("nan")
    energy_max_kcalmol: float = float("nan")
    pearson_r: float = float("nan")
    spearman_r: float = float("nan")

    # population (Boltzmann)
    top1_same: Optional[bool] = None
    top3_same: Optional[bool] = None
    population_recovered: float = float("nan")
    population_kl: float = float("nan")
    population_mae: float = float("nan")

    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ======================================================================
# Batch result
# ======================================================================
class BatchResult:
    """Container for the results of a batch run.

    Holds per-molecule :class:`MoleculeReport` records and provides
    cross-molecule aggregation helpers, CSV/JSON dumps, plots and an HTML
    report.
    """

    def __init__(self, reports: List[MoleculeReport],
                 temperature: float = 298.15,
                 rmsd_threshold: float = 1.0):
        self.reports = reports
        self.temperature = temperature
        self.rmsd_threshold = rmsd_threshold

    # ------------------------------------------------------------------
    @property
    def n_total(self) -> int:
        return len(self.reports)

    @property
    def n_ok(self) -> int:
        return sum(1 for r in self.reports if r.ok)

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.reports if not r.ok)

    def successes(self) -> List[MoleculeReport]:
        return [r for r in self.reports if r.ok]

    def failures(self) -> List[MoleculeReport]:
        return [r for r in self.reports if not r.ok]

    # ------------------------------------------------------------------
    # data export
    # ------------------------------------------------------------------
    def to_dataframe(self):
        """Return a pandas DataFrame with one row per molecule."""
        import pandas as pd

        return pd.DataFrame([r.to_dict() for r in self.reports])

    def save_csv(self, path: Union[str, Path]) -> Path:
        df = self.to_dataframe()
        df.to_csv(Path(path), index=False)
        return Path(path)

    def save_json(self, path: Union[str, Path]) -> Path:
        Path(path).write_text(json.dumps(
            [r.to_dict() for r in self.reports], indent=2,
            default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o,
        ))
        return Path(path)

    # ------------------------------------------------------------------
    # aggregated stats
    # ------------------------------------------------------------------
    def aggregate_statistics(self) -> dict:
        """Compute cross-molecule summary stats over successful runs."""
        ok = self.successes()
        if not ok:
            return {"n_ok": 0, "n_total": self.n_total}

        def _stats(values: Sequence[float]) -> dict:
            arr = np.array([v for v in values if v is not None and not np.isnan(v)],
                           dtype=float)
            if arr.size == 0:
                return {"n": 0}
            return {
                "n":     int(arr.size),
                "mean":  float(arr.mean()),
                "median": float(np.median(arr)),
                "std":   float(arr.std()),
                "min":   float(arr.min()),
                "max":   float(arr.max()),
                "iqr":   float(np.percentile(arr, 75) - np.percentile(arr, 25)),
                "p25":   float(np.percentile(arr, 25)),
                "p75":   float(np.percentile(arr, 75)),
            }

        out = {
            "n_total":  self.n_total,
            "n_ok":     self.n_ok,
            "n_failed": self.n_failed,
            "recovery_rate":         _stats([r.recovery_rate for r in ok]),
            "mean_matched_rmsd":     _stats([r.mean_matched_rmsd for r in ok]),
            "max_matched_rmsd":      _stats([r.max_matched_rmsd for r in ok]),
            "energy_mae_kcalmol":    _stats([r.energy_mae_kcalmol for r in ok]),
            "energy_rmse_kcalmol":   _stats([r.energy_rmse_kcalmol for r in ok]),
            "pearson_r":             _stats([r.pearson_r for r in ok]),
            "spearman_r":            _stats([r.spearman_r for r in ok]),
            "population_recovered":  _stats([r.population_recovered for r in ok]),
            "population_kl":         _stats([r.population_kl for r in ok]),
            "population_mae":        _stats([r.population_mae for r in ok]),
            "top1_same_fraction":    (
                np.mean([1.0 if r.top1_same else 0.0 for r in ok
                         if r.top1_same is not None])
                if any(r.top1_same is not None for r in ok) else float("nan")
            ),
            "top3_same_fraction":    (
                np.mean([1.0 if r.top3_same else 0.0 for r in ok
                         if r.top3_same is not None])
                if any(r.top3_same is not None for r in ok) else float("nan")
            ),
        }
        return out

    # ------------------------------------------------------------------
    def summary(self) -> str:
        s = self.aggregate_statistics()
        if not self.successes():
            return f"BatchResult: {self.n_failed} failed, no successful runs."

        def _fmt(d: dict, fmt: str = "{:.3f}") -> str:
            if not d or d.get("n", 0) == 0:
                return "(no data)"
            return (f"mean={fmt.format(d['mean'])} "
                    f"median={fmt.format(d['median'])} "
                    f"std={fmt.format(d['std'])} "
                    f"[{fmt.format(d['min'])}, {fmt.format(d['max'])}]")

        def _fmt_frac(v: float) -> str:
            return "n/a" if v is None or np.isnan(v) else f"{v:.1%}"

        lines = [
            f"=== conformetrics batch summary ===",
            f"  molecules        : {self.n_total} ({self.n_ok} ok, {self.n_failed} failed)",
            f"  temperature      : {self.temperature} K",
            f"  rmsd threshold   : {self.rmsd_threshold} A",
            f"",
            f"  Recovery rate    : {_fmt(s['recovery_rate'])}",
            f"  Mean matched RMSD/A  : {_fmt(s['mean_matched_rmsd'])}",
            f"  Energy MAE  /kcal/mol: {_fmt(s['energy_mae_kcalmol'])}",
            f"  Energy RMSE /kcal/mol: {_fmt(s['energy_rmse_kcalmol'])}",
            f"  Pearson r        : {_fmt(s['pearson_r'])}",
            f"  Spearman r       : {_fmt(s['spearman_r'])}",
            f"",
            f"  Boltzmann recovery (sum of CREST weight) : {_fmt(s['population_recovered'])}",
            f"  Boltzmann population KL (matched)        : {_fmt(s['population_kl'])}",
            f"  Top-1 conformer agreement fraction       : {_fmt_frac(s['top1_same_fraction'])}",
            f"  Top-3 conformer agreement fraction       : {_fmt_frac(s['top3_same_fraction'])}",
        ]
        if self.failures():
            lines.append("")
            lines.append(f"  Failed molecules ({self.n_failed}):")
            for r in self.failures():
                lines.append(f"    - {r.name}: {r.error}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # plots & HTML report
    # ------------------------------------------------------------------
    def plot_recovery_histogram(self, ax=None, save=None):
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4))
        else:
            fig = ax.figure
        vals = [r.recovery_rate for r in self.successes()
                if not np.isnan(r.recovery_rate)]
        ax.hist(np.array(vals) * 100, bins=20, color="steelblue", edgecolor="white")
        ax.set_xlabel("Recovery rate (%)")
        ax.set_ylabel("Number of molecules")
        ax.set_title(f"Per-molecule recovery rate (n={len(vals)})")
        ax.grid(alpha=0.3)
        if save:
            fig.tight_layout(); fig.savefig(save, dpi=150)
        return fig, ax

    def plot_correlation_box(self, ax=None, save=None):
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4))
        else:
            fig = ax.figure
        pearsons  = [r.pearson_r  for r in self.successes() if not np.isnan(r.pearson_r)]
        spearmans = [r.spearman_r for r in self.successes() if not np.isnan(r.spearman_r)]
        ax.boxplot([pearsons, spearmans], labels=["Pearson r", "Spearman r"],
                   patch_artist=True,
                   boxprops=dict(facecolor="lightblue"))
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(0, color="grey", linestyle=":", alpha=0.5)
        ax.set_ylabel("Correlation coefficient")
        ax.set_title(f"Per-molecule energy correlation (n={len(pearsons)})")
        ax.grid(alpha=0.3)
        if save:
            fig.tight_layout(); fig.savefig(save, dpi=150)
        return fig, ax

    def plot_n_conformers_scatter(self, ax=None, save=None):
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 6))
        else:
            fig = ax.figure
        xs = [r.n_crest for r in self.successes()]
        ys = [r.n_rdkit for r in self.successes()]
        ax.scatter(xs, ys, alpha=0.7, s=40, edgecolor="white", color="tab:blue")
        mx = max(max(xs, default=1), max(ys, default=1))
        ax.plot([0, mx], [0, mx], "--", color="grey", alpha=0.5)
        ax.set_xlabel("# CREST conformers")
        ax.set_ylabel("# RDKit conformers")
        ax.set_title("Ensemble size comparison")
        ax.grid(alpha=0.3)
        if save:
            fig.tight_layout(); fig.savefig(save, dpi=150)
        return fig, ax

    def plot_mae_histogram(self, ax=None, save=None):
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(7, 4))
        else:
            fig = ax.figure
        vals = [r.energy_mae_kcalmol for r in self.successes()
                if not np.isnan(r.energy_mae_kcalmol)]
        ax.hist(vals, bins=20, color="seagreen", edgecolor="white")
        ax.set_xlabel("Energy MAE / kcal mol$^{-1}$")
        ax.set_ylabel("Number of molecules")
        ax.set_title(f"Per-molecule energy MAE (n={len(vals)})")
        ax.grid(alpha=0.3)
        if save:
            fig.tight_layout(); fig.savefig(save, dpi=150)
        return fig, ax

    def plot_all(self, out_dir: Union[str, Path]) -> dict:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        paths = {}
        self.plot_recovery_histogram(save=out / "batch_recovery_hist.png");        paths["recovery_hist"] = out / "batch_recovery_hist.png"
        self.plot_correlation_box(save=out / "batch_correlation_box.png");          paths["correlation_box"] = out / "batch_correlation_box.png"
        self.plot_n_conformers_scatter(save=out / "batch_nconf_scatter.png");       paths["nconf_scatter"] = out / "batch_nconf_scatter.png"
        self.plot_mae_histogram(save=out / "batch_mae_hist.png");                   paths["mae_hist"] = out / "batch_mae_hist.png"
        return paths

    def save_html(self, path: Union[str, Path]) -> Path:
        """Self-contained HTML report aggregating the whole batch."""
        import base64, io
        import matplotlib.pyplot as plt
        path = Path(path)

        def _embed(fn):
            fig, _ = fn()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        imgs = {
            "rec": _embed(self.plot_recovery_histogram),
            "cor": _embed(self.plot_correlation_box),
            "sca": _embed(self.plot_n_conformers_scatter),
            "mae": _embed(self.plot_mae_histogram),
        }

        rows = []
        for r in self.reports:
            if r.ok:
                rows.append(
                    f"<tr><td>{r.name}</td><td>{r.formula or ''}</td>"
                    f"<td>{r.n_crest}</td><td>{r.n_rdkit}</td>"
                    f"<td>{r.recovery_rate * 100:.1f}%</td>"
                    f"<td>{r.mean_matched_rmsd:.3f}</td>"
                    f"<td>{r.energy_mae_kcalmol:.3f}</td>"
                    f"<td>{r.pearson_r:+.3f}</td>"
                    f"<td>{r.spearman_r:+.3f}</td>"
                    f"<td>{('Y' if r.top1_same else 'N') if r.top1_same is not None else ''}</td>"
                    f"<td>{r.population_recovered:.3f}</td>"
                    f"</tr>"
                )
            else:
                rows.append(
                    f"<tr style='background:#fdd'><td>{r.name}</td>"
                    f"<td colspan='10'>FAILED: {r.error}</td></tr>"
                )
        rows_html = "\n".join(rows)

        agg = self.aggregate_statistics()
        def _f(stat_dict, fmt="{:.3f}"):
            if not isinstance(stat_dict, dict) or stat_dict.get("n", 0) == 0:
                return "—"
            return fmt.format(stat_dict["mean"]) + " ± " + fmt.format(stat_dict["std"])
        agg_html = "\n".join(f"<tr><td>{k}</td><td>{_f(v)}</td></tr>"
                              for k, v in agg.items()
                              if isinstance(v, dict))

        html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>conformetrics batch report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
          max-width: 1200px; margin: 2em auto; padding: 0 1em; color: #222; }}
  h1 {{ border-bottom: 2px solid #444; padding-bottom: 0.2em; }}
  h2 {{ margin-top: 2em; color: #225; }}
  .grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.85em; }}
  th, td {{ border: 1px solid #ddd; padding: 4px 6px; text-align: right; }}
  th {{ background: #eef; }}
  td:first-child, th:first-child {{ text-align: left; }}
  img {{ max-width: 100%; border: 1px solid #ccc; border-radius: 4px; }}
</style></head>
<body>
<h1>conformetrics batch benchmark</h1>
<p><b>{self.n_ok}</b>/{self.n_total} molecules OK ({self.n_failed} failed).
   T = {self.temperature} K, RMSD threshold = {self.rmsd_threshold} A.</p>

<h2>Aggregated statistics</h2>
<table><tr><th>Metric</th><th>mean ± std</th></tr>{agg_html}</table>

<h2>Distributions</h2>
<div class='grid'>
  <div><img src="{imgs['rec']}" alt="recovery rate histogram"></div>
  <div><img src="{imgs['cor']}" alt="correlation box plot"></div>
  <div><img src="{imgs['mae']}" alt="MAE histogram"></div>
  <div><img src="{imgs['sca']}" alt="n_conformers scatter"></div>
</div>

<h2>Per-molecule table</h2>
<table>
  <tr><th>name</th><th>formula</th><th>n CREST</th><th>n RDKit</th>
      <th>recovery</th><th>mean RMSD/A</th><th>MAE kcal/mol</th>
      <th>Pearson</th><th>Spearman</th><th>top1 same</th><th>pop. recovered</th></tr>
  {rows_html}
</table>
</body></html>"""
        path.write_text(html)
        return path


# ======================================================================
# BatchComparator
# ======================================================================
class BatchComparator:
    """Run :class:`EnsembleComparator` over a list of :class:`MoleculeJob`
    instances and aggregate the per-molecule metrics.

    Parameters
    ----------
    jobs
        Sequence of :class:`MoleculeJob` to run.
    temperature, rmsd_threshold, atom_matching_method, matching_methods
        Passed straight through to :class:`EnsembleComparator`.
    default_gen_settings
        Default :class:`ConformerGenSettings` used when a job that asks for
        generation does not supply its own settings.
    n_workers
        ``1`` (default): sequential.  ``>1``: run ``n_workers`` parallel
        processes via ``concurrent.futures.ProcessPoolExecutor``.
    on_failure
        ``"warn"`` (default): print a warning and continue.
        ``"raise"``: re-raise the first exception.
        ``"silent"``: collect the failure without printing.
    progress
        If ``True``, print a one-line update as each molecule completes.
    """

    def __init__(
        self,
        jobs: Sequence[MoleculeJob],
        temperature: float = 298.15,
        rmsd_threshold: float = 1.0,
        atom_matching_method: str = "graph",
        matching_methods: Sequence[str] = ("best",),
        default_gen_settings: Optional[ConformerGenSettings] = None,
        n_workers: int = 1,
        on_failure: str = "warn",
        progress: bool = True,
    ):
        names = [j.name for j in jobs]
        if len(set(names)) != len(names):
            raise ValueError("MoleculeJob names must be unique.")
        if on_failure not in ("warn", "raise", "silent"):
            raise ValueError(f"on_failure must be warn/raise/silent, got {on_failure!r}")
        self.jobs = list(jobs)
        self.temperature = float(temperature)
        self.rmsd_threshold = float(rmsd_threshold)
        self.atom_matching_method = atom_matching_method
        self.matching_methods = tuple(matching_methods)
        self.default_gen_settings = default_gen_settings
        self.n_workers = int(n_workers)
        self.on_failure = on_failure
        self.progress = bool(progress)

    # ------------------------------------------------------------------
    def run(self) -> BatchResult:
        """Run every job, return a :class:`BatchResult`."""
        if self.n_workers <= 1:
            reports = [self._run_one(job) for job in self.jobs]
        else:
            reports = self._run_parallel()
        return BatchResult(reports,
                           temperature=self.temperature,
                           rmsd_threshold=self.rmsd_threshold)

    # ------------------------------------------------------------------
    def _run_parallel(self) -> List[MoleculeReport]:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        results: dict = {}
        with ProcessPoolExecutor(max_workers=self.n_workers) as pool:
            futures = {pool.submit(_run_one_pickleable, job, self._settings_blob()): job
                       for job in self.jobs}
            for fut in as_completed(futures):
                job = futures[fut]
                try:
                    rep = fut.result()
                except Exception as exc:  # pragma: no cover - defensive
                    rep = MoleculeReport(name=job.name, ok=False,
                                         error=f"{type(exc).__name__}: {exc}")
                results[job.name] = rep
                if self.progress:
                    flag = "ok" if rep.ok else "FAIL"
                    print(f"[batch] {job.name:20s} {flag}", flush=True)
        # preserve input order
        return [results[j.name] for j in self.jobs]

    def _settings_blob(self) -> dict:
        return dict(
            temperature=self.temperature,
            rmsd_threshold=self.rmsd_threshold,
            atom_matching_method=self.atom_matching_method,
            matching_methods=self.matching_methods,
            default_gen_settings=self.default_gen_settings,
        )

    # ------------------------------------------------------------------
    def _run_one(self, job: MoleculeJob) -> MoleculeReport:
        try:
            rep = run_single_job(job, **self._settings_blob())
            if self.progress:
                print(f"[batch] {job.name:20s} ok  "
                      f"recovery={rep.recovery_rate:.0%}  "
                      f"MAE={rep.energy_mae_kcalmol:.3f}", flush=True)
            return rep
        except Exception as exc:
            tb = traceback.format_exc(limit=2)
            err = f"{type(exc).__name__}: {exc}"
            if self.on_failure == "raise":
                raise
            if self.on_failure == "warn":
                print(f"[batch] {job.name:20s} FAIL: {err}", flush=True)
            return MoleculeReport(name=job.name, ok=False, error=err)


# ----------------------------------------------------------------------
def run_single_job(
    job: MoleculeJob,
    temperature: float = 298.15,
    rmsd_threshold: float = 1.0,
    atom_matching_method: str = "graph",
    matching_methods: Sequence[str] = ("best",),
    default_gen_settings: Optional[ConformerGenSettings] = None,
) -> MoleculeReport:
    """Run a single benchmark job; return a :class:`MoleculeReport`.

    Raises if anything goes wrong; callers (such as :class:`BatchComparator`)
    are responsible for converting exceptions into failed reports.
    """
    crest = job.parse_crest()
    rdkit = job.parse_or_generate_rdkit(default_settings=default_gen_settings)

    cmp = EnsembleComparator(
        crest=crest, rdkit=rdkit,
        temperature=temperature, rmsd_threshold=rmsd_threshold,
        atom_matching_method=atom_matching_method,
        matching_methods=tuple(matching_methods),
    )
    result = cmp.run()

    rmsds = result.primary_match.matched_rmsds()
    return MoleculeReport(
        name=job.name,
        ok=True,
        formula=crest.formula,
        n_atoms=crest.n_atoms,
        n_crest=len(crest),
        n_rdkit=len(rdkit),
        recovery_rate=result.recovery_rate(),
        matched_pairs=result.primary_match.n_matched,
        unmatched_crest=len(result.primary_match.unmatched_a),
        unmatched_rdkit=len(result.primary_match.unmatched_b),
        mean_matched_rmsd=float(np.mean(rmsds)) if rmsds.size else float("nan"),
        max_matched_rmsd =float(np.max(rmsds))  if rmsds.size else float("nan"),
        energy_mae_kcalmol =result.energy_stats.mae,
        energy_rmse_kcalmol=result.energy_stats.rmse,
        energy_max_kcalmol =result.energy_stats.max_error,
        pearson_r =result.energy_stats.pearson_r,
        spearman_r=result.energy_stats.spearman_r,
        top1_same=top_k_agreement(result, k=1),
        top3_same=top_k_agreement(result, k=3) if len(crest) >= 3 else None,
        population_recovered=population_recovery(result),
        population_kl=kl_divergence_matched(result),
        population_mae=population_mae(result),
        metadata=dict(job.metadata),
    )


def _run_one_pickleable(job: MoleculeJob, settings: dict) -> MoleculeReport:
    """Top-level helper so ProcessPoolExecutor can pickle it."""
    try:
        return run_single_job(job, **settings)
    except Exception as exc:
        return MoleculeReport(name=job.name, ok=False,
                              error=f"{type(exc).__name__}: {exc}")
