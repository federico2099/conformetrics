# conformetrics — full documentation

`conformetrics` is a small Python toolkit for **comparing the conformational
ensembles produced by RDKit and CREST** for the same molecule. It was built
to support workflows that compute absorption spectra of complex molecules via
the Nuclear Ensemble Approach, where the relative weights of the different
conformers (Boltzmann populations) and their structures are both inputs.

The library is fully object-oriented and can be used either as a Python API
(scripts / Jupyter notebooks) or as a single-entrypoint command-line tool.

The package answers three practical questions:

1. **Coverage.** Did RDKit recover the same set of unique conformers that
   CREST found, and how many of CREST's conformers does it miss?
2. **Structure.** When two conformers from the two methods correspond to the
   same minimum, are their 3D structures the same? This is non-trivial because
   the two codes will almost always emit different *atom orderings*; naive RMSD
   on the raw coordinate arrays would be meaningless.
3. **Energetics.** Do the two methods agree on the relative stability of
   conformers, and therefore on the Boltzmann weights that drive any
   downstream spectral averaging?

---

## Table of contents

1. [Installation](#1-installation)
2. [Quick start](#2-quick-start)
3. [Architecture](#3-architecture)
4. [The data model: `Conformer` and `ConformerEnsemble`](#4-the-data-model)
5. [Parsers](#5-parsers)
6. [Conformer generators (RDKit pipeline)](#6-conformer-generators)
7. [Atom-correspondence solvers (`AtomMatcher`)](#7-atom-correspondence-solvers)
8. [Ensemble matching strategies (`EnsembleMatcher`)](#8-ensemble-matching-strategies)
9. [Energetic metrics](#9-energetic-metrics)
10. [The high-level `EnsembleComparator`](#10-the-high-level-ensemblecomparator)
11. [Visualisations](#11-visualisations)
12. [Reports (HTML, JSON)](#12-reports-html-json)
13. [Command-line interface](#13-command-line-interface)
14. [Theory notes](#14-theory-notes)
15. [Batch comparison across many molecules (benchmarking)](#15-batch-comparison-across-many-molecules)
16. [Worked example with the supplied CREST data](#16-worked-example-with-the-supplied-crest-data)
17. [Extending `conformetrics`](#17-extending-conformetrics)
18. [Caveats & known limitations](#18-caveats--known-limitations)

---

## 1. Installation

```bash
# from the repository root
pip install -e .

# optional extras
pip install -e ".[notebook]"   # adds jupyter, py3Dmol
pip install -e ".[dev]"        # adds pytest, ruff
```

Required runtime dependencies:

| Package      | Used for                                                               |
|--------------|------------------------------------------------------------------------|
| `numpy`      | All numerics                                                           |
| `matplotlib` | Plots and HTML report                                                  |
| `pandas`     | Optional, used in some helpers                                         |
| `scipy`      | Hungarian assignment (a pure-numpy fallback ships with the package)    |
| `networkx`   | Graph isomorphism backend (optional fallback to RDKit's own matcher)   |
| `rdkit`      | Required for: the recommended `graph` atom matcher, SDF parsing, and the `RDKitGenerator` (SMILES/XYZ → ensemble) |

If `rdkit` is not available, you can still use the `hungarian`
atom-matching method, which is coordinate-only.

## 2. Quick start

### CLI

```bash
conformetrics \
    --crest-dir   path/to/crest_run \
    --rdkit-xyz   rdkit_conformers.xyz \
    --rdkit-energies rdkit_energies.txt \
    --temperature 298.15 \
    --rmsd-threshold 1.0 \
    --report-html report.html \
    --report-json metrics.json \
    --plots-dir plots/
```

### API

```python
from conformetrics import CrestParser, RDKitParser, EnsembleComparator

crest = CrestParser(directory="crest_run/").parse()
rdkit = RDKitParser(
    xyz="rdkit_conformers.xyz",
    energies="rdkit_energies.txt",
).parse()

cmp = EnsembleComparator(crest, rdkit, temperature=298.15)
result = cmp.run()
print(result.summary())
```

## 3. Architecture

```
conformetrics/
├── core/             # Conformer, ConformerEnsemble, units
├── parsers/          # CrestParser, RDKitParser, multi-XYZ helpers
├── generators/       # RDKitGenerator (SMILES/XYZ -> ConformerEnsemble)
├── matching/         # AtomMatcher, EnsembleMatcher, pure-numpy LAP fallback
├── metrics/          # RMSD, Boltzmann populations, statistics
├── visualization/    # matplotlib plots
├── reporting/        # HTML / JSON report generation
├── comparator.py     # high-level EnsembleComparator + ComparisonResult
├── batch.py          # BatchComparator / MoleculeJob / MoleculeReport / BatchResult
└── cli.py            # `conformetrics` console-script entrypoint
```

The design is strongly **layered**:

```
   parsers     ─┐
   generators  ─┼─►  ConformerEnsemble  ─►  EnsembleComparator  ─►  ComparisonResult
   parsers     ─┘                                  │
                                                   ▼
                          AtomMatcher  ─►  EnsembleMatcher  ─►  metrics
                                                                 │
                                                                 ▼
                                                   visualization, reporting, CLI
```

Each layer depends only on those above it; the parsers know nothing about
matching, the matchers know nothing about reporting, and so on. This makes
adding a new parser, a new matching algorithm, or a new plot a one-file
change.

## 4. The data model

### `conformetrics.core.Conformer`

A single 3D snapshot. Lightweight dataclass, holds:

* `elements: list[str]` — atomic symbols
* `coordinates: np.ndarray` — Cartesian Angstroms, shape `(n, 3)`
* `energy_hartree: float | None` — absolute energy in Hartree
* `properties: dict` — free-form metadata (raw comments, kcal/mol values, etc.)
* `label: str | None`

Convenience properties: `n_atoms`, `formula` (Hill notation), `to_xyz()`.

### `conformetrics.core.ConformerEnsemble`

A list of `Conformer` objects for the *same molecule*. The constructor checks
that every conformer has the same atom count and the same element multiset.
**Atom order is *not* required to match between two ensembles** — that is the
job of `AtomMatcher`.

Useful methods:

| method                                       | purpose                                                           |
|----------------------------------------------|-------------------------------------------------------------------|
| `.coordinates()`                             | stacked array, shape `(n_conformers, n_atoms, 3)`                 |
| `.energies(unit='hartree')`                  | absolute energies, in any supported unit                          |
| `.relative_energies(unit='kcal/mol')`        | relative to the lowest                                            |
| `.sorted_by_energy()`                        | new ensemble in ascending-energy order                            |
| `.to_xyz(path)`                              | write a multi-frame XYZ                                           |

### Energy units

Internally all energies live in **Hartree**; conversion is done at I/O time.
Supported units (case-insensitive, with aliases): `hartree`, `kcal/mol`,
`kj/mol`, `ev`, `cm-1`, `k`. The relevant constants come from CODATA 2018.

## 5. Parsers

Every parser is a subclass of `BaseParser` with a single `.parse() ->
ConformerEnsemble` method.

### `CrestParser`

Reads from a CREST run directory or from individual files:

```python
from conformetrics import CrestParser

# easiest: hand it the directory
crest = CrestParser(directory="crest_run/").parse()

# or be explicit
crest = CrestParser(
    conformers_xyz="crest_conformers.xyz",
    energies_file="crest.energies",
    members_file="cre_members",
).parse()

# or use the rotamer ensemble instead
crest = CrestParser(directory="crest_run/", use_rotamers=True).parse()
```

What it understands:

* `crest_conformers.xyz` (or `crest_rotamers.xyz`) — multi-frame XYZ; the
  comment line carries the absolute energy in Hartree.
* `crest.energies` — two columns: `index` (1-based) and `dE` (kcal/mol).
* `cre_members` — number of rotamers per unique conformer; stored on
  `Conformer.properties['n_rotamers']`.

If only `crest.energies` is available (no absolute Hartree comment), the
parser falls back to using the relative kcal/mol values, with the lowest
conformer pinned at 0 Hartree. Boltzmann math is unaffected because only
energy *differences* matter.

### `RDKitParser`

Reads either:

1. multi-XYZ + plain text energies file (default mode);
2. a multi-conformer SDF (`sdf=`);
3. a pickled RDKit `Mol` object (`pickle=`).

```python
from conformetrics import RDKitParser

rdkit = RDKitParser(
    xyz="rdkit_conformers.xyz",
    energies="rdkit_energies.txt",
    energy_unit="kcal/mol",         # default; use 'auto' to detect
).parse()

# alternative: SDF
rdkit = RDKitParser(
    sdf="conformers.sdf",
    sdf_energy_property="MMFF_energy",
).parse()
```

The `energies` file is parsed flexibly: it accepts a single-column file or a
multi-column file, in which case the parser auto-picks column 1 if column 0
looks like an integer index (CREST style) — override with `energies_column=`.

The `'auto'` energy-unit option uses the same heuristic as CREST: if the
values look like absolute Hartrees (very negative, tightly clustered) they
are treated as Hartree; otherwise as kcal/mol.

## 6. Conformer generators

In addition to **parsing** existing RDKit output, `conformetrics` can also
**generate** an RDKit conformer ensemble in-process from a SMILES string,
an XYZ geometry, an MDL Mol/SDF block, or an existing `rdkit.Chem.Mol`.

The pipeline is the canonical one described in Greg Landrum's RDKit blog:

1. Build an RDKit `Mol` from the input (perceiving bonds from coordinates
   if XYZ is given, via `rdkit.Chem.rdDetermineBonds.DetermineBonds`).
2. Add explicit hydrogens (`Chem.AddHs`).
3. Embed `n_conformers` 3D conformers using a distance-geometry method
   (default `ETKDGv3`).
4. Optimise each embedded conformer with a force field (default MMFF94),
   capturing the converged energy.
5. Sort by energy, then prune the ensemble: remove any conformer that is
   closer than `prune_rmsd` Å to a *lower-energy* conformer; optionally
   discard everything above `energy_window` kcal/mol from the minimum.

The output is a `ConformerEnsemble` indistinguishable from one produced by
`RDKitParser`, so the rest of `conformetrics` (matching, statistics,
plotting, reporting) is reused unchanged.

### Python API

```python
from conformetrics import RDKitGenerator, ConformerGenSettings

# from SMILES
gen   = RDKitGenerator.from_smiles(
    "c1ccc2[nH]ccc2c1",          # 1H-indole
    n_conformers=200, force_field="MMFF94",
    prune_rmsd=0.5, energy_window=10.0, random_seed=42,
)
rdkit_ens = gen.generate()
print(rdkit_ens, "lowest E:", rdkit_ens.energies("kcal/mol").min(), "kcal/mol")

# from XYZ (bonds perceived from coordinates)
gen = RDKitGenerator.from_xyz("starting_geom.xyz", charge=0, n_conformers=100)
rdkit_ens = gen.generate()

# from an existing RDKit Mol
from rdkit import Chem
mol = Chem.MolFromSmiles("CCO")
gen = RDKitGenerator(mol=mol, settings=ConformerGenSettings(n_conformers=20))
rdkit_ens = gen.generate()

# generate and save to disk in one go (multi-XYZ + energies file)
gen.generate_and_save(
    xyz_path="rdkit_conformers.xyz",
    energies_path="rdkit_energies.txt",
    energy_unit="kcal/mol",
)
```

### `ConformerGenSettings`

| field            | default     | description                                                                   |
|------------------|-------------|-------------------------------------------------------------------------------|
| `n_conformers`   | 50          | conformers to embed before pruning                                            |
| `embed_method`   | `"ETKDGv3"` | one of `ETKDGv3`/`ETKDGv2`/`ETKDG`/`KDG`/`ETDG`                               |
| `random_seed`    | 42          | RNG seed (use -1 to randomise)                                                |
| `force_field`    | `"MMFF94"`  | `"MMFF94"`/`"MMFF94s"`/`"UFF"`/`None`                                         |
| `max_iterations` | 500         | FF optimisation iteration cap                                                 |
| `prune_rmsd`     | 0.5 Å       | heavy-atom RMSD threshold for ensemble pruning                                |
| `energy_window`  | `None`      | kcal/mol cap above the lowest-energy conformer                                |
| `add_hs`         | `True`      | add explicit hydrogens (required for SMILES)                                  |
| `num_threads`    | 1           | threads for embedding/optimisation                                            |

The `from_smiles(...)` and `from_xyz(...)` classmethods accept any of these
settings as keyword arguments for convenience.

### CLI

The same workflow is available via the single `conformetrics` command,
either standalone (just embed and dump) or as part of a comparison.

```bash
# Standalone: generate 100 conformers from SMILES, save to disk
conformetrics \
    --generate-rdkit-from-smiles "c1ccc2[nH]ccc2c1" \
    --gen-n-conformers 100 \
    --gen-force-field MMFF94 \
    --gen-prune-rmsd 0.5 \
    --save-rdkit-xyz indole_rdkit.xyz \
    --save-rdkit-energies indole_rdkit.dat \
    --print-summary

# As the RDKit side of a full CREST-vs-RDKit comparison
conformetrics \
    --crest-dir crest_run/ \
    --generate-rdkit-from-smiles "c1ccc2[nH]ccc2c1" \
    --gen-n-conformers 200 --gen-energy-window 10.0 \
    --report-html report.html

# Generate from an XYZ starting geometry instead
conformetrics \
    --crest-dir crest_run/ \
    --generate-rdkit-from-xyz geom.xyz --gen-charge 0 \
    --gen-force-field UFF \
    --report-html report.html
```

All `--gen-*` flags map directly onto fields of `ConformerGenSettings`.

### Why the generator and the parser produce equivalent ensembles

Both code paths funnel into the same `ConformerEnsemble` data type. The
generator records the same per-conformer metadata (`force_field`,
`ff_energy_kcalmol`, `rdkit_conf_id`) on `Conformer.properties`. This means
you can flip between *"I parsed the RDKit job a colleague ran for me"* and
*"I just generated it here in this notebook"* without changing a single
line of analysis code.

## 7. Atom-correspondence solvers

`AtomMatcher` implements four strategies:

| `method`     | description                                                                             | requires      |
|--------------|-----------------------------------------------------------------------------------------|---------------|
| `"graph"`    | Molecular-graph isomorphism via RDKit `GetSubstructMatches` (default, recommended)      | `rdkit`       |
| `"hungarian"`| Iterative Kabsch + per-element Hungarian assignment with multi-start initialisation     | `numpy` (+ `scipy` for speed) |
| `"inchi"`    | Canonical InChI atom ordering, then RMSD                                                | `rdkit`       |
| `"usr"`      | Order-independent USR shape descriptor (returns dissimilarity, not RMSD)                | `rdkit`       |
| `"usrcat"`   | USRCAT — pharmacophore-aware shape descriptor                                           | `rdkit`       |

The default, `graph`, is the most chemically robust. It perceives bonds from
the 3D coordinates, finds *all* graph isomorphisms (i.e. enumerates symmetry
permutations), Kabsch-aligns each one, and keeps the lowest RMSD. This is
exactly the right way to handle methyl groups, t-butyl groups, symmetric
rings, and so on.

The `hungarian` method is a pure-coordinate fallback. It iterates between

* element-wise Hungarian assignment on the inter-atom distance matrix,
* Kabsch superposition with the current permutation,

starting from the identity rotation and from each of the seven axis-flip
rotations. The lowest-RMSD of the eight runs is returned. This is robust for
small/medium organic molecules and does not require RDKit, but it is not
symmetry-aware (a methyl rotation can give a slightly higher RMSD than the
graph method).

The `usr` / `usrcat` methods do not compute a permutation — they return a
shape-similarity score `1 - sim` in the `rmsd` field for compatibility.

```python
from conformetrics import AtomMatcher

m = AtomMatcher(method="graph").match(crest[0], rdkit[0])
print(m.rmsd, m.permutation)   # rmsd in Å, permutation maps ref->target
```

## 8. Ensemble matching strategies

Once we know how to compute a single pairwise RMSD, we still need to decide
*which* RDKit conformer corresponds to *which* CREST conformer. The three
implemented strategies are:

| `method`     | behaviour                                                                                                |
|--------------|----------------------------------------------------------------------------------------------------------|
| `"best"`     | (Default.) For every CREST conformer, the closest RDKit conformer; one RDKit conformer can be claimed by several CREST conformers. Anything above `rmsd_threshold` is reported unmatched. |
| `"hungarian"`| Bipartite optimal assignment between the two ensembles, minimising the *total* RMSD; one-to-one. Surplus conformers are unmatched. |
| `"cluster"`  | Cluster each ensemble independently by single-linkage hierarchical clustering at `rmsd_threshold`; pair clusters by the closest cross-cluster RMSD. |

```python
from conformetrics import EnsembleMatcher

em = EnsembleMatcher(method="best", rmsd_threshold=1.0)
match = em.match(crest, rdkit)            # returns EnsembleMatch
print(match.pairs)                         # [(crest_i, rdkit_j, rmsd), ...]
print(match.unmatched_a, match.unmatched_b)
```

`EnsembleMatch` exposes `.pairs`, `.unmatched_a`, `.unmatched_b`, the full
`.rmsd_matrix`, plus `.matched_rmsds()` for quick stats.

## 9. Energetic metrics

### Boltzmann populations

`boltzmann_populations(energies, temperature=298.15, unit='hartree')` returns
the normalised Boltzmann weights:

\[
p_i = \frac{\exp(-\Delta E_i / k_B T)}{\sum_j \exp(-\Delta E_j / k_B T)}
\]

where \(\Delta E_i\) is the energy of conformer *i* relative to the lowest.
NaN energies are propagated as NaNs.

### `EnergyStatistics`

`energy_statistics(reference, target, unit='kcal/mol')` returns a dataclass
with: `n`, `mae`, `rmse`, `max_error`, `mean_signed_error`, `pearson_r`,
`spearman_r`. Energies are first expressed *relative to the minimum of each
series*, so the metrics are invariant to constant shifts (one method might
output absolute electronic energies, the other zero-pointed force-field
energies).

## 10. The high-level `EnsembleComparator`

```python
EnsembleComparator(
    crest, rdkit,
    temperature=298.15,
    rmsd_threshold=1.0,
    matching_methods=("best", "hungarian", "cluster"),
    atom_matching_method="graph",
)
```

Calling `.run()` returns a `ComparisonResult` containing:

* the two parsed `ConformerEnsemble` objects;
* the full RMSD matrix (computed *once* and reused by every matching strategy);
* a `dict` of `EnsembleMatch` objects, one per requested method;
* an `EnergyStatistics` for the matched pairs of the primary (`best`) strategy;
* the Boltzmann populations of both ensembles;
* `result.summary()` — printable text summary;
* `result.to_dict()` / `result.save_json(path)` — serialisable form.

## 11. Visualisations

The `visualization.plots` module exposes one function per chart type, plus
`plot_all(result, out_dir)` which renders all four PNGs to a folder.

| function                            | what it shows                                                                |
|-------------------------------------|------------------------------------------------------------------------------|
| `plot_energy_ladder(result)`        | side-by-side energy levels, kcal/mol, for both ensembles                     |
| `plot_population_bars(result)`      | Boltzmann population bar charts                                               |
| `plot_rmsd_heatmap(result)`         | colour-coded `(CREST, RDKit)` RMSD matrix with matched pairs marked          |
| `plot_cumulative_population(result)`| cumulative Boltzmann weight vs number of conformers (95 % line shown)        |

Each function returns a `(fig, ax)` tuple so you can customise axis labels or
colours before saving.

## 12. Reports (HTML, JSON)

```python
from conformetrics.reporting.report import build_html_report, build_json_report

build_html_report(result, "report.html")   # plots embedded as base64 PNGs
build_json_report(result, "metrics.json")  # raw numbers, easy to grep/script
```

The HTML report is **single-file and self-contained** — no sidecar PNGs, no
external CSS. Open it directly or share over email.

The JSON report contains every number the comparator computed: relative
energies, Boltzmann populations, full RMSD matrix, matched pairs from each
strategy, and the energy-statistics summary.

## 13. Command-line interface

`conformetrics` is a single command with many flags (no subcommands).

```text
usage: conformetrics [-h]
                     [--crest-dir DIR] [--crest-xyz XYZ] [--crest-energies F]
                     [--crest-rotamers]
                     [--rdkit-xyz XYZ] [--rdkit-energies F]
                     [--rdkit-sdf SDF] [--rdkit-pickle PKL]
                     [--rdkit-energy-unit UNIT] [--rdkit-sdf-prop PROP]
                     [--generate-rdkit-from-smiles SMILES]
                     [--generate-rdkit-from-xyz XYZ]
                     [--gen-charge N] [--gen-n-conformers N]
                     [--gen-embed-method {ETKDGv3,ETKDGv2,ETKDG,KDG,ETDG}]
                     [--gen-force-field {MMFF94,MMFF94s,UFF,none}]
                     [--gen-max-iter N] [--gen-prune-rmsd A]
                     [--gen-energy-window KCAL] [--gen-seed N] [--gen-threads N]
                     [--save-rdkit-xyz F] [--save-rdkit-energies F]
                     [--temperature T] [--rmsd-threshold A]
                     [--atom-matcher {graph,hungarian,inchi,usr,usrcat}]
                     [--matching {best,hungarian,cluster}]
                     [--report-html F] [--report-json F] [--plots-dir D]
                     [--print-summary] [--progress]
```

Common recipes:

```bash
# minimal run; prints a text summary
conformetrics --crest-dir crest_run/ \
              --rdkit-xyz rdkit.xyz --rdkit-energies rdkit.dat \
              --print-summary

# full report bundle
conformetrics --crest-dir crest_run/ \
              --rdkit-xyz rdkit.xyz --rdkit-energies rdkit.dat \
              --report-html report.html \
              --report-json metrics.json \
              --plots-dir plots/

# only the bipartite (Hungarian) matching, at 200 K
conformetrics --crest-dir crest_run/ --rdkit-xyz rdkit.xyz \
              --rdkit-energies rdkit.dat \
              --matching hungarian --temperature 200

# RDKit input is an SDF instead of multi-XYZ
conformetrics --crest-dir crest_run/ --rdkit-sdf conformers.sdf \
              --rdkit-sdf-prop MMFF_energy

# Compare CREST against an RDKit ensemble that we generate in-process
conformetrics --crest-dir crest_run/ \
              --generate-rdkit-from-smiles "c1ccc2[nH]ccc2c1" \
              --gen-n-conformers 200 --gen-energy-window 10.0 \
              --report-html report.html
```

## 14. Theory notes

### Boltzmann population

For a canonical ensemble at temperature \(T\) the population of conformer
\(i\) is

\[
p_i = \frac{e^{-\beta E_i}}{Z}, \qquad
\beta = \frac{1}{k_B T}, \qquad
Z = \sum_j e^{-\beta E_j}.
\]

Only energy *differences* matter, so we work with \(E_i - E_{\min}\). The
relevant constant in atomic units is \(k_B = 3.166811563 \times 10^{-6}\)
Hartree/K.

### Atom correspondence and RMSD

Given two coordinate matrices \(R, T \in \mathbb{R}^{N \times 3}\), the
optimally aligned RMSD is

\[
\mathrm{RMSD}(R, T) = \min_{\mathbf{t}, \mathbf{R}} \sqrt{\frac{1}{N} \sum_i \| R_i - (\mathbf{R} T_i + \mathbf{t}) \|^2}.
\]

Kabsch (1976) gives the closed-form solution for \(\mathbf{R}\) once the
two clouds are centred. But this assumes the *atom correspondence* is fixed.
When the atoms are permuted between the two structures, we need to also
solve for the permutation \(\sigma\):

\[
\mathrm{RMSD}^*(R, T) = \min_{\sigma} \mathrm{RMSD}(R, T_\sigma).
\]

For a molecular graph with non-trivial automorphism group (e.g., methyls,
benzene), \(\sigma\) ranges over the automorphisms of the graph; this is what
the `graph` matcher enumerates. For pure coordinate matching, \(\sigma\) is a
general per-element permutation, which the `hungarian` matcher solves with
the linear sum assignment.

### Statistics on relative energies

The `EnergyStatistics` dataclass first centres each energy series at its own
minimum, then reports MAE, RMSE, max error, signed bias, plus Pearson and
Spearman correlations. Spearman is computed from the average ranks
(`scipy.stats.rankdata(method='average')` equivalent), which gracefully
handles ties.

### ETKDG embedding and MMFF optimisation (`RDKitGenerator`)

`ETKDG` (Experimental Torsion + Knowledge Distance Geometry) generates 3D
coordinates by sampling distance matrices that satisfy a set of geometric
bounds — bond lengths, bond angles, planarity of aromatic rings, plus
torsion-angle preferences learnt from the Cambridge Structural Database.
`ETKDGv3` (Riniker & Landrum, JCIM 2015 and updates) is the current
recommended variant.

The embedded conformers are then minimised with a force field. The default
**MMFF94** (Merck Molecular Force Field, Halgren 1996) is parameterised for
small organic molecules and reports an energy in kcal/mol per conformer. We
convert that to Hartree at storage time so it lives in the same numerical
space as the absolute electronic energies returned by xTB/CREST. Note that
RDKit force-field energies are *not* directly comparable in absolute terms
to xTB total energies — only *relative* energies (and hence Boltzmann
populations) are meaningful in the comparison.

The post-FF pruning step uses the same Kabsch-aligned heavy-atom RMSD as
the rest of the package. It removes redundant conformers that converged to
the same minimum from different initial embeddings — without this step you
typically see 2–3× more "conformers" than truly distinct minima.

### USR and USRCAT

The two shape descriptors compute moments of pairwise atomic distances from
four reference points (centroid + three extremes). They are by construction
permutation-invariant, so they side-step the atom-correspondence problem
entirely — at the cost of being less geometrically precise. The score is in
\([0, 1]\); we return \(1 - \text{score}\) in the `rmsd` field for a uniform
"smaller is better" convention.

## 15. Batch comparison across many molecules

For a benchmark study you typically want to run the single-molecule
comparison on **N** different systems and then aggregate the per-system
metrics into population-level statistics: "how often does RDKit recover
CREST's lowest-energy conformer?", "what's the distribution of energy
correlations across the test set?", and so on.

The `conformetrics.batch` module provides this directly. It exposes:

* `MoleculeJob` — describes one molecule (CREST inputs + how to obtain the
  RDKit ensemble: parse existing files, generate from a SMILES, or
  generate from a starting XYZ).
* `BatchComparator` — runs every job (sequentially or in parallel) and
  returns a `BatchResult`.
* `MoleculeReport` — per-molecule structured record with every metric.
* `BatchResult` — aggregated container with `.summary()`, `.to_dataframe()`,
  `.save_csv()`, `.save_json()`, `.save_html()`, and four plotting helpers.

### Building the manifest

```python
from conformetrics import MoleculeJob, BatchComparator, ConformerGenSettings

jobs = [
    # mix of input modes per molecule:
    MoleculeJob(
        name="indole",
        crest_dir="bench/indole/crest_run",
        rdkit_smiles="c1ccc2[nH]ccc2c1",
        metadata={"class": "aromatic-heterocycle"},
    ),
    MoleculeJob(
        name="aniline",
        crest_dir="bench/aniline/crest_run",
        rdkit_xyz_starting="bench/aniline/geom.xyz",   # generate from starting XYZ
        rdkit_charge=0,
        metadata={"class": "aromatic-amine"},
    ),
    MoleculeJob(
        name="phenol",
        crest_dir="bench/phenol/crest_run",
        rdkit_xyz_file="bench/phenol/rdkit_conformers.xyz",  # use existing files
        rdkit_energies_file="bench/phenol/rdkit_energies.txt",
    ),
    # ... 47 more entries ...
]
```

### Running the batch

```python
result = BatchComparator(
    jobs,
    temperature=298.15,
    rmsd_threshold=1.0,
    atom_matching_method="graph",
    matching_methods=("best",),                  # keep it light per molecule
    default_gen_settings=ConformerGenSettings(   # used by SMILES/XYZ jobs
        n_conformers=200, force_field="MMFF94",
        prune_rmsd=0.5, energy_window=10.0,
    ),
    n_workers=8,         # 1 = sequential, >1 = ProcessPoolExecutor
    on_failure="warn",   # 'warn' | 'raise' | 'silent'
    progress=True,
).run()

print(result.summary())
```

A typical text summary for a 50-molecule run looks like:

```
=== conformetrics batch summary ===
  molecules        : 50 (47 ok, 3 failed)
  temperature      : 298.15 K
  rmsd threshold   : 1.0 A

  Recovery rate    : mean=0.873 median=0.929 std=0.142 [0.500, 1.000]
  Mean matched RMSD/A  : mean=0.234 median=0.218 std=0.078 [0.093, 0.443]
  Energy MAE  /kcal/mol: mean=0.872 median=0.681 std=0.604 [0.094, 2.812]
  Pearson r        : mean=0.871 median=0.912 std=0.158 [0.317, 0.999]
  Spearman r       : mean=0.846 median=0.880 std=0.171 [0.250, 1.000]

  Boltzmann recovery (sum of CREST weight) : mean=0.984 median=0.999 std=0.044
  Top-1 conformer agreement fraction       : 78.7%
  Top-3 conformer agreement fraction       : 91.5%
```

### Per-molecule rows: the `MoleculeReport`

Each successful run produces a `MoleculeReport` with:

| field                 | meaning                                                                     |
|-----------------------|-----------------------------------------------------------------------------|
| `name`, `formula`     | molecule identifier and Hill formula                                        |
| `n_crest`, `n_rdkit`  | ensemble sizes from each method                                             |
| `recovery_rate`       | fraction of CREST conformers with an RDKit partner ≤ `rmsd_threshold`        |
| `matched_pairs`       | absolute number of matches                                                  |
| `mean_matched_rmsd`   | mean RMSD across matched pairs (Å)                                          |
| `energy_mae_kcalmol`  | MAE on relative energies of matched pairs                                   |
| `pearson_r`, `spearman_r` | correlation of matched-pair relative energies                            |
| `top1_same`           | did both methods identify the same lowest-energy conformer?                 |
| `top3_same`           | same question for the top-3 conformers (`None` if fewer than 3 in CREST)    |
| `population_recovered`| fraction of CREST Boltzmann weight that matched conformers carry             |
| `population_kl`       | KL(p_crest \|\| p_rdkit) on matched-pair populations                        |
| `population_mae`      | MAE on matched-pair Boltzmann populations                                   |
| `metadata`            | the `metadata` dict you attached to the job                                 |
| `ok`, `error`         | False / traceback if the molecule failed                                    |

Failed molecules are kept in the result with `ok=False` and an `error`
field; they don't crash the batch. Use `result.failures()` to inspect.

### Exporting & aggregating

```python
# pandas DataFrame, one row per molecule
df = result.to_dataframe()
# slice and dice
print(df.query("recovery_rate < 0.8")[["name", "n_crest", "energy_mae_kcalmol"]])

# CSV / JSON dumps
result.save_csv("benchmark.csv")
result.save_json("benchmark.json")

# Aggregated stats dict: each metric has n / mean / median / std / min / max / IQR / p25 / p75
agg = result.aggregate_statistics()
print(agg["energy_mae_kcalmol"])
# -> {'n': 47, 'mean': 0.872, 'median': 0.681, 'std': 0.604, ...}
```

### Distribution plots and HTML report

```python
result.plot_recovery_histogram()        # per-molecule recovery rate
result.plot_correlation_box()           # Pearson + Spearman box plot
result.plot_mae_histogram()             # per-molecule energy MAE
result.plot_n_conformers_scatter()      # n_CREST vs n_RDKit scatter
result.plot_all("batch_plots/")         # all four to disk

result.save_html("benchmark_report.html")   # self-contained HTML with all
                                            # plots embedded + per-molecule table
```

### Parallelism

Set `n_workers > 1` to run multiple molecules in parallel via
`concurrent.futures.ProcessPoolExecutor`. Each molecule is independent, so
this is embarrassingly parallel. For a 50-molecule benchmark on an 8-core
machine, expect roughly an 8× speed-up after Python startup overhead.

### Failure handling

`on_failure` controls what happens when a single molecule blows up:

* `"warn"` (default) — prints `[batch] <name> FAIL: <error>`, continues.
* `"raise"` — re-raises the first exception, stopping the batch.
* `"silent"` — records the failure but prints nothing.

Failures are always retained in `BatchResult.reports` so you can iterate
over them: `for r in result.failures(): print(r.name, r.error)`.

## 16. Worked example with the supplied CREST data

The repository ships with the CREST output you uploaded
(`examples/data/crest_example/`) plus a synthetic RDKit ensemble built by
permuting and slightly perturbing the CREST atoms
(`examples/data/rdkit_example/`). The example notebook
`examples/example_notebook.ipynb` walks through the end-to-end workflow.

A one-shot CLI invocation:

```bash
conformetrics \
    --crest-dir examples/data/crest_example \
    --rdkit-xyz examples/data/rdkit_example/rdkit_conformers.xyz \
    --rdkit-energies examples/data/rdkit_example/rdkit_energies.txt \
    --atom-matcher hungarian \
    --report-html examples/example_report.html \
    --report-json examples/example_report.json \
    --plots-dir examples/plots \
    --print-summary
```

Expected output:

```
=== conformetrics comparison summary ===
  CREST ensemble : 2 conformers
  RDKit ensemble : 2 conformers
  Temperature    : 298.15 K
  RMSD threshold : 1.0 A

  matching strategy : best
    matched pairs   : 2
    unmatched CREST : 0
    unmatched RDKit : 0
    mean matched RMSD : 0.029 A
    max  matched RMSD : 0.034 A
    recovery rate     : 100.0%

  energy comparison (matched pairs, kcal/mol):
    n      : 2
    MAE    : 0.031
    RMSE   : 0.043
    max    : 0.061
    Pearson  r : +1.000
    Spearman r : +1.000
```

i.e. the toolkit recovers the synthetic permutation and confirms a
perfect-correlation energy match (the noise we added is reflected in the
sub-tenth-kcal/mol MAE).

## 17. Extending `conformetrics`

### Adding a new parser

1. Subclass `conformetrics.parsers.BaseParser`.
2. Implement `.parse() -> ConformerEnsemble`.
3. Re-export from `conformetrics/parsers/__init__.py` if you want it
   importable as `from conformetrics import MyParser`.

```python
from conformetrics.parsers.base import BaseParser
from conformetrics.core import ConformerEnsemble, Conformer

class OrcaParser(BaseParser):
    source_name = "orca"
    def __init__(self, log_path):
        self.log_path = log_path
    def parse(self) -> ConformerEnsemble:
        ...  # do your work, return ConformerEnsemble([...], source="orca")
```

### Adding a new generator backend

1. Subclass `conformetrics.generators.BaseGenerator`.
2. Implement `.generate() -> ConformerEnsemble`.
3. Re-export from `conformetrics/generators/__init__.py`.

```python
from conformetrics.generators.base import BaseGenerator
from conformetrics.core import ConformerEnsemble, Conformer

class OpenBabelGenerator(BaseGenerator):
    source_name = "openbabel"
    def __init__(self, smiles, n_conformers=50):
        self.smiles = smiles
        self.n_conformers = n_conformers
    def generate(self) -> ConformerEnsemble:
        ...  # use openbabel, return a ConformerEnsemble
```

### Adding a new atom-matching method

Add a private `_match_xxx` to `AtomMatcher` and route to it from
`AtomMatcher.match`. Update `AtomMatcher.METHODS` and the CLI `--atom-matcher`
choices.

### Adding a new ensemble-matching strategy

Add a private `_match_xxx` to `EnsembleMatcher` and route to it from
`EnsembleMatcher.match`. The strategy receives the precomputed cross-RMSD
matrix and must return an `EnsembleMatch`.

### Adding a new metric

Add it to `conformetrics/metrics/`. If it should appear in the report,
update `EnsembleComparator.run` (or the report template) to compute it.

## 18. Caveats & known limitations

* **Same molecule only.** `ConformerEnsemble` enforces identical element
  multisets across conformers, and `EnsembleComparator` enforces the same
  across the two ensembles. Tautomers and protomers must be compared
  separately.
* **Bond perception is heuristic.** The `graph` atom matcher relies on
  RDKit perceiving bonds from 3D coordinates; pathological geometries may
  produce different graphs and force a fallback to `hungarian`.
* **Symmetric groups.** The `hungarian` matcher does not enumerate
  automorphisms; for highly symmetric molecules prefer `graph`.
* **Energy provenance.** RDKit force-field energies are not directly
  comparable in absolute value to xTB total energies. The library always
  works with *relative* energies, but you should still check that the unit
  was correctly auto-detected (use `--rdkit-energy-unit` to override).
* **Performance.** The full RMSD matrix is \(O(N_a \times N_b)\). For
  ensembles with thousands of conformers, consider running with `--matching
  cluster` and a coarser threshold first.
* **Pure-numpy LAP fallback.** The bundled fallback is \(O(n^3)\) and slow
  for matrices larger than a few hundred. Install `scipy` for serious use.
