# Changelog

All notable changes to **conformetrics** are recorded in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-05-17

### Added
- Initial public release.
- Parsers: `CrestParser` (handles `crest_conformers.xyz`, `crest.energies`,
  `crest_rotamers.xyz`, `cre_members`) and `RDKitParser` (multi-XYZ, SDF,
  pickled `Mol`).
- Generators: `RDKitGenerator` with `from_smiles`, `from_xyz`, and
  `generate_and_save`; configurable via `ConformerGenSettings` (ETKDGv3,
  MMFF/UFF, RMSD pruning, energy window).
- Atom-correspondence solvers (`AtomMatcher`): graph isomorphism
  (default), per-element Hungarian with multi-start, InChI canonical
  reordering, USR/USRCAT descriptors.
- Ensemble matching (`EnsembleMatcher`): best, bipartite Hungarian,
  cluster-based.
- Metrics: Boltzmann populations, energy MAE/RMSE/Pearson/Spearman,
  top-k conformer agreement, Boltzmann population recovery + KL.
- `EnsembleComparator` / `ComparisonResult` facade.
- `BatchComparator` / `MoleculeJob` / `BatchResult` for multi-molecule
  benchmarks (sequential or parallel).
- Plots and self-contained HTML/JSON reports for both single-molecule and
  batch modes.
- Single-command CLI with parse, generate, compare, batch, plot and
  report flags.
- Pure-numpy linear-sum-assignment fallback (works without scipy).
- 15 unit tests (RDKit-free) covering core, parsers, generator,
  matchers, energetic and population metrics, and batch.
