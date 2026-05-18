# conformetrics

Compare conformational ensembles produced by **RDKit** and **CREST**.

`conformetrics` answers three practical questions:

1. **How many conformers** does each method produce?
2. **Are the structures the same?** (handles different atom orderings via graph isomorphism)
3. **Are the relative stabilities consistent?** (Boltzmann populations, energy correlations)

It is designed to be used either as a Python API (in scripts / Jupyter notebooks)
or as a single CLI command.

## Quick install

```bash
pip install -e .
# optional, for notebook plots
pip install -e ".[notebook]"
```

## Quick CLI use

```bash
conformetrics \
    --crest-dir   path/to/crest_output \
    --rdkit-xyz   path/to/rdkit_conformers.xyz \
    --rdkit-energies path/to/rdkit_energies.txt \
    --temperature 298.15 \
    --report-html report.html \
    --report-json metrics.json
```

## Quick API use

```python
from conformetrics import CrestParser, RDKitParser, EnsembleComparator

crest  = CrestParser("path/to/crest_output").parse()
rdkit  = RDKitParser(xyz="rdkit_conformers.xyz",
                     energies="rdkit_energies.txt").parse()

cmp = EnsembleComparator(crest, rdkit, temperature=298.15)
result = cmp.run()
print(result.summary())
```

## Generating RDKit conformers in-process

Instead of providing a pre-computed RDKit ensemble, you can ask
`conformetrics` to generate one on the fly from a SMILES string or an XYZ
starting geometry. The same `ConformerEnsemble` flows through the rest of
the pipeline.

```python
from conformetrics import RDKitGenerator

rdkit = RDKitGenerator.from_smiles(
    "c1ccc2[nH]ccc2c1",
    n_conformers=200, force_field="MMFF94", prune_rmsd=0.5,
).generate()

# or
rdkit = RDKitGenerator.from_xyz("starting_geom.xyz", charge=0).generate()
```

From the CLI:

```bash
# standalone: just generate + save
conformetrics --generate-rdkit-from-smiles "c1ccc2[nH]ccc2c1" \
              --gen-n-conformers 200 --gen-force-field MMFF94 \
              --save-rdkit-xyz indole.xyz --save-rdkit-energies indole.dat

# or as the RDKit side of a full comparison against CREST
conformetrics --crest-dir crest_run/ \
              --generate-rdkit-from-smiles "c1ccc2[nH]ccc2c1" \
              --gen-n-conformers 200 \
              --report-html report.html
```

## Benchmark mode (N molecules at once)

For studies over many molecules, the `BatchComparator` runs the full
comparison per system and aggregates the per-molecule metrics (recovery
rate, Pearson/Spearman, top-1 conformer agreement, Boltzmann population
recovery, etc.) into population-level statistics, plots and an HTML
report.

```python
from conformetrics import MoleculeJob, BatchComparator

jobs = [
    MoleculeJob(name="indole",  crest_dir="bench/indole/crest_run",
                rdkit_smiles="c1ccc2[nH]ccc2c1"),
    MoleculeJob(name="phenol",  crest_dir="bench/phenol/crest_run",
                rdkit_xyz_file="bench/phenol/rdkit_conformers.xyz",
                rdkit_energies_file="bench/phenol/rdkit_energies.txt"),
    # ... 48 more entries ...
]

result = BatchComparator(jobs, temperature=298.15, n_workers=8).run()
print(result.summary())                       # cross-molecule stats
result.save_csv("benchmark.csv")              # one row per molecule
result.save_html("benchmark_report.html")     # plots + per-molecule table
```

See **DOCUMENTATION.md** for the full guide.
