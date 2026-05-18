"""Basic smoke tests; run with `pytest` (does not require RDKit)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from conformetrics.core.conformer import Conformer
from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.core.units import EnergyUnit, convert_energy
from conformetrics.parsers.crest import CrestParser
from conformetrics.parsers.rdkit_parser import RDKitParser
from conformetrics.generators.rdkit_generator import RDKitGenerator, ConformerGenSettings
from conformetrics.batch import MoleculeJob, BatchComparator
from conformetrics.metrics.population import (
    top_k_agreement, population_recovery, kl_divergence_matched, population_mae,
)
from conformetrics.matching.atom_matcher import AtomMatcher, compute_kabsch_rmsd
from conformetrics.metrics.energetic import boltzmann_populations, energy_statistics
from conformetrics.comparator import EnsembleComparator


HERE = Path(__file__).parent
DATA = HERE.parent / "examples" / "data"


# ----------------------------------------------------------------------
def test_units_roundtrip():
    val = -37.577979
    e_kcal = convert_energy(val, "hartree", "kcal/mol")
    assert convert_energy(e_kcal, "kcal/mol", "hartree") == pytest.approx(val, rel=1e-12)


def test_unit_aliases():
    assert EnergyUnit.parse("Ha") is EnergyUnit.HARTREE
    assert EnergyUnit.parse("KCAL/MOL") is EnergyUnit.KCAL_MOL


# ----------------------------------------------------------------------
def test_conformer_validation():
    with pytest.raises(ValueError):
        Conformer(elements=["C", "H"], coordinates=np.zeros((3, 3)))


def test_ensemble_consistency():
    c1 = Conformer(["C", "H"], np.zeros((2, 3)), -1.0)
    c2 = Conformer(["C", "C"], np.zeros((2, 3)), -1.0)
    with pytest.raises(ValueError):
        ConformerEnsemble([c1, c2])


# ----------------------------------------------------------------------
def test_kabsch_identity():
    coords = np.random.RandomState(0).randn(10, 3)
    rmsd = compute_kabsch_rmsd(coords, coords + np.array([5.0, 0.0, 0.0]))
    assert rmsd == pytest.approx(0.0, abs=1e-10)


def test_boltzmann_sums_to_one():
    e = np.array([-37.5, -37.499, -37.498])  # in Hartree
    p = boltzmann_populations(e, 298.15, "hartree")
    assert p.sum() == pytest.approx(1.0)
    # lowest-energy conformer must be most populated
    assert np.argmax(p) == 0


def test_energy_statistics_perfect():
    e = np.array([-37.5, -37.499, -37.498])
    s = energy_statistics(e, e)
    assert s.mae == pytest.approx(0.0, abs=1e-10)
    assert s.pearson_r == pytest.approx(1.0)
    assert s.spearman_r == pytest.approx(1.0)


# ----------------------------------------------------------------------
def test_generator_settings_defaults():
    s = ConformerGenSettings()
    assert s.n_conformers == 50
    assert s.embed_method == "ETKDGv3"
    assert s.force_field == "MMFF94"
    assert s.prune_rmsd == 0.5


def test_generator_input_validation():
    # require exactly one input
    with pytest.raises(ValueError):
        RDKitGenerator()
    with pytest.raises(ValueError):
        RDKitGenerator(smiles="CCO", xyz="x.xyz")


def test_generator_unknown_embed_method():
    """Bogus embed method must be rejected.

    Acceptable failure modes:
      * RDKit installed -> ValueError "Unknown or unavailable embed_method"
      * RDKit absent    -> ImportError from the lazy import
    Either way, the call must not silently succeed.
    """
    g = RDKitGenerator(smiles="CCO",
                       settings=ConformerGenSettings(embed_method="FOO"))
    with pytest.raises((ValueError, ImportError)):
        g._build_embed_params()


# ----------------------------------------------------------------------
@pytest.mark.skipif(
    not (DATA / "crest_example" / "crest_conformers.xyz").exists(),
    reason="example data not present",
)
def test_crest_parser():
    ens = CrestParser(directory=DATA / "crest_example").parse()
    assert ens.n_conformers >= 1
    assert ens.formula == "C12H12N2"
    # CREST stores absolute Hartree in the XYZ comment
    assert ens.energies("hartree").min() < -1.0


# ----------------------------------------------------------------------
def test_moleculejob_input_validation():
    # missing CREST
    with pytest.raises(ValueError):
        MoleculeJob(name="x", rdkit_smiles="CCO")
    # multiple RDKit sources
    with pytest.raises(ValueError):
        MoleculeJob(name="x", crest_dir=".", rdkit_smiles="CCO",
                    rdkit_xyz_file="foo.xyz")


def test_batchcomparator_requires_unique_names():
    j1 = MoleculeJob(name="dup", crest_dir=".", rdkit_smiles="CCO")
    j2 = MoleculeJob(name="dup", crest_dir=".", rdkit_smiles="CCC")
    with pytest.raises(ValueError):
        BatchComparator([j1, j2])


@pytest.mark.skipif(
    not (DATA / "rdkit_example" / "rdkit_conformers.xyz").exists(),
    reason="example data not present",
)
def test_batch_run_with_failure():
    jobs = [
        MoleculeJob(name="ok",
                    crest_dir=DATA / "crest_example",
                    rdkit_xyz_file=DATA / "rdkit_example" / "rdkit_conformers.xyz",
                    rdkit_energies_file=DATA / "rdkit_example" / "rdkit_energies.txt"),
        MoleculeJob(name="broken",
                    crest_dir=DATA / "crest_example",
                    rdkit_xyz_file="does_not_exist.xyz"),
    ]
    result = BatchComparator(jobs, atom_matching_method="hungarian",
                              progress=False, on_failure="silent").run()
    assert result.n_ok == 1
    assert result.n_failed == 1
    agg = result.aggregate_statistics()
    assert agg["recovery_rate"]["mean"] == pytest.approx(1.0)
    assert agg["pearson_r"]["mean"] == pytest.approx(1.0, abs=0.01)
    assert agg["top1_same_fraction"] == pytest.approx(1.0)


@pytest.mark.skipif(
    not (DATA / "rdkit_example" / "rdkit_conformers.xyz").exists(),
    reason="rdkit example data not present",
)
def test_full_pipeline_with_hungarian():
    crest = CrestParser(directory=DATA / "crest_example").parse()
    rdkit = RDKitParser(
        xyz=DATA / "rdkit_example" / "rdkit_conformers.xyz",
        energies=DATA / "rdkit_example" / "rdkit_energies.txt",
    ).parse()
    cmp = EnsembleComparator(
        crest=crest,
        rdkit=rdkit,
        atom_matching_method="hungarian",
        matching_methods=("best",),
    )
    result = cmp.run()
    # the synthetic ensemble was built by perturbing CREST, so we expect a
    # near-perfect match
    assert result.recovery_rate() == pytest.approx(1.0)
    assert result.energy_stats.pearson_r == pytest.approx(1.0, abs=0.01)
    assert np.mean(result.primary_match.matched_rmsds()) < 0.1
