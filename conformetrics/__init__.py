"""conformetrics: compare RDKit and CREST conformational ensembles."""

from conformetrics.core.conformer import Conformer
from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.core.units import EnergyUnit, convert_energy
from conformetrics.parsers.crest import CrestParser
from conformetrics.parsers.rdkit_parser import RDKitParser
from conformetrics.generators.rdkit_generator import RDKitGenerator, ConformerGenSettings
from conformetrics.matching.atom_matcher import AtomMatcher
from conformetrics.matching.ensemble_matcher import EnsembleMatcher
from conformetrics.metrics.structural import compute_rmsd, rmsd_matrix
from conformetrics.metrics.energetic import boltzmann_populations, energy_statistics
from conformetrics.comparator import EnsembleComparator, ComparisonResult
from conformetrics.batch import (
    MoleculeJob, MoleculeReport, BatchComparator, BatchResult, run_single_job,
)

__version__ = "0.1.0"

__all__ = [
    "Conformer",
    "ConformerEnsemble",
    "EnergyUnit",
    "convert_energy",
    "CrestParser",
    "RDKitParser",
    "RDKitGenerator",
    "ConformerGenSettings",
    "AtomMatcher",
    "EnsembleMatcher",
    "compute_rmsd",
    "rmsd_matrix",
    "boltzmann_populations",
    "energy_statistics",
    "EnsembleComparator",
    "ComparisonResult",
    "MoleculeJob",
    "MoleculeReport",
    "BatchComparator",
    "BatchResult",
    "run_single_job",
]
