"""Conformer-generation backends.

Currently this subpackage ships one generator, :class:`RDKitGenerator`,
which uses RDKit's ETKDG distance geometry embedding followed by force-field
optimisation.  The class accepts SMILES, an XYZ file, or an RDKit ``Mol``
object as input and returns a :class:`~conformetrics.ConformerEnsemble`
indistinguishable from one produced by parsing an existing RDKit output.

A future backend could be added the same way (e.g. an OpenBabel-driven
generator); subclass :class:`BaseGenerator`.
"""

from conformetrics.generators.base import BaseGenerator
from conformetrics.generators.rdkit_generator import RDKitGenerator, ConformerGenSettings

__all__ = ["BaseGenerator", "RDKitGenerator", "ConformerGenSettings"]
