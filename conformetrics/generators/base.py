"""Abstract base class for conformer generators."""
from __future__ import annotations

from abc import ABC, abstractmethod

from conformetrics.core.ensemble import ConformerEnsemble


class BaseGenerator(ABC):
    """Abstract base class for any conformer-generation backend.

    A generator turns an input (SMILES, XYZ, RDKit Mol, ...) into a
    :class:`ConformerEnsemble`.  Subclasses must implement :meth:`generate`.
    """

    source_name: str = "unknown"

    @abstractmethod
    def generate(self) -> ConformerEnsemble:  # pragma: no cover - abstract
        ...
