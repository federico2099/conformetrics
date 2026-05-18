"""Abstract parser base class."""
from __future__ import annotations

from abc import ABC, abstractmethod

from conformetrics.core.ensemble import ConformerEnsemble


class BaseParser(ABC):
    """Abstract base class for all parsers.

    Subclasses must implement :meth:`parse` which returns a
    :class:`ConformerEnsemble`.
    """

    source_name: str = "unknown"

    @abstractmethod
    def parse(self) -> ConformerEnsemble:  # pragma: no cover - abstract
        ...
