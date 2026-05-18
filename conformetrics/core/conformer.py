"""Single-conformer container."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Conformer:
    """A single 3D conformer.

    Attributes
    ----------
    elements
        List of atomic symbols, length ``n_atoms``.
    coordinates
        Cartesian coordinates in Angstrom, shape ``(n_atoms, 3)``.
    energy_hartree
        Absolute electronic energy in Hartree (or ``None`` if unknown).
    properties
        Free-form dictionary for parser-specific metadata
        (e.g., relative energy in kcal/mol from CREST, MMFF energy, etc.).
    label
        Optional human-readable label such as ``"crest_conformer_3"``.
    """

    elements: List[str]
    coordinates: np.ndarray
    energy_hartree: Optional[float] = None
    properties: dict = field(default_factory=dict)
    label: Optional[str] = None

    def __post_init__(self):
        self.coordinates = np.asarray(self.coordinates, dtype=float)
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 3:
            raise ValueError(
                f"coordinates must have shape (n_atoms, 3); got {self.coordinates.shape}"
            )
        if len(self.elements) != self.coordinates.shape[0]:
            raise ValueError(
                f"elements length ({len(self.elements)}) does not match "
                f"coordinates rows ({self.coordinates.shape[0]})"
            )

    @property
    def n_atoms(self) -> int:
        return len(self.elements)

    @property
    def formula(self) -> str:
        """Hill-notation molecular formula."""
        from collections import Counter

        counts = Counter(self.elements)
        ordered = []
        if "C" in counts:
            ordered.append(("C", counts.pop("C")))
            if "H" in counts:
                ordered.append(("H", counts.pop("H")))
        for el in sorted(counts):
            ordered.append((el, counts[el]))
        return "".join(f"{el}{n if n > 1 else ''}" for el, n in ordered)

    def to_xyz(self, comment: str = "") -> str:
        """Return a standard xmol/xyz block."""
        lines = [str(self.n_atoms), comment]
        for el, (x, y, z) in zip(self.elements, self.coordinates):
            lines.append(f"{el:<3s} {x:18.10f} {y:18.10f} {z:18.10f}")
        return "\n".join(lines) + "\n"

    def copy(self) -> "Conformer":
        return Conformer(
            elements=list(self.elements),
            coordinates=self.coordinates.copy(),
            energy_hartree=self.energy_hartree,
            properties=dict(self.properties),
            label=self.label,
        )

    def __repr__(self) -> str:
        e = "?" if self.energy_hartree is None else f"{self.energy_hartree:.6f} Eh"
        return f"<Conformer {self.label or ''} {self.formula} E={e}>"
