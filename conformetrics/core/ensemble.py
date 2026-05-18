"""Container for a set of conformers of the same molecule."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Union

import numpy as np

from conformetrics.core.conformer import Conformer
from conformetrics.core.units import EnergyUnit, convert_energy


class ConformerEnsemble:
    """A collection of :class:`Conformer` objects for the **same molecule**.

    A ``ConformerEnsemble`` enforces that every conformer has the same number
    and type of atoms.  Atom *order* is not required to match between two
    different ensembles - this is what the ``matching`` subpackage handles.
    """

    def __init__(
        self,
        conformers: Sequence[Conformer],
        source: Optional[str] = None,
        name: Optional[str] = None,
    ):
        if not conformers:
            raise ValueError("Cannot create an empty ConformerEnsemble.")
        self._conformers: List[Conformer] = list(conformers)
        self.source = source        # e.g. "crest", "rdkit"
        self.name = name            # free-form, for reports

        # validate consistency: same atoms, same formula
        ref = self._conformers[0]
        for i, c in enumerate(self._conformers[1:], start=1):
            if c.n_atoms != ref.n_atoms:
                raise ValueError(
                    f"Conformer {i} has {c.n_atoms} atoms, expected {ref.n_atoms}."
                )
        # Element multisets must agree (order may differ).
        from collections import Counter

        ref_counts = Counter(ref.elements)
        for i, c in enumerate(self._conformers[1:], start=1):
            if Counter(c.elements) != ref_counts:
                raise ValueError(
                    f"Conformer {i} element composition differs from conformer 0."
                )

    # ------------------------------------------------------------------
    # container protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._conformers)

    def __iter__(self) -> Iterator[Conformer]:
        return iter(self._conformers)

    def __getitem__(self, idx) -> Union[Conformer, "ConformerEnsemble"]:
        if isinstance(idx, slice):
            return ConformerEnsemble(self._conformers[idx], source=self.source, name=self.name)
        return self._conformers[idx]

    def append(self, conformer: Conformer) -> None:
        if conformer.n_atoms != self._conformers[0].n_atoms:
            raise ValueError("Atom count mismatch.")
        self._conformers.append(conformer)

    # ------------------------------------------------------------------
    # convenience accessors
    # ------------------------------------------------------------------
    @property
    def n_conformers(self) -> int:
        return len(self._conformers)

    @property
    def n_atoms(self) -> int:
        return self._conformers[0].n_atoms

    @property
    def elements(self) -> List[str]:
        """Element list of the *first* conformer."""
        return list(self._conformers[0].elements)

    @property
    def formula(self) -> str:
        return self._conformers[0].formula

    def coordinates(self) -> np.ndarray:
        """Stack of coordinates, shape ``(n_conformers, n_atoms, 3)``."""
        return np.stack([c.coordinates for c in self._conformers])

    def energies(self, unit: Union[str, EnergyUnit] = "hartree") -> np.ndarray:
        """Return absolute energies as a numpy array in the requested unit.

        Conformers without an energy contribute ``NaN``.
        """
        unit = EnergyUnit.parse(unit)
        vals = np.array(
            [np.nan if c.energy_hartree is None else c.energy_hartree
             for c in self._conformers],
            dtype=float,
        )
        return convert_energy(vals, EnergyUnit.HARTREE, unit)

    def relative_energies(
        self,
        unit: Union[str, EnergyUnit] = "kcal/mol",
        reference: str = "min",
    ) -> np.ndarray:
        """Energies relative to the lowest (or first) conformer.

        Parameters
        ----------
        unit
            Output energy unit.
        reference
            ``"min"`` (default): subtract the minimum energy.
            ``"first"``: subtract the energy of the first conformer.
        """
        e = self.energies(unit)
        if np.all(np.isnan(e)):
            return e
        if reference == "min":
            return e - np.nanmin(e)
        elif reference == "first":
            return e - e[0]
        else:
            raise ValueError(f"Unknown reference: {reference!r}")

    def sorted_by_energy(self) -> "ConformerEnsemble":
        """Return a new ensemble sorted ascending by energy."""
        order = np.argsort(self.energies("hartree"))
        return ConformerEnsemble(
            [self._conformers[i] for i in order],
            source=self.source,
            name=self.name,
        )

    # ------------------------------------------------------------------
    # I/O
    # ------------------------------------------------------------------
    def to_xyz(self, path: Union[str, Path]) -> None:
        """Write a multi-frame XYZ file."""
        path = Path(path)
        with path.open("w") as fh:
            for i, c in enumerate(self._conformers):
                comment = c.label or f"conformer_{i}"
                if c.energy_hartree is not None:
                    comment = f"{comment} E_h={c.energy_hartree:.10f}"
                fh.write(c.to_xyz(comment=comment))

    def __repr__(self) -> str:
        src = f" source={self.source!r}" if self.source else ""
        return f"<ConformerEnsemble n={self.n_conformers} {self.formula}{src}>"
