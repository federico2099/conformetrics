"""Generic multi-frame XYZ reader/writer.

The xyz format is loosely defined; this reader accepts the standard variant
where each frame is::

    <n_atoms>
    <comment line, may contain energy info>
    <atom_symbol> <x> <y> <z>
    ...

The comment line may contain anything; the reader returns it verbatim along
with each frame so that callers (e.g. the CrestParser) can extract energies.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Tuple, Union

import numpy as np


def read_multixyz(
    path: Union[str, Path]
) -> Iterator[Tuple[List[str], np.ndarray, str]]:
    """Yield ``(elements, coords, comment)`` for every frame in ``path``.

    ``coords`` is ``(n_atoms, 3)`` numpy array, ``elements`` is a list of
    capitalised element symbols.  Comment is the raw second line (no newline).
    """
    path = Path(path)
    with path.open("r") as fh:
        lineno = 0
        while True:
            header = fh.readline()
            if not header:
                break
            lineno += 1
            header = header.strip()
            if not header:
                # tolerate blank lines between frames
                continue
            try:
                n_atoms = int(header.split()[0])
            except (ValueError, IndexError) as exc:
                raise ValueError(
                    f"{path}: expected atom count on line {lineno}, got {header!r}"
                ) from exc

            comment = fh.readline().rstrip("\n")
            lineno += 1

            elements: List[str] = []
            coords = np.empty((n_atoms, 3), dtype=float)
            for i in range(n_atoms):
                parts = fh.readline().split()
                lineno += 1
                if len(parts) < 4:
                    raise ValueError(
                        f"{path}: malformed atom line {lineno}: too few columns"
                    )
                elements.append(_normalize_element(parts[0]))
                coords[i] = (float(parts[1]), float(parts[2]), float(parts[3]))

            yield elements, coords, comment


def write_multixyz(
    path: Union[str, Path],
    frames: Iterator[Tuple[List[str], np.ndarray, str]],
) -> None:
    """Write ``frames`` (as yielded by :func:`read_multixyz`) to ``path``."""
    path = Path(path)
    with path.open("w") as fh:
        for elements, coords, comment in frames:
            fh.write(f"{len(elements)}\n{comment}\n")
            for el, (x, y, z) in zip(elements, coords):
                fh.write(f"{el:<3s} {x:18.10f} {y:18.10f} {z:18.10f}\n")


_ATOMIC_NUMBERS = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8,
    "F": 9, "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15,
    "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20, "Br": 35, "I": 53,
}


def _normalize_element(symbol: str) -> str:
    """Normalise an element symbol to standard capitalisation."""
    s = symbol.strip()
    if s.isdigit():
        # numeric: look up by atomic number
        z = int(s)
        for name, num in _ATOMIC_NUMBERS.items():
            if num == z:
                return name
        raise ValueError(f"Unknown atomic number {z}")
    return s[0].upper() + s[1:].lower() if len(s) > 1 else s.upper()
