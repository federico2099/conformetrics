"""Energy unit definitions and conversion helpers.

Internally, all energies are stored in **Hartree** (atomic units), the unit in
which most quantum-chemistry codes (including the xTB engine that powers CREST)
report total electronic energies.  Conversion to user-facing units (kcal/mol,
kJ/mol, eV) is done at report time.
"""
from __future__ import annotations

from enum import Enum
from typing import Iterable, Union

import numpy as np

# Conversion factors *from* Hartree *to* the named unit.
# Source: CODATA 2018 / NIST.
_HARTREE_TO = {
    "hartree":  1.0,
    "kcal/mol": 627.5094740631,
    "kj/mol":  2625.4996394799,
    "ev":         27.211386245988,
    "cm-1":   219474.6313632,
    "k":      315775.02480407,    # E/k_B in Kelvin (rare but useful)
}


class EnergyUnit(str, Enum):
    """Supported energy units.  Stored canonically in Hartree."""

    HARTREE = "hartree"
    KCAL_MOL = "kcal/mol"
    KJ_MOL = "kj/mol"
    EV = "ev"
    CM_INV = "cm-1"
    KELVIN = "k"

    @classmethod
    def parse(cls, raw: Union[str, "EnergyUnit"]) -> "EnergyUnit":
        if isinstance(raw, cls):
            return raw
        key = str(raw).strip().lower().replace(" ", "")
        # tolerant aliases
        aliases = {
            "ha": cls.HARTREE,
            "hartree": cls.HARTREE,
            "au": cls.HARTREE,
            "kcal/mol": cls.KCAL_MOL,
            "kcalmol": cls.KCAL_MOL,
            "kcal": cls.KCAL_MOL,
            "kj/mol": cls.KJ_MOL,
            "kjmol": cls.KJ_MOL,
            "kj": cls.KJ_MOL,
            "ev": cls.EV,
            "cm-1": cls.CM_INV,
            "cm^-1": cls.CM_INV,
            "wavenumber": cls.CM_INV,
            "k": cls.KELVIN,
            "kelvin": cls.KELVIN,
        }
        if key not in aliases:
            raise ValueError(f"Unknown energy unit: {raw!r}")
        return aliases[key]


def convert_energy(value, src: Union[str, EnergyUnit], dst: Union[str, EnergyUnit]):
    """Convert ``value`` from ``src`` to ``dst``.

    ``value`` can be a scalar, list, tuple or numpy array.  Returns the same
    container type (numpy array if the input was list/tuple/array).
    """
    src = EnergyUnit.parse(src)
    dst = EnergyUnit.parse(dst)
    if src is dst:
        return value
    factor = _HARTREE_TO[dst.value] / _HARTREE_TO[src.value]
    if np.isscalar(value):
        return float(value) * factor
    return np.asarray(value, dtype=float) * factor


def is_probably_hartree(values: Iterable[float]) -> bool:
    """Heuristic: are these values absolute energies in Hartree?

    A list of Hartree total energies for the same molecule will be very
    negative (< -1 typically) and tightly clustered.  Relative energies in
    kcal/mol live in [0, ~30].  Used by parsers to auto-detect units.
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return False
    # Hartree total energies are large negative numbers, kcal/mol relative
    # energies are small positive numbers near zero.
    if arr.min() < -1.0:
        return True
    if arr.max() < 50.0 and arr.min() >= 0.0:
        return False
    return False
