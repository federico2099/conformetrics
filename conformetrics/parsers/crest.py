"""Parser for CREST conformational sampling output.

CREST writes several files to its working directory.  The ones we care about:

* ``crest_conformers.xyz``  - the final ensemble of unique conformers,
  one frame per conformer.  Comment line is the absolute energy in Hartree.
* ``crest_rotamers.xyz``    - the (larger) ensemble including rotamers.
* ``crest_best.xyz``        - the lowest-energy conformer.
* ``crest.energies``        - two columns: index (1-based) and the relative
  energy of each conformer in kcal/mol.
* ``cre_members``           - tells how many rotamers belong to each conformer.

You can either pass a directory containing these files (recommended) or pass
the individual files explicitly.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from conformetrics.core.conformer import Conformer
from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.core.units import EnergyUnit, convert_energy, is_probably_hartree
from conformetrics.parsers.base import BaseParser
from conformetrics.parsers.xyz import read_multixyz


class CrestParser(BaseParser):
    """Parse CREST output files into a :class:`ConformerEnsemble`.

    Parameters
    ----------
    directory
        Path to the CREST run directory.  If given, the parser will look for
        the standard filenames (``crest_conformers.xyz``, ``crest.energies``,
        ``cre_members``).
    conformers_xyz
        Explicit path to the ``crest_conformers.xyz`` file.  Overrides
        ``directory`` if given.
    energies_file
        Explicit path to the ``crest.energies`` file.  Optional - if absent,
        energies are read from the XYZ comment lines.
    use_rotamers
        If ``True`` and ``crest_rotamers.xyz`` exists, parse that instead of
        ``crest_conformers.xyz``.
    """

    source_name = "crest"

    def __init__(
        self,
        directory: Optional[Union[str, Path]] = None,
        conformers_xyz: Optional[Union[str, Path]] = None,
        energies_file: Optional[Union[str, Path]] = None,
        use_rotamers: bool = False,
        members_file: Optional[Union[str, Path]] = None,
    ):
        self.directory = Path(directory) if directory else None
        self.conformers_xyz = Path(conformers_xyz) if conformers_xyz else None
        self.energies_file = Path(energies_file) if energies_file else None
        self.members_file = Path(members_file) if members_file else None
        self.use_rotamers = use_rotamers
        self._resolve_paths()

    def _resolve_paths(self) -> None:
        if self.conformers_xyz is None:
            if self.directory is None:
                raise ValueError(
                    "Either `directory` or `conformers_xyz` must be provided."
                )
            name = "crest_rotamers.xyz" if self.use_rotamers else "crest_conformers.xyz"
            cand = self.directory / name
            if not cand.exists():
                # fall back to the alternative
                alt = self.directory / (
                    "crest_conformers.xyz" if self.use_rotamers else "crest_rotamers.xyz"
                )
                if alt.exists():
                    cand = alt
                else:
                    raise FileNotFoundError(
                        f"Neither {name} nor its alternative was found in {self.directory}"
                    )
            self.conformers_xyz = cand

        if self.energies_file is None and self.directory is not None:
            cand = self.directory / "crest.energies"
            if cand.exists():
                self.energies_file = cand

        if self.members_file is None and self.directory is not None:
            cand = self.directory / "cre_members"
            if cand.exists():
                self.members_file = cand

    # ------------------------------------------------------------------
    # parse
    # ------------------------------------------------------------------
    def parse(self) -> ConformerEnsemble:
        # 1. read structures + comment lines
        frames = list(read_multixyz(self.conformers_xyz))
        if not frames:
            raise ValueError(f"No frames found in {self.conformers_xyz}")

        # 2. extract energies from comments (these are absolute, in Hartree)
        comment_energies: List[Optional[float]] = []
        for _, _, comment in frames:
            comment_energies.append(_first_float_in(comment))

        # 3. if an energies file is present, read its (relative) energies too
        rel_kcal: Optional[np.ndarray] = None
        if self.energies_file is not None:
            rel_kcal = _read_crest_energies(self.energies_file)
            # CREST sometimes writes more energy lines than conformers
            # (because it logs intermediate steps).  Trust the XYZ frame count
            # and take the first n_frames lines.
            if rel_kcal.size >= len(frames):
                rel_kcal = rel_kcal[: len(frames)]
            else:
                rel_kcal = None  # mismatch: ignore

        # 4. read rotamer multiplicities if available
        members: Optional[List[int]] = None
        if self.members_file is not None:
            members = _read_cre_members(self.members_file, n_conformers=len(frames))

        # 5. assemble Conformer objects
        conformers: List[Conformer] = []
        # Detect whether comment energies are absolute Hartrees
        comment_vals = [e for e in comment_energies if e is not None]
        treat_as_hartree = is_probably_hartree(comment_vals) if comment_vals else False

        for i, ((elements, coords, comment), e_comment) in enumerate(
            zip(frames, comment_energies)
        ):
            energy_h: Optional[float] = None
            if e_comment is not None and treat_as_hartree:
                energy_h = e_comment
            elif e_comment is not None:
                # comment had a number, but it doesn't look like Hartree.
                # We'll keep it as a property and try to fill energy_h from
                # the relative energies later.
                pass

            props = {"crest_comment": comment}
            if e_comment is not None and not treat_as_hartree:
                props["raw_comment_energy"] = e_comment
            if rel_kcal is not None and i < len(rel_kcal):
                props["rel_energy_kcalmol"] = float(rel_kcal[i])
            if members is not None and i < len(members):
                props["n_rotamers"] = int(members[i])

            conformers.append(
                Conformer(
                    elements=elements,
                    coordinates=coords,
                    energy_hartree=energy_h,
                    properties=props,
                    label=f"crest_{i}",
                )
            )

        # 6. if we don't yet have absolute energies but we *do* have
        #    relative energies in kcal/mol, anchor them at 0 (lowest = 0 Eh).
        #    This lets downstream Boltzmann math work even from a relative file.
        if all(c.energy_hartree is None for c in conformers) and rel_kcal is not None:
            for c, rel in zip(conformers, rel_kcal):
                c.energy_hartree = float(
                    convert_energy(rel, EnergyUnit.KCAL_MOL, EnergyUnit.HARTREE)
                )

        return ConformerEnsemble(conformers, source="crest", name="CREST")


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------
def _first_float_in(text: str) -> Optional[float]:
    """Return the first parseable float in ``text``, or ``None``."""
    for tok in text.replace(",", " ").split():
        try:
            return float(tok)
        except ValueError:
            continue
    return None


def _read_crest_energies(path: Path) -> np.ndarray:
    """Read ``crest.energies``: first column is index, second is dE in kcal/mol."""
    out = []
    with path.open("r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                out.append(float(parts[1]))
            except ValueError:
                continue
    return np.asarray(out, dtype=float)


def _read_cre_members(path: Path, n_conformers: int) -> List[int]:
    """Read ``cre_members`` (number of rotamers per conformer).

    Format::

        <total n conformers>
        <n_rot for conformer 1> <first rotamer index> <last rotamer index>
        ...
    """
    out: List[int] = []
    with path.open("r") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    for line in lines[1:]:  # skip header
        parts = line.split()
        try:
            out.append(int(parts[0]))
        except (ValueError, IndexError):
            continue
    if not out:
        return [1] * n_conformers
    return out
