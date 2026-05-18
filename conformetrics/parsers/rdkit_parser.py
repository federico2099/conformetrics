"""Parser for RDKit conformational sampling output.

The user's pipeline writes a multi-frame XYZ together with a plain text
energies file (similar to the CREST convention).  As a bonus, this parser
also accepts SDF and pickled RDKit Mol objects, since these are the other
two idiomatic RDKit outputs (see Greg Landrum's "Working with conformers"
blog post for context).

Energy units are auto-detected (Hartree if very negative, kcal/mol if small
positive).  The default assumed unit for an explicit ``energies`` file is
kcal/mol (RDKit MMFF/UFF report kcal/mol natively).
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


class RDKitParser(BaseParser):
    """Parse RDKit conformer output into a :class:`ConformerEnsemble`.

    Three input modes are supported:

    1. **Multi-XYZ + energies file** (the default the user requested).
       Pass ``xyz=`` and optionally ``energies=``.
    2. **SDF file** with one molecule and many conformers.  Energies are
       read from the SDF property named by ``sdf_energy_property``
       (default: ``"energy"``).
    3. **Pickled RDKit Mol** (``.pkl``).  Same energy property convention.

    Parameters
    ----------
    xyz
        Path to a multi-frame XYZ file.
    energies
        Path to a plain-text file with one energy per line (optional, mode 1).
    sdf
        Path to an SDF file (mode 2).
    pickle
        Path to a pickled RDKit Mol (mode 3).
    energy_unit
        Unit of the values in ``energies`` / ``sdf`` / ``pickle``.  Default
        ``"kcal/mol"`` (RDKit force-field convention).  Use ``"auto"`` to
        let the parser guess (Hartree if very negative, otherwise kcal/mol).
    sdf_energy_property
        Name of the SDF data field holding the per-conformer energy.
    energies_column
        Column index in ``energies`` to read (0-based).  Useful if your file
        has more than one column (e.g. index, energy, RMSD ...).  By default
        the parser looks for a single-column file or takes column 1 if the
        first looks like an integer index.
    """

    source_name = "rdkit"

    def __init__(
        self,
        xyz: Optional[Union[str, Path]] = None,
        energies: Optional[Union[str, Path]] = None,
        sdf: Optional[Union[str, Path]] = None,
        pickle: Optional[Union[str, Path]] = None,
        energy_unit: Union[str, EnergyUnit] = "kcal/mol",
        sdf_energy_property: str = "energy",
        energies_column: Optional[int] = None,
    ):
        self.xyz = Path(xyz) if xyz else None
        self.energies = Path(energies) if energies else None
        self.sdf = Path(sdf) if sdf else None
        self.pickle = Path(pickle) if pickle else None
        self.energy_unit = energy_unit
        self.sdf_energy_property = sdf_energy_property
        self.energies_column = energies_column
        if not any([self.xyz, self.sdf, self.pickle]):
            raise ValueError("Provide one of xyz=, sdf= or pickle=.")

    # ------------------------------------------------------------------
    def parse(self) -> ConformerEnsemble:
        if self.sdf is not None:
            return self._parse_sdf()
        if self.pickle is not None:
            return self._parse_pickle()
        return self._parse_xyz()

    # ------------------------------------------------------------------
    def _parse_xyz(self) -> ConformerEnsemble:
        frames = list(read_multixyz(self.xyz))
        if not frames:
            raise ValueError(f"No frames found in {self.xyz}")

        # 1. comment-line energies (some pipelines put MMFF energy here)
        comment_energies = [_first_float_in(c) for _, _, c in frames]

        # 2. energies file
        file_energies: Optional[np.ndarray] = None
        if self.energies is not None:
            file_energies = _read_energies_file(self.energies, self.energies_column)
            if file_energies.size < len(frames):
                # pad with NaN
                pad = np.full(len(frames) - file_energies.size, np.nan)
                file_energies = np.concatenate([file_energies, pad])
            else:
                file_energies = file_energies[: len(frames)]

        chosen_unit = (
            EnergyUnit.parse(self.energy_unit)
            if str(self.energy_unit).lower() != "auto"
            else None
        )

        conformers: List[Conformer] = []
        for i, ((elements, coords, comment), e_comment) in enumerate(
            zip(frames, comment_energies)
        ):
            # priority: explicit file > comment line
            energy_value: Optional[float] = None
            if file_energies is not None and not np.isnan(file_energies[i]):
                energy_value = float(file_energies[i])
            elif e_comment is not None:
                energy_value = e_comment

            energy_h: Optional[float] = None
            if energy_value is not None:
                if chosen_unit is None:
                    # auto-detect on the *whole* energy series, not per value
                    pool = (
                        file_energies
                        if file_energies is not None
                        else np.array([e for e in comment_energies if e is not None])
                    )
                    src = (
                        EnergyUnit.HARTREE
                        if is_probably_hartree(pool)
                        else EnergyUnit.KCAL_MOL
                    )
                else:
                    src = chosen_unit
                energy_h = float(convert_energy(energy_value, src, EnergyUnit.HARTREE))

            props = {"rdkit_comment": comment}
            if e_comment is not None:
                props["raw_comment_energy"] = e_comment

            conformers.append(
                Conformer(
                    elements=elements,
                    coordinates=coords,
                    energy_hartree=energy_h,
                    properties=props,
                    label=f"rdkit_{i}",
                )
            )

        return ConformerEnsemble(conformers, source="rdkit", name="RDKit")

    # ------------------------------------------------------------------
    def _parse_sdf(self) -> ConformerEnsemble:
        try:
            from rdkit import Chem
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RDKit is required to parse SDF files. Install with `conda install -c conda-forge rdkit`."
            ) from exc

        suppl = Chem.SDMolSupplier(str(self.sdf), removeHs=False)
        mols = [m for m in suppl if m is not None]
        if not mols:
            raise ValueError(f"No molecules read from {self.sdf}")

        # If the SDF has one mol with N conformers, RDKit splits them across
        # N entries in the supplier.  Pull each as one conformer.
        chosen_unit = (
            EnergyUnit.parse(self.energy_unit)
            if str(self.energy_unit).lower() != "auto"
            else EnergyUnit.KCAL_MOL
        )

        conformers: List[Conformer] = []
        for i, mol in enumerate(mols):
            elements = [a.GetSymbol() for a in mol.GetAtoms()]
            conf = mol.GetConformer()
            coords = np.array(
                [(p.x, p.y, p.z) for p in (conf.GetAtomPosition(j) for j in range(mol.GetNumAtoms()))]
            )
            energy_h: Optional[float] = None
            if mol.HasProp(self.sdf_energy_property):
                val = float(mol.GetProp(self.sdf_energy_property))
                energy_h = float(convert_energy(val, chosen_unit, EnergyUnit.HARTREE))

            conformers.append(
                Conformer(
                    elements=elements,
                    coordinates=coords,
                    energy_hartree=energy_h,
                    properties={"rdkit_sdf_index": i},
                    label=f"rdkit_{i}",
                )
            )
        return ConformerEnsemble(conformers, source="rdkit", name="RDKit")

    # ------------------------------------------------------------------
    def _parse_pickle(self) -> ConformerEnsemble:
        import pickle as _pickle

        with self.pickle.open("rb") as fh:
            obj = _pickle.load(fh)
        try:
            from rdkit.Chem import Mol as _RDKitMol
        except ImportError as exc:  # pragma: no cover
            raise ImportError("RDKit is required for pickle input.") from exc

        if not isinstance(obj, _RDKitMol):
            raise TypeError(f"Pickled object is {type(obj).__name__}, not RDKit Mol.")

        chosen_unit = (
            EnergyUnit.parse(self.energy_unit)
            if str(self.energy_unit).lower() != "auto"
            else EnergyUnit.KCAL_MOL
        )

        elements = [a.GetSymbol() for a in obj.GetAtoms()]
        conformers: List[Conformer] = []
        for i in range(obj.GetNumConformers()):
            conf = obj.GetConformer(i)
            coords = np.array(
                [(p.x, p.y, p.z) for p in (conf.GetAtomPosition(j) for j in range(obj.GetNumAtoms()))]
            )
            energy_h: Optional[float] = None
            prop = self.sdf_energy_property
            if conf.HasProp(prop):
                val = float(conf.GetProp(prop))
                energy_h = float(convert_energy(val, chosen_unit, EnergyUnit.HARTREE))
            elif obj.HasProp(f"{prop}_{i}"):
                val = float(obj.GetProp(f"{prop}_{i}"))
                energy_h = float(convert_energy(val, chosen_unit, EnergyUnit.HARTREE))

            conformers.append(
                Conformer(
                    elements=elements,
                    coordinates=coords,
                    energy_hartree=energy_h,
                    properties={"rdkit_conf_id": i},
                    label=f"rdkit_{i}",
                )
            )
        return ConformerEnsemble(conformers, source="rdkit", name="RDKit")


# ----------------------------------------------------------------------
def _first_float_in(text: str):
    for tok in text.replace(",", " ").split():
        try:
            return float(tok)
        except ValueError:
            continue
    return None


def _read_energies_file(path: Path, column: Optional[int]) -> np.ndarray:
    """Read a one-column-per-conformer energies file.

    If ``column`` is given, that column is used.  Otherwise:
      * single-column file: take that column;
      * multi-column file with the first column being a 1-based integer
        index: take column 1 (kcal/mol style, like CREST).
    """
    rows: List[List[str]] = []
    with path.open("r") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(line.split())
    if not rows:
        return np.array([], dtype=float)

    width = max(len(r) for r in rows)
    if column is None:
        if width == 1:
            column = 0
        else:
            # try to detect index column
            try:
                _ = [int(r[0]) for r in rows]
                column = 1
            except ValueError:
                column = 0

    out: List[float] = []
    for r in rows:
        if column < len(r):
            try:
                out.append(float(r[column]))
                continue
            except ValueError:
                pass
        out.append(np.nan)
    return np.asarray(out, dtype=float)
