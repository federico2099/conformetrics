"""RDKit-based conformational sampling.

The :class:`RDKitGenerator` performs the canonical RDKit conformer pipeline:

1. **Build a molecule.**  From a SMILES, an XYZ file (bonds perceived from
   3D), or an existing :class:`rdkit.Chem.Mol`.
2. **Add explicit hydrogens** (so the geometry is meaningful).
3. **Embed multiple 3D conformers** with a distance-geometry method.
   Default: ``ETKDGv3`` (Riniker & Landrum), which combines distance bounds
   with experimental torsion preferences.
4. **Force-field optimise** each conformer (MMFF94, MMFF94s, or UFF).
   Keeps the converged energy as the conformer energy.
5. **RMSD-prune** the resulting ensemble: discard any conformer that is
   closer than ``prune_rmsd`` to a lower-energy conformer (heavy atoms,
   Kabsch + best graph match).

The output is a :class:`ConformerEnsemble` that flows into the rest of the
package - the comparator does not care whether the RDKit side came from
parsing existing files or from a fresh in-process embedding.

References
----------
* S. Riniker, G. A. Landrum, *J. Chem. Inf. Model.* **2015**, 55, 2562-2574
  (ETKDG).
* T. A. Halgren, *J. Comput. Chem.* **1996**, 17, 490-519 (MMFF94).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

from conformetrics.core.conformer import Conformer
from conformetrics.core.ensemble import ConformerEnsemble
from conformetrics.core.units import EnergyUnit, convert_energy
from conformetrics.generators.base import BaseGenerator
from conformetrics.parsers.xyz import read_multixyz


@dataclass
class ConformerGenSettings:
    """All the knobs of the RDKit pipeline in one place.

    Attributes
    ----------
    n_conformers
        Number of conformers to embed (before pruning).  Default 50.
    embed_method
        One of ``"ETKDGv3"`` (default), ``"ETKDGv2"``, ``"ETKDG"``, ``"KDG"``,
        ``"ETDG"``.  ETKDGv3 is the current best practice.
    random_seed
        RNG seed passed to the embedder.  Use ``-1`` to randomise; ``42`` is
        the project default for reproducibility.
    force_field
        ``"MMFF94"`` (default), ``"MMFF94s"``, ``"UFF"``, or ``None`` to skip
        force-field optimisation entirely.
    max_iterations
        FF optimisation iteration cap.  Default 500.
    prune_rmsd
        Heavy-atom RMSD threshold (Angstrom).  After optimisation, conformers
        within this RMSD of a *lower-energy* conformer are discarded.
        Default 0.5.
    energy_window
        Optional kcal/mol cap above the lowest-energy conformer; conformers
        above are discarded.  Default ``None`` (no cap).
    add_hs
        Whether to add explicit hydrogens before embedding (default ``True``).
        Required for SMILES; harmless for XYZ.
    num_threads
        Threads to pass to ``EmbedMultipleConfs`` (default 1).
    """

    n_conformers: int = 50
    embed_method: str = "ETKDGv3"
    random_seed: int = 42
    force_field: Optional[str] = "MMFF94"
    max_iterations: int = 500
    prune_rmsd: float = 0.5
    energy_window: Optional[float] = None
    add_hs: bool = True
    num_threads: int = 1


# ----------------------------------------------------------------------
class RDKitGenerator(BaseGenerator):
    """Generate a conformer ensemble in-process using RDKit.

    Parameters
    ----------
    smiles
        SMILES string of the molecule.  Mutually exclusive with ``xyz``,
        ``mol_block`` and ``mol``.
    xyz
        Path to an XYZ file holding *one* frame; bonds are perceived from
        the 3D coordinates using ``rdkit.Chem.rdDetermineBonds``.
    mol_block
        Mol/SDF block as a string (alternative input).
    mol
        Pre-built RDKit ``Mol`` object.
    charge
        Net charge of the molecule (used when perceiving bonds from XYZ).
        Default 0.
    settings
        :class:`ConformerGenSettings` controlling the algorithm.  Defaults
        are used if not provided.
    """

    source_name = "rdkit-generated"

    def __init__(
        self,
        smiles: Optional[str] = None,
        xyz: Optional[Union[str, Path]] = None,
        mol_block: Optional[str] = None,
        mol=None,
        charge: int = 0,
        settings: Optional[ConformerGenSettings] = None,
    ):
        provided = [x for x in (smiles, xyz, mol_block, mol) if x is not None]
        if len(provided) != 1:
            raise ValueError(
                "Provide exactly one of: smiles=, xyz=, mol_block=, mol=."
            )
        self.smiles = smiles
        self.xyz = Path(xyz) if xyz else None
        self.mol_block = mol_block
        self.mol = mol
        self.charge = int(charge)
        self.settings = settings or ConformerGenSettings()

    # ------------------------------------------------------------------
    # alternative constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_smiles(cls, smiles: str, **kwargs) -> "RDKitGenerator":
        """Shortcut: ``RDKitGenerator.from_smiles("c1ccccc1")``."""
        settings_kwargs = {k: v for k, v in kwargs.items()
                           if k in ConformerGenSettings.__dataclass_fields__}
        other = {k: v for k, v in kwargs.items() if k not in settings_kwargs}
        return cls(smiles=smiles, settings=ConformerGenSettings(**settings_kwargs),
                   **other)

    @classmethod
    def from_xyz(cls, path: Union[str, Path], charge: int = 0,
                 **kwargs) -> "RDKitGenerator":
        """Shortcut for XYZ input."""
        settings_kwargs = {k: v for k, v in kwargs.items()
                           if k in ConformerGenSettings.__dataclass_fields__}
        other = {k: v for k, v in kwargs.items() if k not in settings_kwargs}
        return cls(xyz=path, charge=charge,
                   settings=ConformerGenSettings(**settings_kwargs), **other)

    # ------------------------------------------------------------------
    # main entry point
    # ------------------------------------------------------------------
    def generate(self) -> ConformerEnsemble:
        """Run the full pipeline; return a :class:`ConformerEnsemble`."""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "RDKit is required for RDKitGenerator. "
                "Install with `conda install -c conda-forge rdkit`."
            ) from exc

        mol = self._build_mol()
        if self.settings.add_hs:
            mol = Chem.AddHs(mol, addCoords=mol.GetNumConformers() > 0)

        # ---- 1. embed multiple conformers --------------------------------
        params = self._build_embed_params()
        conf_ids = list(AllChem.EmbedMultipleConfs(
            mol,
            numConfs=self.settings.n_conformers,
            params=params,
        ))
        if not conf_ids:
            raise RuntimeError(
                "RDKit failed to embed any conformer (consider larger "
                "n_conformers, a different embed_method, or randomSeed=-1)."
            )

        # ---- 2. force-field optimise -------------------------------------
        ff = self.settings.force_field
        energies_kcalmol: List[Optional[float]] = []
        if ff is None:
            energies_kcalmol = [None] * len(conf_ids)
        elif ff.lower().startswith("mmff"):
            variant = "MMFF94s" if ff.lower() == "mmff94s" else "MMFF94"
            results = AllChem.MMFFOptimizeMoleculeConfs(
                mol, maxIters=self.settings.max_iterations, mmffVariant=variant,
                numThreads=self.settings.num_threads,
            )
            for status, energy in results:
                energies_kcalmol.append(float(energy) if status == 0 else None)
        elif ff.lower() == "uff":
            results = AllChem.UFFOptimizeMoleculeConfs(
                mol, maxIters=self.settings.max_iterations,
                numThreads=self.settings.num_threads,
            )
            for status, energy in results:
                energies_kcalmol.append(float(energy) if status == 0 else None)
        else:
            raise ValueError(
                f"Unknown force field {ff!r}; expected MMFF94, MMFF94s, UFF, or None."
            )

        # ---- 3. build (energy, conformer_id) pairs, sort, prune ----------
        elements = [a.GetSymbol() for a in mol.GetAtoms()]
        conformers: List[Conformer] = []
        for cid, e_kcal in zip(conf_ids, energies_kcalmol):
            conf = mol.GetConformer(cid)
            coords = np.array(
                [(p.x, p.y, p.z) for p in (conf.GetAtomPosition(j)
                                            for j in range(mol.GetNumAtoms()))]
            )
            energy_h = (None if e_kcal is None
                        else float(convert_energy(e_kcal,
                                                   EnergyUnit.KCAL_MOL,
                                                   EnergyUnit.HARTREE)))
            conformers.append(
                Conformer(
                    elements=list(elements),
                    coordinates=coords,
                    energy_hartree=energy_h,
                    properties={
                        "rdkit_conf_id": cid,
                        "force_field": ff or "none",
                        "ff_energy_kcalmol": e_kcal,
                    },
                    label=f"rdkit_gen_{cid}",
                )
            )

        # sort by energy (NaNs go last)
        def _key(c: Conformer):
            return (c.energy_hartree if c.energy_hartree is not None else float("inf"))
        conformers.sort(key=_key)

        # ---- 4. RMSD-based pruning --------------------------------------
        kept: List[Conformer] = []
        thr = float(self.settings.prune_rmsd)
        for c in conformers:
            keep = True
            if thr > 0:
                from conformetrics.matching.atom_matcher import compute_kabsch_rmsd
                for k in kept:
                    # identical atom ordering here (same Mol), so Kabsch is enough
                    rmsd = compute_kabsch_rmsd(k.coordinates, c.coordinates)
                    if rmsd < thr:
                        keep = False
                        break
            if not keep:
                continue
            kept.append(c)

        # ---- 5. energy-window cap ---------------------------------------
        if self.settings.energy_window is not None and kept:
            lo = min((c.energy_hartree for c in kept if c.energy_hartree is not None),
                     default=None)
            if lo is not None:
                cap_h = lo + float(
                    convert_energy(self.settings.energy_window,
                                   EnergyUnit.KCAL_MOL, EnergyUnit.HARTREE)
                )
                kept = [c for c in kept
                        if c.energy_hartree is None or c.energy_hartree <= cap_h]

        if not kept:
            raise RuntimeError(
                "All embedded conformers were discarded by pruning/energy filter."
            )

        # relabel sequentially after sorting/pruning
        for i, c in enumerate(kept):
            c.label = f"rdkit_gen_{i}"

        return ConformerEnsemble(kept, source="rdkit-generated", name="RDKit (generated)")

    # ------------------------------------------------------------------
    # I/O conveniences
    # ------------------------------------------------------------------
    def generate_and_save(
        self,
        xyz_path: Union[str, Path],
        energies_path: Optional[Union[str, Path]] = None,
        energy_unit: Union[str, EnergyUnit] = "kcal/mol",
    ) -> ConformerEnsemble:
        """Run :meth:`generate` and write a multi-XYZ + energies file.

        The output is in exactly the format :class:`RDKitParser` expects,
        so you can re-load it later without re-running the embedding.
        """
        ensemble = self.generate()
        ensemble.to_xyz(xyz_path)
        if energies_path is not None:
            e = ensemble.relative_energies(energy_unit)
            Path(energies_path).write_text(
                "\n".join(f"{val:.6f}" for val in e) + "\n"
            )
        return ensemble

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _build_mol(self):
        from rdkit import Chem

        if self.smiles is not None:
            mol = Chem.MolFromSmiles(self.smiles)
            if mol is None:
                raise ValueError(f"RDKit could not parse SMILES: {self.smiles!r}")
            return mol

        if self.mol_block is not None:
            mol = Chem.MolFromMolBlock(self.mol_block, removeHs=False)
            if mol is None:
                raise ValueError("RDKit could not parse the supplied mol_block.")
            return mol

        if self.mol is not None:
            return self.mol

        # XYZ: build a bare atom-only mol, set 3D coords, perceive bonds
        from rdkit.Geometry import Point3D
        from rdkit.Chem import rdDetermineBonds

        elements, coords, _ = next(read_multixyz(self.xyz))
        rw = Chem.RWMol()
        for el in elements:
            rw.AddAtom(Chem.Atom(el))
        conf = Chem.Conformer(rw.GetNumAtoms())
        for i, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
        rw.AddConformer(conf, assignId=True)
        Chem.SanitizeMol(rw, sanitizeOps=Chem.SanitizeFlags.SANITIZE_NONE)
        try:
            rdDetermineBonds.DetermineBonds(rw, charge=self.charge)
        except Exception as exc:
            raise ValueError(
                f"Could not perceive bonds from {self.xyz!s}: {exc}"
            ) from exc
        return rw.GetMol()

    def _build_embed_params(self):
        from rdkit.Chem import AllChem

        m = self.settings.embed_method
        ctor = {
            "ETKDGv3": getattr(AllChem, "ETKDGv3", None),
            "ETKDGv2": getattr(AllChem, "ETKDGv2", None),
            "ETKDG":   getattr(AllChem, "ETKDG", None),
            "KDG":     getattr(AllChem, "KDG", None),
            "ETDG":    getattr(AllChem, "ETDG", None),
        }.get(m)
        if ctor is None:
            raise ValueError(
                f"Unknown or unavailable embed_method {m!r}. "
                "Choose from ETKDGv3, ETKDGv2, ETKDG, KDG, ETDG."
            )
        params = ctor()
        params.randomSeed = int(self.settings.random_seed)
        params.numThreads = int(self.settings.num_threads)
        # let the embedder do an initial RMSD prune too, cheap and helpful
        if self.settings.prune_rmsd > 0:
            params.pruneRmsThresh = float(self.settings.prune_rmsd)
        return params
