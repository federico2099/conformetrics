"""Single-entrypoint command-line interface.

Usage:

    conformetrics --crest-dir crest_run/ \\
                  --rdkit-xyz rdkit_conformers.xyz \\
                  --rdkit-energies rdkit_energies.txt \\
                  --temperature 298.15 \\
                  --rmsd-threshold 1.0 \\
                  --report-html report.html \\
                  --report-json report.json \\
                  --plots-dir plots/

Use --help for the full list of options.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from conformetrics.parsers.crest import CrestParser
from conformetrics.parsers.rdkit_parser import RDKitParser
from conformetrics.generators.rdkit_generator import RDKitGenerator, ConformerGenSettings
from conformetrics.comparator import EnsembleComparator
from conformetrics.reporting.report import build_html_report, build_json_report
from conformetrics.visualization.plots import plot_all


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="conformetrics",
        description="Compare conformational ensembles produced by RDKit and CREST.",
    )

    crest = p.add_argument_group("CREST input")
    crest.add_argument("--crest-dir", type=Path,
                       help="CREST run directory (looks for crest_conformers.xyz "
                            "and crest.energies)")
    crest.add_argument("--crest-xyz", type=Path,
                       help="Explicit path to crest_conformers.xyz")
    crest.add_argument("--crest-energies", type=Path,
                       help="Explicit path to crest.energies")
    crest.add_argument("--crest-rotamers", action="store_true",
                       help="Use crest_rotamers.xyz instead of crest_conformers.xyz")

    rdkit = p.add_argument_group("RDKit input (parse existing output)")
    rdkit.add_argument("--rdkit-xyz", type=Path,
                       help="Multi-frame XYZ file with RDKit conformers")
    rdkit.add_argument("--rdkit-energies", type=Path,
                       help="Plain-text energies file (one per line) for RDKit")
    rdkit.add_argument("--rdkit-sdf", type=Path,
                       help="Multi-conformer SDF (alternative to --rdkit-xyz)")
    rdkit.add_argument("--rdkit-pickle", type=Path,
                       help="Pickled RDKit Mol with multiple conformers")
    rdkit.add_argument("--rdkit-energy-unit", default="kcal/mol",
                       help="Unit for RDKit energies (kcal/mol, hartree, ev, ...) "
                            "or 'auto'.  Default: kcal/mol")
    rdkit.add_argument("--rdkit-sdf-prop", default="energy",
                       help="SDF property name holding conformer energy (default: energy)")

    gen = p.add_argument_group(
        "RDKit input (generate conformers on the fly)",
        "Use these *instead* of --rdkit-xyz/--rdkit-sdf/--rdkit-pickle to run "
        "RDKit's ETKDG embedding + force-field optimisation in-process.",
    )
    gen.add_argument("--generate-rdkit-from-smiles", metavar="SMILES",
                     help="SMILES string of the molecule to embed.")
    gen.add_argument("--generate-rdkit-from-xyz", type=Path, metavar="XYZ",
                     help="XYZ file with a single starting geometry; "
                          "bonds will be perceived from the coordinates.")
    gen.add_argument("--gen-charge", type=int, default=0,
                     help="Net molecular charge (used for bond perception from XYZ). Default 0.")
    gen.add_argument("--gen-n-conformers", type=int, default=50,
                     help="Number of conformers to embed (before pruning). Default 50.")
    gen.add_argument("--gen-embed-method",
                     choices=("ETKDGv3", "ETKDGv2", "ETKDG", "KDG", "ETDG"),
                     default="ETKDGv3",
                     help="Distance-geometry embedding method. Default ETKDGv3.")
    gen.add_argument("--gen-force-field",
                     choices=("MMFF94", "MMFF94s", "UFF", "none"),
                     default="MMFF94",
                     help="Force field for the post-embedding optimisation. Default MMFF94.")
    gen.add_argument("--gen-max-iter", type=int, default=500,
                     help="FF optimisation iteration cap. Default 500.")
    gen.add_argument("--gen-prune-rmsd", type=float, default=0.5,
                     help="Heavy-atom RMSD threshold for ensemble pruning (Angstrom). Default 0.5.")
    gen.add_argument("--gen-energy-window", type=float, default=None,
                     help="Discard conformers more than this many kcal/mol "
                          "above the lowest. Default: no cap.")
    gen.add_argument("--gen-seed", type=int, default=42,
                     help="Random seed for the embedder. Default 42 (-1 = randomise).")
    gen.add_argument("--gen-threads", type=int, default=1,
                     help="Threads for embedding/optimisation. Default 1.")
    gen.add_argument("--save-rdkit-xyz", type=Path, default=None,
                     help="If given (alongside a --generate-rdkit-* flag), "
                          "write the generated ensemble to this multi-XYZ file.")
    gen.add_argument("--save-rdkit-energies", type=Path, default=None,
                     help="Companion energies file for --save-rdkit-xyz "
                          "(relative kcal/mol).")

    cmp = p.add_argument_group("Comparison options")
    cmp.add_argument("--temperature", "-T", type=float, default=298.15,
                     help="Temperature in K for Boltzmann populations (default 298.15)")
    cmp.add_argument("--rmsd-threshold", type=float, default=1.0,
                     help="RMSD threshold (Angstrom) for the matched/unmatched "
                          "classification (default 1.0)")
    cmp.add_argument("--atom-matcher",
                     choices=("graph", "hungarian", "inchi", "usr", "usrcat"),
                     default="graph",
                     help="Atom-correspondence algorithm (default: graph)")
    cmp.add_argument("--matching",
                     action="append", choices=("best", "hungarian", "cluster"),
                     help="Ensemble-matching strategy. May be given multiple times. "
                          "Default: all three.")

    out = p.add_argument_group("Output")
    out.add_argument("--report-html", type=Path, default=None,
                     help="Write a self-contained HTML report to this path")
    out.add_argument("--report-json", type=Path, default=None,
                     help="Write a JSON metrics dump to this path")
    out.add_argument("--plots-dir", type=Path, default=None,
                     help="Directory to dump individual PNG plots into")
    out.add_argument("--print-summary", action="store_true",
                     help="Print a text summary to stdout")
    out.add_argument("--progress", action="store_true",
                     help="Print progress while computing the RMSD matrix")

    return p


def _parse_crest(args) -> "ConformerEnsemble":
    if not (args.crest_dir or args.crest_xyz):
        raise SystemExit("Provide --crest-dir or --crest-xyz")
    return CrestParser(
        directory=args.crest_dir,
        conformers_xyz=args.crest_xyz,
        energies_file=args.crest_energies,
        use_rotamers=args.crest_rotamers,
    ).parse()


def _build_rdkit(args):
    """Return a ConformerEnsemble from EITHER a parser OR a generator."""
    using_parser  = any([args.rdkit_xyz, args.rdkit_sdf, args.rdkit_pickle])
    using_gen     = bool(args.generate_rdkit_from_smiles or
                         args.generate_rdkit_from_xyz)
    if using_parser and using_gen:
        raise SystemExit(
            "Cannot combine --rdkit-* parsing flags with --generate-rdkit-* "
            "generation flags; pick one."
        )
    if not (using_parser or using_gen):
        raise SystemExit(
            "Provide RDKit input: either an existing file via --rdkit-xyz/"
            "--rdkit-sdf/--rdkit-pickle, or a generation request via "
            "--generate-rdkit-from-smiles / --generate-rdkit-from-xyz."
        )
    if using_parser:
        return RDKitParser(
            xyz=args.rdkit_xyz,
            energies=args.rdkit_energies,
            sdf=args.rdkit_sdf,
            pickle=args.rdkit_pickle,
            energy_unit=args.rdkit_energy_unit,
            sdf_energy_property=args.rdkit_sdf_prop,
        ).parse()

    # --- generator path -----------------------------------------------
    ff = None if args.gen_force_field.lower() == "none" else args.gen_force_field
    settings = ConformerGenSettings(
        n_conformers=args.gen_n_conformers,
        embed_method=args.gen_embed_method,
        random_seed=args.gen_seed,
        force_field=ff,
        max_iterations=args.gen_max_iter,
        prune_rmsd=args.gen_prune_rmsd,
        energy_window=args.gen_energy_window,
        num_threads=args.gen_threads,
    )
    gen = RDKitGenerator(
        smiles=args.generate_rdkit_from_smiles,
        xyz=args.generate_rdkit_from_xyz,
        charge=args.gen_charge,
        settings=settings,
    )
    if args.save_rdkit_xyz:
        ens = gen.generate_and_save(
            xyz_path=args.save_rdkit_xyz,
            energies_path=args.save_rdkit_energies,
            energy_unit="kcal/mol",
        )
        print(f"[ok] generated ensemble saved -> {args.save_rdkit_xyz}")
        if args.save_rdkit_energies:
            print(f"[ok] generated energies saved -> {args.save_rdkit_energies}")
        return ens
    return gen.generate()


def main(argv=None) -> int:
    p = _build_parser()
    args = p.parse_args(argv)

    rdkit = _build_rdkit(args)

    # If no CREST input given but the user asked to generate-and-save the
    # RDKit ensemble, that's a valid standalone use; exit early.
    standalone_generate = (
        not (args.crest_dir or args.crest_xyz)
        and (args.generate_rdkit_from_smiles or args.generate_rdkit_from_xyz)
    )
    if standalone_generate:
        if args.print_summary or not args.save_rdkit_xyz:
            print(f"[ok] generated {len(rdkit)} conformers ({rdkit.formula}); "
                  f"lowest-energy rel kcal/mol:")
            for i, e in enumerate(rdkit.relative_energies('kcal/mol')[:10]):
                print(f"   conf {i:3d}  dE = {e:+.3f}")
        return 0

    crest = _parse_crest(args)
    methods = tuple(args.matching) if args.matching else ("best", "hungarian", "cluster")

    cmp = EnsembleComparator(
        crest=crest,
        rdkit=rdkit,
        temperature=args.temperature,
        rmsd_threshold=args.rmsd_threshold,
        matching_methods=methods,
        atom_matching_method=args.atom_matcher,
    )
    result = cmp.run(progress=args.progress)

    if args.print_summary or not (args.report_html or args.report_json or args.plots_dir):
        print(result.summary())

    if args.report_html:
        build_html_report(result, args.report_html)
        print(f"[ok] HTML report -> {args.report_html}")
    if args.report_json:
        build_json_report(result, args.report_json)
        print(f"[ok] JSON report -> {args.report_json}")
    if args.plots_dir:
        paths = plot_all(result, args.plots_dir)
        for name, path in paths.items():
            print(f"[ok] {name} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
