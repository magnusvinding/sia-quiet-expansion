"""Reproduce the numerical tables accompanying SIA favors quiet expansion."""

import argparse
import io
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING


def main() -> None:
    """Replay the tables or verify an existing set, optionally regenerating the figures."""
    # Set these before importing the numerical libraries in the CLI process.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    # Redirected progress messages may contain paths outside a legacy code page.
    if isinstance(sys.stdout, io.TextIOWrapper) and not sys.stdout.isatty():
        sys.stdout.reconfigure(errors="backslashreplace")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out",
        type=Path,
        help="directory for fresh results (reproduced) or --verify-only (replication_results)",
    )
    cli.add_argument(
        "--verify-only",
        action="store_true",
        help="require every scientific result CSV and run the documented numerical checks",
    )
    cli.add_argument(
        "--report-dir",
        type=Path,
        help="destination for verification reports and optional figures with --verify-only "
        "(default: reproduced/published for bundled tables, otherwise the input directory)",
    )
    cli.add_argument(
        "--figures",
        action="store_true",
        help="also draw the Hanson, Olson and Cook joint posteriors, full SIA posterior figures, "
        "decision dates, emergence rates, matched SIA weights, emergence and quiet-fraction priors, "
        "and the eight-shape comparison",
    )
    cli.add_argument(
        "--resimulate-spatial",
        action="store_true",
        help="resample three benchmark shapes and check numerical agreement before integration",
    )
    args = cli.parse_args()
    if args.resimulate_spatial and args.verify_only:
        cli.error("Choose either --resimulate-spatial or --verify-only.")
    if args.report_dir and not args.verify_only:
        cli.error("--report-dir requires --verify-only. Use --out for a fresh replay.")

    if TYPE_CHECKING or __spec__ is None or not __spec__.parent:
        from analysis import ancillary, archived, eight_shapes, fixed, paths, plots, spatial, verify
    else:
        from .analysis import ancillary, archived, eight_shapes, fixed, paths, plots, spatial, verify

    default = paths.PUBLISHED if args.verify_only else Path.cwd() / "reproduced"
    out = (args.out or default).resolve()
    figures: Path | None = None
    try:
        if args.verify_only:
            if not out.is_dir():
                cli.error(f"Results directory does not exist or is not a directory: {out}")
        else:
            paths.output_directory(out)
        reports = paths.report_directory(out, args.report_dir)
        if args.figures:
            figures = paths.figure_directory(out, reports / "figures")
    except ValueError as error:
        cli.error(str(error))

    compared = 0
    if not args.verify_only:
        verify.clear_reports(reports)
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sia-") as td:
            work = Path(td)
            cache = paths.ROOT / "data/spatial"
            if args.resimulate_spatial:
                cache, compared = spatial.replay_main(cache, work / "spatial")
            stages = [
                ("Emergence curves, priors and observer counts", lambda: ancillary.calculate(out)),
                ("Model quantities quoted in prose", lambda: ancillary.model_diagnostics(out)),
                ("Fixed-speed posterior and path comparisons", lambda: fixed.summarize(out)),
                ("Spatial integration by speed and emergence shape", lambda: spatial.summarize(cache, out)),
                (
                    "Eight-shape territory distributions",
                    lambda: eight_shapes.summarize(paths.ROOT / "data/eight_shapes", out),
                ),
                ("Hanson launch and occupancy tables", lambda: archived.hanson_tables(work, out)),
                ("Olson and Cook launch grids", lambda: archived.point_grids(work, out)),
                (
                    "Decision dates, alternative quiet priors and SSA comparison",
                    lambda: archived.newer_tables(work, out),
                ),
                ("Speed tables and marginal probabilities", lambda: archived.speeds(work, out)),
            ]
            for label, run in stages:
                print(label, flush=True)
                run()
            for shape in ("hanson", "olson", "cook"):
                print("Full conditional posterior:", shape, flush=True)
                archived.invoke(paths.ROOT, "analysis/rebuild_full.py", shape, "--out", out)
            archived.outcomes(work, out)
    try:
        verify.verify(out, spatial_replays=compared, report_dir=reports)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from None
    if figures is not None:
        plots.render(out, figures)
    print("Finished. Reports in", reports, flush=True)


if __name__ == "__main__":
    main()
