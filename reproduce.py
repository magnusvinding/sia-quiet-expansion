"""Reproduce the numerical tables accompanying SIA favors quiet expansion."""

import argparse
import os
from pathlib import Path
import sys
import tempfile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Replay the tables or verify an existing set, optionally regenerating the figures."""
    # Redirected progress messages may contain paths outside a legacy code page.
    if not sys.stdout.isatty():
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
        "--figures",
        action="store_true",
        help="also draw the Hanson, Olson and Cook joint posteriors, full SIA posterior figures, "
        "decision dates and eight-shape comparison",
    )
    cli.add_argument(
        "--resimulate-spatial",
        action="store_true",
        help="resample three benchmark shapes and check numerical agreement before integration",
    )
    args = cli.parse_args()
    if args.resimulate_spatial and args.verify_only:
        cli.error("Choose either --resimulate-spatial or --verify-only.")
    default = ROOT / "replication_results" if args.verify_only else Path.cwd() / "reproduced"
    out = (args.out or default).resolve()
    protected = [ROOT / s for s in ("original", "data", "model", "analysis", "reference")]
    if out == ROOT or any(out == p or p in out.parents for p in protected):
        cli.error("Choose a separate output directory, such as reproduced.")

    if __package__:
        from .analysis.verify import clear_reports, verify
    else:
        from analysis.verify import clear_reports, verify
    compared = 0
    if not args.verify_only:
        clear_reports(out)
        if __package__:
            from .analysis import ancillary, archived, eight_shapes, fixed, spatial
        else:
            from analysis import ancillary, archived, eight_shapes, fixed, spatial
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sia-") as td:
            work = Path(td)
            cache = ROOT / "data/spatial"
            if args.resimulate_spatial:
                cache, compared = spatial.replay_main(cache, work / "spatial")
            stages = [
                ("Emergence curves, priors and observer counts", lambda: ancillary.calculate(out)),
                ("Model quantities quoted in prose", lambda: ancillary.model_diagnostics(out)),
                ("Fixed-speed posterior and path comparisons", lambda: fixed.summarize(out)),
                ("Spatial integration by speed and emergence shape", lambda: spatial.summarize(cache, out)),
                (
                    "Eight-shape territory distributions",
                    lambda: eight_shapes.summarize(ROOT / "data/eight_shapes", out),
                ),
                ("Hanson launch and occupancy tables", lambda: archived.hanson_tables(work, out)),
                ("Olson and Cook launch grids", lambda: archived.point_grids(work, out)),
                (
                    "Decision dates, alternative quiet prior and SSA comparison",
                    lambda: archived.newer_tables(work, out),
                ),
                ("Speed tables and marginal probabilities", lambda: archived.speeds(work, out)),
            ]
            for label, run in stages:
                print(label, flush=True)
                run()
            for shape in ("hanson", "olson", "cook"):
                print("Full conditional posterior:", shape, flush=True)
                archived.invoke(ROOT, "analysis/rebuild_full.py", shape, "--out", out)
            archived.outcomes(work, out)
    verify(out, spatial_replays=compared)
    if args.figures:
        if __package__:
            from .analysis import plots
        else:
            from analysis import plots
        plots.render(out)
    print("Finished.", out, flush=True)


if __name__ == "__main__":
    main()
