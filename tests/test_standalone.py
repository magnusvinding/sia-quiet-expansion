"""Regression checks for the separately published calculations and video CLIs."""

import csv
import ctypes
import gc
import io
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

if __spec__ is not None and __spec__.parent:
    from .native_support import missing_prerequisite, require_compiler
else:
    from native_support import missing_prerequisite, require_compiler

ROOT = Path(__file__).resolve().parents[1]
VIDEO_CC = os.getenv("CC") or ("gcc" if os.name == "nt" else "cc")


def require_video_compiler():
    if not shutil.which(VIDEO_CC):
        missing_prerequisite(f"Video tests require a C compiler ({VIDEO_CC})")


def load_pyplot():
    # Matplotlib 3.10.8 opens its own font cache without an explicit encoding.
    # Keep that warning visible while testing our own file handling strictly.
    with warnings.catch_warnings():
        warnings.filterwarnings("default", category=EncodingWarning, module=r"^matplotlib\.font_manager$")
        import matplotlib.pyplot as plt

    return plt


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def invoke(self, script, *args, status=0):
        result = subprocess.run(
            [sys.executable, ROOT / script, *args],
            cwd=self.work,
            encoding="utf-8",
            capture_output=True,
            env=dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1"),
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return result.stdout if status == 0 else result.stderr

    def test_point_masses(self):
        stdout = self.invoke("analysis/point_masses.py")
        rows = list(csv.DictReader(io.StringIO(stdout)))
        self.assertEqual([row["mu0_prior"] for row in rows], ["Log-uniform", "Soft cutoff"])
        from scipy.integrate import quad
        from scipy.special import ndtr

        # The path table gives continuous evidence relative to the all-grabby case.
        # Integrate the endpoint and all-grabby weights directly over log10(mu0).
        paths = pd.read_csv(ROOT / "replication_results/path_weights.csv")
        both = paths.query("shape == 'hanson' and available_paths == 'both'").set_index("mu0_prior")
        for row in rows:
            prior = row["mu0_prior"]

            def density(y, prior=prior):
                return 1.0 if prior == "Log-uniform" else ndtr(7 - y)

            endpoint = quad(lambda y: 10**y * density(y), -1, 10)[0]
            grabby = quad(lambda y: 10**y * np.exp(-(10**y)) * density(y), -1, 10)[0]
            continuous = grabby * both.at[prior, "relative_weight"]
            either = 1 - (1 - 0.001) ** 2
            expected = 100 * either * endpoint / (either * endpoint + (1 - either) * continuous)
            self.assertAlmostEqual(float(row["prior_either_pct"]), 0.1999)
            self.assertAlmostEqual(float(row["posterior_either_pct"]), expected, places=8)

    def test_redirected_speed_reports_use_utf8(self):
        # A Windows pipe can use a legacy code page even when the console
        # displays Unicode. Exercise both scripts without the replay wrapper.
        env = dict(
            os.environ,
            PYTHONUTF8="0",
            PYTHONIOENCODING="cp1252:strict",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        for folder, script, report in (
            ("hanson_speed", "marginal_speed.py", "summary_table.md"),
            ("cook_speed", "posterior.py", "Cook-speed-posterior.csv"),
        ):
            with self.subTest(script=script):
                work = self.work / folder
                shutil.copytree(ROOT / "original" / folder, work, ignore=shutil.ignore_patterns(report))
                if folder == "cook_speed":
                    shutil.unpack_archive(work / "histories.zip", work)
                printed = subprocess.check_output([sys.executable, script], cwd=work, env=env)
                self.assertIn("Prior over μ₀", printed.decode("utf-8"))
                self.assertIn("Prior over μ₀", (work / report).read_text(encoding="utf-8"))

    def test_redirected_hanson_report_uses_utf8(self):
        source = ROOT / "original/hanson_production/sia_highmu/prior/extracted/sia_shifted_run"
        run = self.work / "shifted"
        run.mkdir()
        for name in ("make_report.py", "results.json"):
            shutil.copyfile(source / name, run / name)
        printed = subprocess.check_output(
            [sys.executable, "-X", "warn_default_encoding", "-W", "error::EncodingWarning", "make_report.py"],
            cwd=run,
            env=dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="cp1252:strict"),
        )
        markdown = (run / "tables.md").read_text(encoding="utf-8")
        page = (self.work / "sia-shifted-first-run-tables.html").read_text(encoding="utf-8")
        self.assertEqual(printed.decode("utf-8").splitlines(), (markdown + "\n").splitlines())
        for text in (markdown, page):
            self.assertIn("μ", text)
            self.assertIn("†", text)

    def test_copies_in_standalone_production_directories_match(self):
        # The isolated run directories carry copies so that they can be staged independently.
        for paths in [
            (
                "cook_grid/rates.py",
                "cook_speed/rates.py",
                "full_posterior/rates.py",
                "decision_dates/inputs/cook_rate.py",
            ),
            ("olson_grid/rates.py", "decision_dates/inputs/olson_rate.py"),
            (
                "hanson_grid/simulation_provenance/simulate_fast.cpp",
                "hanson_production/sia_mu10/simulate_fast.cpp",
            ),
        ]:
            expected = (ROOT / "original" / paths[0]).read_bytes()
            for path in paths[1:]:
                with self.subTest(path=path):
                    self.assertTrue((ROOT / "original" / path).read_bytes() == expected, path)

    def test_hanson_speed_variants_differ_only_in_radius_sampling(self):
        source = ROOT / "original/hanson_speed"
        main = (source / "simulate_fast.cpp").read_text(encoding="utf-8")
        outside = (source / "simulate_outside.cpp").read_text(encoding="utf-8")
        conditional = "check==3 ? v*v*v+(1-v*v*v)*U(gen) : U(gen)"
        self.assertEqual(outside.count(conditional), 1)
        self.assertEqual(outside.replace(conditional, "U(gen)"), main)

    def test_imports_preserve_thread_settings(self):
        settings = dict(OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="3", MKL_NUM_THREADS="4")
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import os, reproduce; from analysis import spatial, eight_shapes; "
                    "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'], "
                    "os.environ['MKL_NUM_THREADS'])"
                ),
            ],
            env={**os.environ, **settings},
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "2 3 4")

    def test_appendix_b(self):
        raw = subprocess.check_output(
            [sys.executable, ROOT / "original/appendix_b/timing.py"],
            cwd=self.work,
            env=dict(os.environ, PYTHONUTF8="0", PYTHONIOENCODING="ascii:strict"),
        )
        self.assertNotIn(b"\r", raw)
        stdout = raw.decode("utf-8")
        header, *rows = csv.reader(io.StringIO(stdout))
        self.assertEqual(len(header), 5)
        self.assertEqual(
            [row[1:] for row in rows],
            [
                ["10.8–11.9", "16.8", "21.7", "26.9"],
                ["10.0–11.1", "16.0", "20.8", "26.1"],
                ["6.1–6.9", "12.0", "16.7", "21.9"],
                ["1.3–1.6", "7.2", "11.5", "16.6"],
                ["17.8–19.0", "23.8", "28.7", "34.0"],
            ],
        )
        self.assertIn("two-way", rows[-1][0])

    def test_appendix_b_extended_territories(self):
        """Near edges can communicate even when neither center can reach the other territory."""
        from scipy.optimize import brentq

        from original.appendix_b import timing

        def horizon(age):
            scale = brentq(lambda a: timing.age_at_scale(a) - age, 0, 4)
            return timing.future_light_distance(1 / scale)

        claim_age = 5.8
        at_claim = horizon(claim_age)
        today = timing.future_light_distance(1.0)
        # Two spherical territories of equal radius, with centers 18 comoving Gly apart.
        center_distance = 18.0
        for legs, radius in ((1, 3.0), (2, 5.0)):
            with self.subTest(legs=legs):
                gap = center_distance - 2 * radius
                # Today a new trip could cross the gap, but communication is incomplete.
                self.assertLess(gap, today)
                self.assertLess((at_claim - today) / legs, gap)

                age = timing.transition_age(claim_age, signal_speed=1.0, reach_speed=1.0, legs=legs)
                reach = horizon(age)
                contact = (at_claim - reach) / legs
                self.assertAlmostEqual(contact, reach, delta=1e-8)
                self.assertLess(gap, reach)
                self.assertLess(gap, contact)
                self.assertLess(contact, center_distance - radius)

    def test_cosmological_figure_preserves_caller_style(self):
        from analysis.cosmological_constant_figure import make_figure

        plt = load_pyplot()
        settings = {"axes.spines.top": True, "axes.labelsize": 20, "savefig.dpi": 72, "savefig.bbox": None}
        with plt.rc_context(settings):
            figure = make_figure()
            try:
                for key, value in settings.items():
                    self.assertEqual(plt.rcParams[key], value)
            finally:
                plt.close(figure)

    def test_cosmological_constant(self):
        script = "analysis/cosmological_constant_figure.py"
        output = self.work / "plots"
        stdout = self.invoke(script, "--out", output)
        self.assertIn("central 95%: 0.22x to 126x our value", stdout)
        self.assertIn("median 12.5x", stdout)
        with Image.open(output / "cosmological_constant_observers.png") as image:
            self.assertEqual(image.format, "PNG")
            image.verify()
        distribution = runpy.run_path(str(ROOT / script))["distribution"]
        self.assertEqual(distribution.cache_info().currsize, 0)
        low, median, high, _, below, _ = distribution()
        self.assertAlmostEqual(low, 0.22, delta=0.005)
        self.assertAlmostEqual(median, 12.5, delta=0.05)
        self.assertAlmostEqual(high, 126, delta=0.5)
        self.assertAlmostEqual(below, 0.089, delta=0.0005)

    def test_surface_renderer_rejects_invalid_dimensions(self):
        require_compiler()
        source = ROOT / "original/surfaces/code"
        with patch.object(sys, "path", [str(source), *sys.path]):
            compiled_renderer = runpy.run_path(str(source / "surface_renderer.py"))["compiled_renderer"]
        vertices = np.zeros((2, 2, 7))
        palette = np.zeros((256, 3))
        pixels = np.zeros((2, 2, 4), dtype=np.uint8)
        with compiled_renderer() as render:
            for width, height in ((-1, 2), (2, 0), (2**31 - 1, 2**31 - 1)):
                with (
                    self.subTest(width=width, height=height),
                    self.assertRaisesRegex(ValueError, "dimensions"),
                ):
                    render(width, height, 2, 2, vertices, palette, 1.0, 72.0, pixels)

            vertices[:, :, 3] = 1.0
            for scale in (np.nan, 0, -1, np.inf):
                with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "scale"):
                    render(2, 2, 2, 2, vertices, palette, scale, 72.0, pixels)
            vertices[:, :, 0] = [[-1e20, 1e20], [-1e20, 1e20]]
            vertices[:, :, 1] = [[0, 0], [2, 2]]
            render(2, 2, 2, 2, vertices, palette, 1.0, 72.0, pixels)
            vertices[0, 0, 0] = np.nan
            with self.assertRaisesRegex(ValueError, "coordinates"):
                render(2, 2, 2, 2, vertices, palette, 1.0, 72.0, pixels)

    def test_surface_renderer(self):
        require_compiler()
        # A Windows DLL left loaded would block cleanup before the figure
        # can be saved. Run the normal three-panel renderer at low resolution.
        output = self.work / "surfaces.png"
        self.invoke("original/surfaces/plot.py", "--dpi", "54", "--output", output)
        with Image.open(output) as image:
            self.assertEqual(image.format, "PNG")
            self.assertIn("Elevation 17 degrees, azimuth 90 degrees", image.info["View"])
            image.verify()

    def test_surface_renderer_custom_view(self):
        require_compiler()
        output = self.work / "custom.png"
        self.invoke(
            "original/surfaces/plot.py",
            "--rotation",
            "0",
            "--elevation",
            "26",
            "--dpi",
            "54",
            "--output",
            output,
        )
        with Image.open(output) as image:
            self.assertIn("Elevation 26 degrees, azimuth -125 degrees", image.info["View"])

    def test_surface_renderer_rejects_camera_options_with_essay(self):
        output = self.work / "conflict.png"
        for option in ("--rotation", "--elevation"):
            with self.subTest(option=option):
                error = self.invoke(
                    "original/surfaces/plot.py", "--essay", option, "0", "--output", output, status=2
                )
                self.assertIn("--essay fixes the camera", error)
                self.assertIn(option, error)
                self.assertFalse(output.exists())

    def test_readme_comparison_matches_three_shapes(self):
        table = pd.read_csv(ROOT / "replication_results/ssa_comparison.csv")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        table_rows = [
            tuple(cell.strip() for cell in line[1:-1].split("|"))
            for line in map(str.strip, readme.splitlines())
            if line.startswith("|") and line.endswith("|")
        ]
        for prior, digits in (("Uniform", 1), ("A", 3)):
            rows = table[table.q_prior == prior]
            self.assertCountEqual(rows["shape"], ["hanson", "olson", "cook"])
            self.assertEqual(rows.prior_q_ge_90_pct.nunique(), 1)
            before = rows.prior_q_ge_90_pct.iloc[0]
            sia, ssa = rows.sia_q_ge_90_pct, rows.ssa_q_ge_90_pct
            sia_range = f"{sia.min():.1f}–{sia.max():.1f}%"
            ssa_range = f"{ssa.min():.{digits}f}–{ssa.max():.{digits}f}%"
            self.assertIn((prior, f"{before:g}%", sia_range, ssa_range), table_rows)

        full = pd.read_csv(ROOT / "replication_results/full_headlines.csv")
        ranges = []
        for prior in ("Soft cutoff", "Log-uniform"):
            rows = full[(full.mu0_prior == prior) & (full.q_prior == "A")]
            self.assertCountEqual(rows["shape"], ["hanson", "olson", "cook"])
            p = rows.high_q_given_evidence_pct
            ranges.append(f"{p.min():.1f}–{p.max():.1f}%")
        self.assertIn(f"from {ranges[0]} to {ranges[1]}", " ".join(readme.split()))

    def test_hanson_leaves_unresolved_bins_blank(self):
        plt = load_pyplot()
        from analysis.hanson_figures import _bars
        from analysis.joint_bins import panel_heights

        table = pd.read_csv(ROOT / "replication_results/fixed_q_mu_joint.csv", float_precision="round_trip")
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        ax = fig.add_subplot(projection="3d")
        for prior in ("Log-uniform", "Soft cutoff"):
            for q_prior in "ABC":
                with (
                    self.subTest(prior=prior, q_prior=q_prior),
                    patch.object(ax, "scatter") as mark,
                    patch.object(ax, "bar3d") as bar,
                ):
                    heights = panel_heights(table, "hanson", "log10_mu", prior, q_prior, 60)
                    self.assertEqual(np.isnan(heights).sum(), 24)
                    _bars(ax, heights, 60)
                    mark.assert_not_called()
                    # Match each bar's center and height to a positive, resolved bin.
                    drawn = []
                    for call in bar.call_args_list:
                        x, y, _, dx, dy, height = call.args
                        drawn.append((round(y + dy / 2), round(x + dx / 2), height))
                    self.assertCountEqual(drawn, [(y, x, heights[y, x]) for y, x in np.argwhere(heights > 0)])

    def test_emergence_shapes_use_the_three_main_rates_and_common_today(self):
        plt = load_pyplot()
        from analysis.emergence_figures import emergence_shapes

        source = ROOT / "replication_results"
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        emergence_shapes(fig, source)
        ax = fig.axes[0]
        rates = pd.read_csv(source / "emergence_shapes.csv")
        today = pd.read_csv(source / "shape_constants.csv").today_Gyr.unique().item()
        np.testing.assert_allclose(ax.collections[0].get_offsets(), [[today, 1]])
        lines, labels = ax.get_legend_handles_labels()
        self.assertEqual(labels, ["Cook’s shape", "Olson’s shape", "Hanson et al.’s shape"])
        for line, shape in zip(lines, ("cook", "olson", "hanson"), strict=True):
            rows = rates[(rates["shape"] == shape) & (rates.time_Gyr <= 15)]
            np.testing.assert_array_equal(line.get_xdata(), rows.time_Gyr)
            np.testing.assert_array_equal(line.get_ydata(), rows.emergence_rate_relative_to_today)

    def test_skeptical_priors_separate_the_atom_from_the_positive_q_density(self):
        plt = load_pyplot()
        from analysis.skeptical_q_priors import draw, table_rows

        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        draw(fig)
        rows = table_rows()
        self.assertEqual(rows[0], ["0% (all grabby)", "99%", "99.9%", "99.99%"])
        self.assertEqual(rows[1], ["> 0%", "1 in 100", "1 in 1,000", "1 in 10,000"])
        self.assertEqual(rows[2], ["≥ 90%", "1 in 1,000", "1 in 10,000", "1 in 100,000"])
        self.assertEqual(rows[-1], ["≥ 99.99999%", "1 in 1 billion", "1 in 10 billion", "1 in 100 billion"])

        bins = pd.read_csv(ROOT / "replication_results/quiet_prior_bins.csv")
        ax = fig.axes[0]
        self.assertEqual(ax.get_yscale(), "log")
        markers = [line for line in ax.lines if line.get_marker() == "o"]
        for key, marker in zip("ABC", markers, strict=True):
            positive = bins[(bins.q_prior == key) & ~bins.q_atom]
            density = positive.prior_percent.sum() / 100
            np.testing.assert_allclose(marker.get_data(), [[0], [density]])
            self.assertEqual(marker.get_markerfacecolor(), "white")

    def test_soft_cutoff_plot_integrates_to_the_displayed_prior_masses(self):
        plt = load_pyplot()
        from analysis.emergence_figures import soft_cutoff_prior

        source = ROOT / "replication_results"
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        soft_cutoff_prior(fig, source)
        x, y = fig.axes[0].lines[0].get_data()
        bins = pd.read_csv(source / "emergence_prior_bins.csv")
        masses = bins[bins.mu_prior == "Soft cutoff"].sort_values("log10_mu_lower").prior_percent
        for k, mass in enumerate(masses, start=-1):
            interval = (x >= k) & (x <= k + 1)
            self.assertAlmostEqual(np.trapezoid(y[interval], x[interval]), mass, delta=0.00005)
        labels = [t.get_text() for t in fig.texts if "%" in t.get_text()]
        self.assertEqual(
            labels, ["12.50% (per tenfold interval)", "12.40%", "11.57%", "8.56%", "3.95%", "0.94%", "0.10%"]
        )

    def test_decision_date_plot_matches_all_points_and_labels(self):
        from analysis.plots import decision_dates

        load_pyplot()
        source = ROOT / "replication_results/decision_dates_dense.csv"
        # Reverse the input to check that each plotted line follows cosmic time.
        header, *rows = source.read_text(encoding="utf-8").splitlines()
        (self.work / source.name).write_text("\n".join([header, *reversed(rows)]) + "\n", encoding="utf-8")
        expected = pd.read_csv(source).sort_values("date_Gyr")
        labels = {"Hanson et al.": "hanson", "Olson": "olson", "Cook": "cook"}
        with patch("matplotlib.figure.Figure.savefig", autospec=True) as save:
            decision_dates(self.work, self.work)
        save.assert_called_once()
        figure, path = save.call_args.args
        self.assertEqual(path.name, "decision_dates.png")
        self.assertEqual(
            [ax.get_title() for ax in figure.axes], ["Log-uniform prior over μ₀", "Soft-cutoff prior over μ₀"]
        )
        self.assertEqual(figure.axes[0].get_ylabel(), "Probability that q ≥ 90%")
        legend = figure.axes[0].get_legend()
        self.assertIsNotNone(legend)
        self.assertIsNone(figure.axes[1].get_legend())
        self.assertEqual([text.get_text() for text in legend.get_texts()], ["Cook", "Hanson et al.", "Olson"])
        today = expected.date_Gyr.max()
        figure.draw_without_rendering()
        for ax, prior in zip(figure.axes, ("Log-uniform", "Soft cutoff"), strict=True):
            self.assertEqual(ax.get_xlabel(), "Cosmic age (Gyr)")
            self.assertEqual(
                [tick.get_text() for tick in ax.get_yticklabels()], [f"{i}%" for i in range(0, 51, 10)]
            )
            self.assertEqual(ax.get_xlim(), (5, today))
            np.testing.assert_array_equal(ax.get_xticks(), [*range(5, 14), today])
            ticks = ax.get_xticklabels()
            self.assertEqual([tick.get_text() for tick in ticks], [str(i) for i in range(5, 14)] + ["13.79"])
            # The two final labels should start equally far to the left of their respective ticks.
            left = [tick.get_window_extent().x0 for tick in ticks[-2:]]
            spacing = ax.transData.transform((today, 0))[0] - ax.transData.transform((13, 0))[0]
            self.assertAlmostEqual(left[1] - left[0], spacing, delta=1)
            self.assertIn("Prior probability", [text.get_text() for text in ax.texts])
            self.assertEqual([line.get_label() for line in ax.lines], list(labels))
            for line in ax.lines:
                shape = labels[line.get_label()]
                group = expected[(expected["shape"] == shape) & (expected.mu0_prior == prior)]
                self.assertEqual(len(group), 199)
                self.assertEqual(line.get_marker(), "None")
                np.testing.assert_array_equal(line.get_xdata(), group.date_Gyr)
                np.testing.assert_array_equal(line.get_ydata(), group.posterior_percent)

    def test_conditional_plots_show_the_correct_medians_and_ranges(self):
        plt = load_pyplot()
        from analysis.essay_figures import medians, style

        for shape in ("hanson", "olson", "cook"):
            table = pd.read_csv(ROOT / f"replication_results/{shape}_conditional_full.csv")
            expected = table.set_index(["panel", "mu0_prior"], verify_integrity=True)
            with (
                self.subTest(shape=shape),
                plt.rc_context(style()),
                patch("matplotlib.figure.Figure.savefig", autospec=True) as save,
            ):
                medians(table.iloc[::-1], self.work / f"{shape}.png")
                save.assert_called_once()
                figure = save.call_args.args[0]
                self.assertEqual(len(figure.axes), 8)
                # The eight panels appear in numeric order when read across each row.
                for panel, ax in enumerate(figure.axes, 1):
                    self.assertEqual(len(ax.lines), 4)
                    for y, prior in enumerate(("Log-uniform", "Soft cutoff")):
                        span, dot = ax.lines[2 * y : 2 * y + 2]
                        row = expected.loc[(panel, prior)]
                        self.assertEqual(span.get_label(), prior)
                        np.testing.assert_array_equal(span.get_xdata(), [row.p05, row.p95])
                        np.testing.assert_array_equal(dot.get_xdata(), [row["median"]])
                        np.testing.assert_array_equal(span.get_ydata(), [y, y])
                        np.testing.assert_array_equal(dot.get_ydata(), [y])

    def test_decision_date_plot_restores_settings_after_error(self):
        from analysis.plots import decision_dates

        plt = load_pyplot()
        settings = {"axes.spines.top": True, "axes.spines.right": True, "font.size": 13}
        with (
            plt.rc_context(settings),
            patch("matplotlib.figure.Figure.savefig", side_effect=OSError("disk full")),
        ):
            before = plt.get_fignums()
            with self.assertRaisesRegex(OSError, "disk full"):
                decision_dates(ROOT / "replication_results", self.work)
            self.assertEqual(plt.get_fignums(), before)
            for key, value in settings.items():
                self.assertEqual(plt.rcParams[key], value)

    def test_video_commands_parse_before_rendering(self):
        for name in ("emergence_rate", "same_universe", "signal_waits", "scan_seeds", "make_coneK"):
            script = f"videos/{name}.py"
            with self.subTest(script=script):
                self.assertIn("usage:", self.invoke(script, "--help"))
                if name in ("emergence_rate", "same_universe", "scan_seeds"):
                    self.assertIn("usage:", self.invoke(script, status=2))
        self.assertIn("usage:", self.invoke("videos/emergence_rate.py", "sweep", "1", status=2))

    def test_figure_imports_and_failures_preserve_interactive_figures(self):
        script = """
import matplotlib
matplotlib.use('svg')
import matplotlib.pyplot as plt
sentinel = plt.figure()
from analysis import essay_figures, olson_cook_figures
assert matplotlib.get_backend().lower() == 'svg'
from pathlib import Path
from unittest.mock import patch
import pandas as pd
with patch('matplotlib.figure.Figure.savefig', side_effect=OSError('disk full')):
    try:
        table = pd.read_csv('replication_results/benchmark_outcomes.csv')
        essay_figures.explanations(table, 'hanson', Path('unused.png'))
    except OSError:
        pass
    else:
        raise RuntimeError('Expected the save to fail')
assert plt.get_fignums() == [sentinel.number]
"""
        subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True)

    def test_video_library_checks_expansion_beyond_adjacent_cells(self):
        require_video_compiler()
        from videos.simcore import bp, build, dp, fp

        real, integer = ctypes.c_double, ctypes.c_int
        simulate = build("qsim").simulate
        simulate.argtypes = [integer, dp, dp, dp, fp, real, real, real, real, bp]
        x, y = (real * 3)(0, 3, 5), (real * 3)(0, 0, 0)
        times, selected, status = (real * 3)(0, 4, 6), (ctypes.c_float * 3)(0, 0, 0), (ctypes.c_ubyte * 3)()
        self.assertEqual(simulate(3, x, y, times, selected, 1, 1, 10, 1, status), 1)
        self.assertEqual(list(status), [1, 0, 0])
        times[2] = 2
        self.assertEqual(simulate(3, x, y, times, selected, 1, 1, 10, 1, status), -1)

    def test_simulation_clis_reject_invalid_power_and_archived_ssa_outputs(self):
        for script, flags in (
            ("analysis/spatial.py", ("--simulate", "--cache", str(self.work / "cache"))),
            ("original/mixed_prior/decision_weights.py", ("--out", str(self.work / "mixed"))),
        ):
            error = self.invoke(script, *flags, "--power", "53", status=2)
            self.assertIn("between 1 and 52", error)
        for driver, output in (("run.py", "results.csv"), ("validate.py", "validation.json")):
            path = ROOT / "original/ssa" / output
            before = path.read_bytes()
            error = self.invoke("original/ssa/" + driver, "--output", str(path), status=2)
            self.assertIn("outside bundled sources", error)
            self.assertEqual(path.read_bytes(), before)

    def test_video_library_lifetime(self):
        require_video_compiler()
        build = runpy.run_path(str(ROOT / "videos/simcore.py"))["build"]
        library = build("qsim")
        binary = Path(library._name)
        function = library.simulate
        build.cache_clear()
        del library
        gc.collect()
        self.assertTrue(binary.is_file())
        del function
        gc.collect()
        self.assertFalse(binary.parent.exists())

    def test_video_library_box2d_inputs(self):
        require_video_compiler()
        from videos.simcore import bp, build, dp, ip

        draw = build("box2d").box2d
        integer, real = ctypes.c_int, ctypes.c_double
        draw.argtypes = [integer, dp, dp, dp, bp, bp, bp, real, ip, bp, integer, dp, dp, dp, bp, ip]
        draw.restype = integer
        point = ctypes.c_double(0)
        flag = ctypes.c_ubyte(1)
        status = integer(99)
        sky = ctypes.c_ubyte(0)
        outputs = (ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_ubyte(), integer())

        def sample(n, speed, capacity):
            return draw(n, point, point, point, flag, flag, flag, speed, status, sky, capacity, *outputs)

        for args in ((-1, 0.5, 1), (1, 0.5, -1), (1, 0, 1), (1, np.nan, 1), (1, np.inf, 1), (1, 1.1, 1)):
            with self.subTest(args=args):
                self.assertEqual(sample(*args), -2)
                self.assertEqual(status.value, 99)
        self.assertEqual(sample(0, 0.5, 0), 0)
        self.assertEqual(sample(1, 0.5, 0), -1)
        self.assertEqual(sample(1, 1, 1), 1)
        self.assertEqual(status.value, 1)

    def test_video_library_raster_validation(self):
        require_video_compiler()
        from videos.simcore import build

        i, d, p = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
        r2, r3 = build("qsim").raster, build("sim3d").raster
        r2.argtypes = [i, p, p, p, d, d, d, d, d, i, p, p, p]
        r3.argtypes = [i, p, p, p, p, p, d, d, d, i, d, p, p]
        r2.restype = r3.restype = i
        first, second, owner = (ctypes.c_float * 1)(), (ctypes.c_float * 1)(), (i * 1)()
        for v, window, n, expected in (
            (0.5, 1.0, 1, 0),
            (0, 1, 1, -1),
            (np.nan, 1, 1, -1),
            (0.5, 0, 1, -1),
            (0.5, np.inf, 1, -1),
            (0.5, 1, 0, -1),
        ):
            with self.subTest(v=v, window=window, n=n):
                self.assertEqual(
                    r2(0, None, None, None, v, 1, 0, 0, window, n, first, second, owner), expected
                )
                self.assertEqual(
                    r3(0, None, None, None, None, None, v, 1, 1, n, window, first, owner), expected
                )

    def test_failed_video_encode_preserves_target(self):
        from videos import simcore

        target = self.work / "scene.mp4"
        target.write_bytes(b"old")

        with patch.multiple(simcore, FW=2, FH=2), patch.object(simcore.subprocess, "Popen") as process:

            def frames():
                staged = Path(process.call_args.args[0][-1])
                staged.write_bytes(b"incomplete")
                yield np.zeros((2, 2, 3), dtype=np.uint8)
                raise ValueError("bad frame")

            with self.assertRaisesRegex(ValueError, "bad frame"):
                simcore.encode(frames(), target)
            for bad in (np.zeros((2, 2, 4), dtype=np.uint8), np.zeros((2, 2, 3))):
                with self.assertRaisesRegex(ValueError, "Frame 0"):
                    simcore.encode([bad], target)
            process.return_value.__enter__.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "FFmpeg failed"):
                simcore.encode([], target)
            self.assertEqual(target.read_bytes(), b"old")
            self.assertEqual(set(self.work.iterdir()), {target})

        with simcore._staged_video(target) as first:
            first.write_bytes(b"one")
            with simcore._staged_video(target) as second:
                self.assertNotEqual(first, second)
                second.write_bytes(b"two")
            self.assertEqual(target.read_bytes(), b"two")
        self.assertEqual(target.read_bytes(), b"one")

    def test_missing_video_prerequisites(self):
        from matplotlib import get_data_path

        helpers = runpy.run_path(str(ROOT / "videos/simcore.py"))
        with patch("shutil.which", return_value=None), self.assertRaisesRegex(SystemExit, "FFmpeg"):
            helpers["prepare_render"](needs_ffmpeg=True)
        # Give Pillow a real font with the requested filename in a Linux
        # search directory, even on CI machines without Inter installed.
        fonts = self.work / "fonts"
        fonts.mkdir()
        shutil.copyfile(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf", fonts / "Inter-Regular.otf")
        with patch.dict(
            os.environ, XDG_DATA_HOME=str(self.work), INTER_FONT_DIR=str(fonts), CC=str(self.work / "absent")
        ):
            self.assertGreater(helpers["F"](12).getlength("Test"), 0)
            os.environ["INTER_FONT_DIR"] = str(self.work / "missing")
            with self.assertRaisesRegex(SystemExit, "INTER_FONT_DIR"):
                helpers["F"](12)
            with self.assertRaisesRegex(SystemExit, "Set CC"):
                helpers["build"]("qsim")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is optional")
    def test_video_concat_in_apostrophe_directory(self):
        from videos import simcore

        folder = self.work / "O'Brien"
        folder.mkdir()
        a, b = folder / "first part.mp4", folder / "reader's copy.mp4"
        with patch.multiple(simcore, FW=16, FH=16):
            simcore.encode([np.zeros((16, 16, 3), dtype=np.uint8)], a)
        shutil.copy(a, b)
        joined = folder / "joined.mp4"
        simcore.concat([a, b], joined)
        frames = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", joined, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        )
        self.assertEqual(len(frames), 2 * 16 * 16 * 3)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg needed")
    def test_video_encoder_keeps_previous_file_on_frame_failure(self):
        from videos import simcore

        def frames():
            yield np.zeros((16, 16, 3), dtype=np.uint8)
            raise ValueError("frame generation failed")

        target = self.work / "scene.mp4"
        target.write_bytes(b"previous")
        with (
            patch.multiple(simcore, FW=16, FH=16),
            self.assertRaisesRegex(ValueError, "frame generation failed"),
        ):
            simcore.encode(frames(), target)
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertEqual(list(self.work.iterdir()), [target])

    def test_video_library_symbols(self):
        require_video_compiler()
        build = runpy.run_path(str(ROOT / "videos/simcore.py"))["build"]
        for source, function in (
            ("box2d", "box2d"),
            ("conemc", "cone_mc"),
            ("qsim", "simulate"),
            ("sim3d", "sim3d"),
        ):
            with self.subTest(source=source):
                self.assertTrue(callable(getattr(build(source), function)))

    @unittest.skipUnless(os.name == "posix", "POSIX threading test")
    def test_video_cone_seeds_are_independent_across_threads(self):
        require_video_compiler()
        from videos.simcore import build, dp, ip

        draw = build("conemc").cone_mc
        integer, real = ctypes.c_int, ctypes.c_double
        draw.argtypes = [integer, integer, ip, ctypes.c_uint64, integer, dp, real, real, ip]
        counts = np.arange(1024, dtype=np.int32) % 64
        times = np.linspace(0, 1, 1001)

        def sample(seed):
            output = np.empty_like(counts)
            code = draw(
                2 + seed % 2,
                len(counts),
                counts.ctypes.data_as(ip),
                seed,
                len(times),
                times.ctypes.data_as(dp),
                1.0,
                0.5,
                output.ctypes.data_as(ip),
            )
            self.assertEqual(code, 0)
            return output

        seeds = range(8)
        expected = list(map(sample, seeds))
        self.assertFalse(np.array_equal(expected[0], expected[2]))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for baseline, concurrent in zip(expected, pool.map(sample, seeds), strict=True):
                np.testing.assert_array_equal(baseline, concurrent)

    def test_imports_do_not_start_simulations_or_require_local_run_files(self):
        for module in (
            "original/cook_speed/setup.py",
            "original/cook_speed/prepare_lookup.py",
            "original/cook_speed/run_jobs.py",
            "original/cook_speed/run_fixed.py",
            "original/cook_speed/posterior.py",
            "original/full_posterior/summarize.py",
            "original/full_posterior/prepare_spatial.py",
            "original/full_posterior/prepare_speed.py",
            "original/full_posterior/geometry_tables.py",
            "original/hanson_grid/analysis/prepare_counts.py",
            "original/hanson_surface/add_mu_samples.py",
            "original/hanson_speed/prepare_speed.py",
            "original/hanson_outcomes/derive_four_outcomes.py",
            "original/hanson_tables/check_probabilities.py",
            "original/hanson_tables/compare_q_intrinsic.py",
            "original/cook_grid/prepare.py",
            "original/olson_grid/prepare.py",
            "original/olson_grid/run_all.py",
            "original/hanson_grid/analysis/likelihood_core.py",
            "videos/emergence_rate.py",
            "videos/same_universe.py",
            "videos/signal_waits.py",
            "videos/scan_seeds.py",
            "videos/make_coneK.py",
        ):
            with self.subTest(module=module):
                # Import isolated copies so the archives, compilers and video assets are unavailable.
                target = self.work / Path(module).name
                target.write_bytes((ROOT / module).read_bytes())
                if module == "original/olson_grid/run_all.py":
                    (self.work / "grid_batches.py").write_bytes(
                        (ROOT / "original/grid_batches.py").read_bytes()
                    )
                here = Path.cwd()
                try:
                    runpy.run_path(str(target))
                    self.assertEqual(Path.cwd(), here)
                finally:
                    os.chdir(here)


if __name__ == "__main__":
    unittest.main()
