"""Regression tests for the public commands. All changes are made in temporary directories."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "replication_results"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class ReplicationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.out = self.work / "results"

    def run_script(self, script, *args, succeeds=True):
        result = subprocess.run([sys.executable, ROOT / script, *args], cwd=self.work,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode == 0, succeeds, result.stdout)
        return result.stdout

    def copy_results(self):
        shutil.copytree(RESULTS, self.out, ignore=shutil.ignore_patterns("figures"))

    def change(self, table, column, value, **keys):
        path = self.out / (table + ".csv")
        rows = read_rows(path)
        matches = [r for r in rows if all(r[k] == v for k, v in keys.items())]
        self.assertEqual(len(matches), 1)
        matches[0][column] = value
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def verify(self, succeeds):
        output = self.run_script("reproduce.py", "--verify-only", "--out", self.out, succeeds=succeeds)
        summary = read_rows(self.out / "verification_summary.csv")
        self.assertEqual(all(r["passed"] == r["values_checked"] for r in summary), succeeds, output)
        return output

    def test_included_results_pass(self):
        self.copy_results()
        self.verify(True)

    def test_weak_high_abundance_bound_fails(self):
        self.copy_results()
        # A negative log bound alone permits almost all observers to be outside.
        self.change("hanson_high_abundance_occupancy_bound", "ln_outside_probability_upper",
                    "-0.01", mu="50000.0")
        self.assertIn("P(outside) < 1e-9", self.verify(False))

    def test_corrupted_probabilities_paths_and_realized_percentiles_fail(self):
        self.copy_results()
        prior = dict(shape="hanson", mu0_prior="Log-uniform", q_prior="A")
        self.change("fixed_headlines", "q_ge_90_percent", "0", p="1", **prior)
        self.change("full_headlines", "high_q_and_inside_given_evidence_pct", "0", **prior)
        self.change("benchmark_speed", "q_ge_90_percent", "0",
                    shape="olson", mu0_prior="Log-uniform", q_prior="A", speed="0.5")
        self.change("path_weights", "relative_weight", "1",
                    shape="cook", mu0_prior="Soft cutoff", available_paths="both")
        self.change("hanson_conditional_full", "median", "100000", mu0_prior="Log-uniform", panel="2")
        self.change("hanson_conditional_full", "median", "6.5", mu0_prior="Soft cutoff", panel="3")
        self.verify(False)
        failures = {r["calculation"]: int(r["values_checked"]) - int(r["passed"])
                    for r in read_rows(self.out / "verification.csv")}
        for section in ("Fixed speed q_ge_90_percent", "Full posterior high_q_and_inside_given_evidence_pct",
                        "Olson speed 0.5", "Relative weights of all four paths"):
            self.assertEqual(failures[section], 1)
        self.assertEqual(failures["hanson realized launch counts and dates"], 2)

    def test_truncation_duplicate_and_missing_table_clear_old_success(self):
        self.copy_results()
        path = self.out / "path_weights.csv"
        lines = path.read_text().splitlines(keepends=True)
        for defect, contents in [("truncated", lines[:2]), ("duplicate", lines[:-1] + [lines[1]]),
                                 ("missing", None)]:
            with self.subTest(defect=defect):
                for report in ("verification.csv", "verification_summary.csv"):
                    shutil.copyfile(RESULTS / report, self.out / report)
                if contents is None:
                    path.unlink()
                else:
                    path.write_text("".join(contents))
                self.assertIn(path.name, self.verify(False))
                self.assertFalse((self.out / "verification.csv").exists())

    def test_cook_fixed_count_uncertainty(self):
        rows = read_rows(RESULTS / "cook_point_weights.csv")
        fixed = {(float(r["mu"]), float(r["q"])): float(r["relative_MC_SE"]) for r in rows
                 if r["weight_method"].startswith("fixed-count") and r["relative_SIA_weight"]}
        self.assertEqual(len(fixed), 131)
        self.assertTrue(all(se > 0 for se in fixed.values()))
        # Independent propagation from the two sets of archived count histograms.
        self.assertAlmostEqual(fixed[100., .9], .002728932068956098, places=14)
        self.assertAlmostEqual(fixed[100., .99], .0002114489366084321, places=14)
        self.assertEqual([(round(mu, 2), q) for (mu, q), se in fixed.items() if se > .1], [(56.23, .5)])

        self.copy_results()
        self.change("cook_point_weights", "relative_MC_SE", "", mu="100.0", q="0.9")
        self.assertIn("relative_MC_SE", self.verify(False))

    def test_archived_generators_keep_bundled_files_separate(self):
        for name in ("hanson_production", "hanson_surface", "olson_grid", "olson_surface", "mixed_prior"):
            shutil.copytree(ROOT / "original" / name, self.work / name,
                            ignore=shutil.ignore_patterns("outputs", "__pycache__"))
        cases = [
            ("hanson_surface", "build_data.py", (), "continuous_weights.npz"),
            ("olson_surface", "build_grid.py", (), "continuous_work/continuous_weights.npz"),
            ("mixed_prior", "decision_weights.py", ("--from-moments",), "results.csv"),
        ]
        for name, script, args, bundled in cases:
            with self.subTest(script=script):
                directory = self.work / name
                original = directory / bundled
                # A stale bundled file must neither be read for validation nor overwritten.
                original.write_bytes(b"sentinel")
                self.run_script(directory / script, *args)
                self.assertEqual(original.read_bytes(), b"sentinel")
                self.assertGreater((directory / "outputs" / original.name).stat().st_size, 0)
                self.run_script(directory / script, *args, "--out", original.parent, succeeds=False)
                self.assertEqual(original.read_bytes(), b"sentinel")

    def test_hanson_sampler_requires_complete_birth_lookup(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("The optional Hanson sampler requires an OpenMP compiler")
        exe = self.work / "stratify_radiation"
        probe = subprocess.run([compiler, "-fopenmp", "-x", "c++", "-", "-o", str(exe)],
                               input=b"#include <omp.h>\nint main() { return 0; }", capture_output=True)
        if probe.returncode:
            self.skipTest("OpenMP is unavailable")
        source = ROOT / "original/hanson_tables/stratify_radiation.cpp"
        subprocess.run([compiler, "-std=c++17", "-fopenmp", str(source), "-o", str(exe)], check=True)
        lookup = self.work / "birth_lookup.txt"
        args = [str(exe), str(lookup), "20", "2026111701", "3"]
        valid = "3 8\n0 2\n1 1\n2 0\n"
        for contents in (None, "", "3 8\n0 2\n1 1\n", valid.replace("3 8", "3 4"),
                         valid.replace("1 1", "1 0"), valid + "2 0\n"):
            with self.subTest(contents=contents):
                if contents is not None:
                    lookup.write_text(contents)
                run = subprocess.run(args, capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(lookup.name, run.stderr)
                self.assertEqual(run.stdout, "")
        lookup.write_text(valid)
        result = json.loads(subprocess.check_output(args))
        self.assertEqual([sum(row) for row in result["hist"]], [20] * 4)

    def test_incomplete_hanson_histories_preserve_saved_results(self):
        source = ROOT / "original/hanson_speed"
        for name in ("analyze_speed.py", "jobs.json", "outside_jobs.json", "mean_geometry.npz",
                     "node_results.json"):
            shutil.copyfile(source / name, self.work / name)
        first = json.loads((self.work / "jobs.json").read_text())[0]
        history = self.work / "histories" / f"v{first['v']:.3f}_y{first['y']:.3f}.tsv"
        history.parent.mkdir()
        for defect in ("missing", "partial", "wrong columns"):
            with self.subTest(defect=defect):
                if defect == "partial":
                    history.write_text("K\tJ\tN\n1\t0\t1\n")
                elif defect == "wrong columns":
                    history.write_text("N\tJ\tK\n1\t0\t1\n")
                output = self.run_script(self.work / "analyze_speed.py", succeeds=False)
                self.assertIn(history.name, output)
                self.assertEqual((self.work / "node_results.json").read_bytes(),
                                 (source / "node_results.json").read_bytes())
                self.assertFalse((self.work / "integrated_results.json").exists())

    def test_cook_requires_explicit_cache_but_default_still_works(self):
        script = "analysis/rebuild_full.py"
        cache = self.work / "cache"
        for defect in ("missing", "incomplete"):
            with self.subTest(defect=defect):
                if defect == "incomplete":
                    (cache / "cook").mkdir(parents=True)
                output = self.run_script(script, "cook", "--cache", cache, "--out", self.out, succeeds=False)
                self.assertIn("summary.npz", output)
                self.assertFalse(self.out.exists())
        source = ROOT / "data/full/cook"
        if not source.exists():
            source = ROOT / "original/full_posterior"
        self.assertIn(str(source), self.run_script(script, "cook", "--out", self.out))
        for name in ("geometry.npz", "summary.npz", "quantile_jobs.csv", "spatial_draws.txt"):
            shutil.copyfile(source / name, cache / "cook" / name)
        log = self.run_script(script, "cook", "--cache", cache, "--out", self.work / "explicit")
        self.assertIn(str(cache.resolve() / "cook"), log)
        for name in ("cook_conditional_full.csv", "cook_full_outcomes.csv"):
            self.assertEqual((self.out / name).read_bytes(), (self.work / "explicit" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
