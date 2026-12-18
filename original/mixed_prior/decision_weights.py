"""Compare all matching civilizations with those that can or do launch independently."""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile

if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"

import numpy as np
from scipy.integrate import quad
from scipy.special import gammainc, ndtr
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"
SPATIAL = "spatial.exe" if os.name == "nt" else "spatial"
if __spec__ is not None and __spec__.parent:
    from .output_paths import check_output_file, output_directory
    from .model.geometry import prepare
    from .model.shapes import BY_KEY
else:
    from output_paths import check_output_file, output_directory
    from model.geometry import prepare
    from model.shapes import BY_KEY

SHAPES = ("hanson", "olson", "cook")
SOBOL_BITS = 52
EMERGENCE_PRIORS = ("log_uniform", "soft_cutoff_7")
MU_MIN, MU_MAX, MID = -1., 10., 7.  # Coordinates in log10(mu0)
LN10 = np.log(10.)

# Each entry contains the point mass at q=0 and the three continuous densities
# on [0,.9), [.9,.999), and [.999,1]. Endpoints of continuous ranges have zero mass.
Q_PRIORS = {
    "A": (.99, [.01, .01, .01]),
    "B": (.999, [.001, .001, .001]),
    "C": (.9999, [.0001, .0001, .0001]),
    "Uniform": (0., [1., 1., 1.]),
    "Proposed": (.5, [.49/.999, .49/.999, .01/.001]),
}


def primitive(z):
    return z*ndtr(z) + np.exp(-z*z/2)/np.sqrt(2*np.pi)


NORM = primitive(MID-MU_MIN) - primitive(MID-MU_MAX)


def prior_density(x, index):
    return (1/(MU_MAX-MU_MIN), ndtr(MID-x)/NORM)[index]


def tail_weights(mu):
    """Integrate out uniform p at fixed mu = mu0*p, with and without a launch factor p."""
    lower = np.clip(np.log10(mu), MU_MIN, MU_MAX)
    width = MU_MAX - MU_MIN
    count = np.array([
        (MU_MAX-lower)/width,
        (primitive(MID-lower)-primitive(MID-MU_MAX))/NORM,
    ])
    # launch = integral of (mu/10**x)*prior(x) dx from lower to MU_MAX.
    normal_term = np.exp(-LN10*MID + LN10**2/2)
    weighted_cdf = normal_term * (ndtr(MID-LN10-lower) - ndtr(MID-LN10-MU_MAX))
    launch = mu/LN10*np.array([
        (10.**-lower-10.**-MU_MAX)/width,
        (10.**-lower*ndtr(MID-lower) - 10.**-MU_MAX*ndtr(MID-MU_MAX)
         - weighted_cdf)/NORM,
    ])
    return count, launch


def all_grabby():
    # At q=0, matching the evidence implies no would-be launch in the past light cone.
    results = []
    for i in range(len(EMERGENCE_PRIORS)):
        count = quad(lambda x, i=i: prior_density(x,i)*(-np.expm1(-10.**x)), MU_MIN, MU_MAX)[0]
        launch = quad(lambda x, i=i: prior_density(x,i)*gammainc(2,10.**x)/10.**x,
                      MU_MIN, MU_MAX)[0]
        results.append([count, count, launch])  # all, outside, launches
    return np.array(results)


def simulate_batch(work, shape, batch, power, *, declining=False):
    draws = qmc.Sobol(7, scramble=True, bits=SOBOL_BITS, seed=489779+batch*39419).random_base2(power)
    result = subprocess.run(
        [str(work / SPATIAL), str(8748211+batch*279173), "uniform"],
        cwd=work/shape, input=draws.astype("<f8").tobytes(), stdout=subprocess.PIPE, check=True)
    data = np.frombuffer(result.stdout, dtype="<f8").reshape(-1,11)
    if not (data.shape[0] == len(draws) and np.isfinite(data).all()):
        raise ValueError("Incomplete or nonfinite sampler output")
    mu, empty, outside, loud_fraction = data[:,0], data[:,3], data[:,4], data[:,9]
    count_prior, launch_prior = tail_weights(mu)
    integrands = np.stack([count_prior*empty, count_prior*outside, launch_prior*outside], axis=1)
    # The sampler already accounts for its proposal under uniform q. A continuously
    # varying density must be applied to each draw before summing within q bins.
    if declining:
        integrands *= 2*loud_fraction
    bins = (loud_fraction>.1, (loud_fraction<=.1) & (loud_fraction>.001), loud_fraction<=.001)
    return np.stack([integrands[:,:,part].sum(axis=2)/len(draws) for part in bins], axis=-1)


FIELDS = ("high_q_given_evidence_pct", "inside_quiet_given_evidence_pct",
          "launch_given_evidence_pct", "high_q_given_outside_and_evidence_pct",
          "high_q_given_launch_and_evidence_pct", "zero_q_given_launch_and_evidence_pct")


def summarize_bins(bins, zero, point, density):
    weighted = bins * np.asarray(density)
    matching, outside, launch = weighted.sum(axis=-1) + point*zero
    if not np.all(np.array([matching, outside, launch]) > 0):
        raise ValueError("Cannot condition on a zero or invalid mixed-prior weight")
    high_matching, high_outside, high_launch = weighted[:,1:].sum(axis=-1)
    return 100*np.array([high_matching/matching, 1-outside/matching, launch/matching,
                         high_outside/outside, high_launch/launch, point*zero[2]/launch])


def output_names(declining):
    if declining:
        return "declining_results.csv", "declining_moments.npz"
    return "results.csv", "batch_moments.npz"


@contextmanager
def publication_lock(out):
    # Keep one stable file so concurrent runs lock the same inode. Closing the
    # handle releases the OS lock, including when a process exits unexpectedly.
    path = out / ".mixed-prior.lock"
    check_output_file(path)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prepare_replacement(staged, target):
    check_output_file(target)
    try:
        # Opening without truncation checks the same write access as the original writer.
        fd = os.open(target, os.O_WRONLY)
    except FileNotFoundError:
        return
    try:
        staged.chmod(os.fstat(fd).st_mode & 0o777)
    finally:
        os.close(fd)


def publish(stage, out, csv_name, moments_name):
    with publication_lock(out):
        csv_target = out / csv_name
        staged_csv = stage / csv_name
        prepare_replacement(staged_csv, csv_target)
        if moments_name is None:
            staged_csv.replace(csv_target)
            return
        archive = out / moments_name
        staged_archive = stage / moments_name
        prepare_replacement(staged_archive, archive)
        previous = stage / "previous.npz"
        if archive.exists():
            shutil.copy2(archive, previous)
        try:
            staged_archive.replace(archive)
            staged_csv.replace(csv_target)
        except BaseException:
            # Roll back only if the archive moved but the CSV is still staged.
            if not staged_archive.exists() and staged_csv.exists():
                if previous.exists():
                    previous.replace(archive)
                else:
                    archive.unlink()
            raise


def report(moments, out, *, declining=False, save_moments=False):
    zero = all_grabby()
    # In the declining run the moments already include the entire prior density.
    priors = {"Density 2(1-q)": (0., [1., 1., 1.])} if declining else Q_PRIORS
    rows = []
    for shape in SHAPES:
        a = moments[shape]
        if a.ndim != 4 or a.shape[1:] != (len(EMERGENCE_PRIORS), 3, 3):
            raise ValueError(f"{shape}: unexpected batch dimensions {a.shape}")
        batches = len(a)
        if batches < 2:
            raise ValueError(f"{shape}: at least two batches are required for standard errors")
        if a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError(f"{shape}: expected finite floating-point batch moments")
        summed = a.sum(axis=0)
        for i, prior in enumerate(EMERGENCE_PRIORS):
            for name,(point,density) in priors.items():
                args = (zero[i],point,density)
                values = summarize_bins(summed[i]/batches,*args)
                leave_one_out = np.array([summarize_bins((summed[i]-b[i])/(batches-1),*args)
                                          for b in a])
                errors = leave_one_out.std(axis=0, ddof=1)*(batches-1)/np.sqrt(batches)
                if not (np.all((values >= 0) & (values <= 100))):
                    raise ValueError("Decision percentage outside [0, 100]")
                if not np.isfinite(errors).all():
                    raise ValueError(f"{shape}, {prior}, {name}: nonfinite standard error")
                row = {"shape":shape, "mu0_prior":prior, "q_prior":name}
                row.update(zip(FIELDS, values, strict=True))
                row.update(zip((k+"_mc_se" for k in FIELDS), errors, strict=True))
                rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    csv_name, moments_name = output_names(declining)
    with tempfile.TemporaryDirectory(dir=out, prefix=".mixed-prior-") as tmp:
        stage = Path(tmp)
        with (stage / csv_name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        if save_moments:
            prefix = "declining_" if declining else ""
            np.savez_compressed(stage / moments_name, **{prefix+s:values for s,values in moments.items()})
        publish(stage, out, csv_name, moments_name if save_moments else None)
    return rows


def validate_weights():
    for mass,density in Q_PRIORS.values():
        np.testing.assert_allclose(mass+np.dot(density,[.9,.099,.001]),1.)
    for mu in (0.003, .1, 1., 100., 1.e7, 1.e9, 9.9e9, 1.e11):
        lower = max(MU_MIN,np.log10(mu))
        for i in range(len(EMERGENCE_PRIORS)):
            for power,values in enumerate(tail_weights(np.array([mu]))):
                check = (quad(lambda x, i=i, mu=mu, power=power: prior_density(x,i)*(mu/10.**x)**power,lower,MU_MAX)[0]
                         if lower<MU_MAX else 0.)
                np.testing.assert_allclose(values[i,0], check, rtol=3e-7, atol=1e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declining", action="store_true",
                        help="use density 2(1-q) and separate moments and results files")
    parser.add_argument("--from-moments", type=Path, nargs="?", const=True,
                        help="read saved moments, using the bundled file if no path is given")
    parser.add_argument("--out", type=Path, default=HERE / "outputs", help="directory for the new results")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--batches", type=int, default=96)
    parser.add_argument("--power", type=int, default=15)
    args = parser.parse_args()
    # Distinct array keys prevent mixing up the two archives even after renaming.
    prefix = "declining_" if args.declining else ""
    csv_name, filename = output_names(args.declining)
    outputs = [csv_name, ".mixed-prior.lock"]
    if not args.from_moments:
        outputs.append(filename)
    try:
        # A detached archive has its own inputs and can still recognize other checkouts.
        checkout = HERE.parent.parent
        root = checkout if (checkout / "analysis/scientific_outputs.txt").is_file() else HERE
        args.out = output_directory(args.out, *outputs, root=root, archived_default=HERE / "outputs")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    validate_weights()
    if args.from_moments:
        if args.from_moments is True:
            args.from_moments = HERE / filename
        try:
            with np.load(args.from_moments) as saved:
                moments = {s:saved[prefix+s] for s in SHAPES}
        except (OSError, KeyError, ValueError) as error:
            parser.error(f"{args.from_moments}: {error}")
    else:
        if args.workers<1 or args.batches<2:
            parser.error("Use at least one worker and two batches.")
        if not 1 <= args.power <= SOBOL_BITS:
            parser.error(f"Power must be between 1 and {SOBOL_BITS}.")
        args.out.mkdir(parents=True, exist_ok=True)
        requested = os.environ.get("CXX")
        candidates = (requested,) if requested else ("g++", "clang++", "c++")
        compiler = next((name for name in candidates if shutil.which(name)), None)
        if compiler is None:
            parser.error("The simulation needs a C++17 compiler. Set CXX to its executable path.")
        moments = {}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            subprocess.run([compiler,"-std=c++17","-O3","-ffp-contract=off",str(MODEL/"spatial.cpp"),
                            "-o",str(work / SPATIAL)],check=True)
            with ThreadPoolExecutor(max_workers=min(3,args.workers)) as pool:
                list(pool.map(lambda s: prepare(BY_KEY[s],work/s),SHAPES))
            # Load the Sobol direction numbers once at the workers' precision.
            qmc.Sobol(7, scramble=False, bits=SOBOL_BITS, seed=1)
            for shape in SHAPES:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    values=list(pool.map(lambda i, shape=shape: simulate_batch(
                        work, shape, i, args.power, declining=args.declining), range(args.batches)))
                moments[shape]=np.stack(values)
    try:
        report(moments, args.out, declining=args.declining, save_moments=not args.from_moments)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
