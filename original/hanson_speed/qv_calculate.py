"""Joint q-by-v posterior from the saved speed-sensitivity simulations.

No new expansion simulations are run. Continuous q is integrated analytically
per launch count. Uniform p and the emergence prior are integrated in mu=p*mu0.
The q=0 atom is kept separate. The node integrations and interpolation are defined below.
"""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import simpson
import analyze_speed as a

ROOT = Path(__file__).resolve().parent
OUT = ROOT
Q_EDGES = np.array([0., .1, .5, .9, .99, .999, .9999, .99999, .999999, .9999999, 1.])
V_EDGES = np.linspace(0, 1, 11)
NODES_PATH = OUT / 'q_interval_nodes.json'


def qfunction(k, lo, hi):
    """Return integral(q**k dq), first derivative, and g''/g, stably."""
    n = np.asarray(k, dtype=float) + 1.
    lb = np.log(hi)
    if lo == 0:
        logg = n*lb - np.log(n)
        dlog = lb - 1/n
        ddlog = 1/n**2
    else:
        d = -np.log(lo/hi)
        x = n*d
        logg = n*lb + np.log(-np.expm1(-x)) - np.log(n)
        # Series avoid subtracting nearly equal terms for very narrow q bins.
        small = x < .02
        xx = np.minimum(x, 700.)
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            z = np.exp(-xx)
            fminus1 = xx*z/(-np.expm1(-xx)) - 1
            second = (1 - xx**2*z/(-np.expm1(-xx))**2)/n**2
        fminus1 = np.where(small, -x/2 + x**2/12 - x**4/720 + x**6/30240, fminus1)
        second = np.where(small, d**2*(1/12 - x**2/240 + x**4/6048), second)
        dlog = lb + fminus1/n
        ddlog = second
    value = np.exp(np.maximum(logg, -745.))
    value = np.where(logg < -745., 0., value)
    return value, value*dlog, dlog**2 + ddlog


def poisson_bins(mu):
    mu = np.atleast_1d(mu)
    return np.column_stack([
        np.exp(-mu*(1-hi))*(-np.expm1(-mu*(hi-lo)))/mu
        for lo, hi in zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True)
    ])


def collect_nodes():
    if NODES_PATH.exists():
        return json.loads(NODES_PATH.read_text(encoding="utf-8"))
    rows = []
    for idx, j in enumerate(a.JOBS):
        path = ROOT / 'histories' / f"v{j['v']:.3f}_y{j['y']:.3f}.tsv"
        k = np.loadtxt(path, skiprows=1, usecols=0, ndmin=1)
        if not (len(k) == j['n']):
            raise ValueError("History length differs from the job count")
        k, count = np.unique(k[k > 0], return_counts=True)
        count = count.astype(float)
        plus = -np.expm1(-j['mu'])
        m = j['ek']/plus
        values, ratios, errors = [], [], []
        for lo, hi in zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True):
            base, deriv, _ = qfunction(m, lo, hi)
            gk, _, _ = qfunction(k, lo, hi)
            residual = np.maximum(gk-base-(k-m)*deriv, 0.)
            avg = np.dot(count, residual)/count.sum()
            cond = base+avg
            total = np.exp(-j['mu'])*(hi-lo)+plus*cond
            se = plus*np.sqrt(np.dot(count, (residual-avg)**2)/max(count.sum()-1, 1)/count.sum())
            values.append(float(total))
            ratios.append(float(cond/base) if base > 1e-250 else 1.)
            errors.append(float(se))
        rows.append(dict(v=j['v'], y=j['y'], mu=j['mu'], ek=j['ek'], n=j['n'],
                         values=values, ratio=ratios, se=errors))
        if (idx+1) % 100 == 0:
            print(f'Integrated q intervals at {idx+1}/{len(a.JOBS)} simulation nodes', flush=True)
    NODES_PATH.write_text(json.dumps(rows), encoding="utf-8")
    return rows


class BinKernels:
    def __init__(self, nodes, baseline_nodes, v, coarse=False, tail_coefficient=3.):
        rows = [r for r in nodes if r['v'] == v and (not coarse or np.isclose(r['y']*2, round(r['y']*2)))]
        self.v = v
        self.ref = a.Kernels(baseline_nodes, v, coarse=coarse, tail_coefficient=tail_coefficient)
        self.ys = np.array([r['y'] for r in rows])
        means = np.array([r['ek']/(-np.expm1(-r['mu'])) for r in rows])
        ratios = np.array([r['ratio'] for r in rows])
        self.curves, self.ends = [], []
        for i, (lo, hi) in enumerate(zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True)):
            good = qfunction(means, lo, hi)[0] > 1e-250
            self.curves.append(PchipInterpolator(self.ys[good], np.log(ratios[good, i])))
            self.ends.append(self.ys[good][-1])
        self.lowcorr = (np.array(rows[0]['values'])-poisson_bins(np.array([.1]))[0])/.01

    def __call__(self, y):
        y = np.atleast_1d(y)
        mu = 10**y
        plus = -np.expm1(-mu)
        p0 = np.exp(-mu)
        m = a.meanK(mu, self.v)/plus
        ref = self.ref(y)
        # Effective second-moment correction, matched to the validated total
        # uniform-q kernel; generalized to each q interval through g''/g.
        r0 = np.maximum((ref[:, 0]-p0)*(m+1)/plus-1, 0.)
        variance_factor = .5*r0*(m+1)**2
        cols = []
        for i, (lo, hi) in enumerate(zip(Q_EDGES[:-1], Q_EDGES[1:], strict=True)):
            base, _, curvature = qfunction(m, lo, hi)
            interp = np.exp(self.curves[i](np.clip(y, -1, self.ends[i])))
            tail = 1+variance_factor*curvature
            correction = np.where(y <= self.ends[i], interp, tail)
            cols.append(p0*(hi-lo)+plus*base*correction)
        values = np.column_stack(cols)
        small = y < -1
        values[small] = poisson_bins(mu[small])+mu[small, None]**2*self.lowcorr
        return np.maximum(values, 0.)


def calculate(nodes, baseline_nodes, order=16, coarse=False, tail_coefficient=3.):
    y, w = a.grid(order)
    mu = 10**y
    weights = np.e*a.LN10*w*mu
    speeds = np.r_[0., sorted(set(r['v'] for r in nodes))]
    by_prior = {name: [] for name in ['log_uniform', 'soft_cutoff']}
    zero = {}
    for v in speeds:
        f = poisson_bins(mu) if v == 0 else BinKernels(nodes, baseline_nodes, float(v), coarse, tail_coefficient)(y)
        for name in by_prior:
            ww = weights*a.tailmass(y, name)
            by_prior[name].append(ww@f)
            zero[name] = float(ww@np.exp(-mu))
    records, components = [], {}
    for name, curves in by_prior.items():
        curves = np.asarray(curves)
        interpolant = PchipInterpolator(speeds, curves, axis=0)
        bins = np.array([interpolant.integrate(lo, hi) for lo, hi in zip(V_EDGES[:-1], V_EDGES[1:], strict=True)])
        if not (np.all(bins >= 0.)):
            raise ValueError("Negative posterior bin")
        components[name] = dict(speeds=speeds.tolist(), q_bin_weights_by_speed=curves.tolist(),
                                speed_and_q_bin_weights=bins.tolist(), q_zero_weight=zero[name],
                                simpson_total=float(simpson(curves.sum(axis=1), x=speeds)))
        for label, eps in [('Uniform', 1.), ('A', .01), ('B', .001), ('C', .0001)]:
            atom = (1-eps)*zero[name]*np.diff(V_EDGES)
            mass = np.column_stack([atom, eps*bins])
            evidence = mass.sum()
            posterior = mass/evidence
            np.testing.assert_allclose(posterior.sum(), 1., rtol=0, atol=2e-15)
            records.append(dict(mu0_prior=name, q_prior=label, q_positive_prior_probability=eps,
                                joint_probabilities=posterior.tolist(), evidence=float(evidence),
                                P90=float(posterior[:, 4:].sum()), P_q_zero=float(posterior[:, 0].sum()),
                                v_bin_probabilities=posterior.sum(axis=1).tolist(),
                                q_bin_probabilities=posterior.sum(axis=0).tolist()))
    return dict(q_edges=Q_EDGES.tolist(), v_edges=V_EDGES.tolist(), records=records, components=components)


if __name__ == '__main__':
    nodes = collect_nodes()
    baseline = json.loads((ROOT/'node_results.json').read_text(encoding="utf-8"))
    result = calculate(nodes, baseline)
    existing = a.posterior(a.integrate(baseline))
    checks = []
    for r in result['records']:
        old = next(x for x in existing if x['v'] == 'uniform' and x['q_prior'] == r['q_prior'] and x['mu0_prior'] == r['mu0_prior'])
        checks.append(dict(mu0_prior=r['mu0_prior'], q_prior=r['q_prior'],
                           q90_percent=100*r['P90'], previous_q90_percent=100*old['P90'],
                           difference_percentage_points=100*(r['P90']-old['P90'])))
    result['checks_against_speed_table'] = checks
    (OUT/'qv_posterior_results.json').write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2), flush=True)
    print('Largest plotted bar (%)', max(100*np.max(r['joint_probabilities']) for r in result['records'] if r['q_prior'] != 'C'), flush=True)
