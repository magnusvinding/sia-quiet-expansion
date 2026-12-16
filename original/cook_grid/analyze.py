"""Estimate the fixed-speed, fixed-expansion-probability Cook results."""
import csv
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_simpson, simpson
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre
from scipy.stats import poisson

from rates import START, L, H, D, U, V, load_rate, raw_cook
from geometry import quiet_lower, fine_slab_bound, prepare_slices
from run import tasks
from run_first import FIRST_JOBS, read_first_batch

# A staged replay places the shared bounds beside this file.
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here if (here / "kernel_bounds.py").is_file() else here.parents[1] / "analysis"))
try:
    from kernel_bounds import bounded_bins
finally:
    sys.path.pop(0)

sys.path.insert(0, str(here if (here / "grid_batches.py").is_file() else here.parent))
try:
    from grid_batches import read_cook_shell
finally:
    sys.path.pop(0)

OUT=Path('results')
GRID=np.loadtxt('grid.txt', encoding='utf-8')
X=GRID[:,1]; MUS=GRID[:,2]; MEAN=GRID[:,3]
Q=np.array([0.,.0001,.01,.1,.5,.9,.99,.999,.9999,.99999,.999999,.9999999,1.])
EDGES=np.array([0.,.1,.5,.9,.99,.999,.9999,.99999,.999999,.9999999,1.])
EPS={'A':.01,'B':.001,'C':.0001,'Uniform':1.}
LN10=np.log(10.)


def write_table(name, rows):
    with (OUT/name).open('w',newline='', encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def samples(mode,ix,half):
    paths = [Path(f"runs/{mode}_{ix:03d}_{b:02d}.bin") for b in range(8 if mode == "grid" else 2)]
    if half is not None:
        paths=[path for i,path in enumerate(paths) if i%2==half]
    return np.concatenate([np.fromfile(p,dtype=np.int32) for p in paths])


def hist_fixed(half, single):
    shell=np.zeros((209,209))
    for b in ([0,1] if half is None else [half]):
        with open(f'runs/shell_{b}.csv', newline='', encoding='utf-8') as stream:
            z=read_cook_shell(stream,b)
        np.add.at(shell,(z[:,0],z[:,1]),z[:,2])
    # Axes are potential count N, accepted count K, and reached indicator J.
    prob=np.zeros((209,209,2))
    variance=np.zeros((209,len(Q)))
    powers=Q[:,None]**np.arange(209)
    prob[0,0,0]=1
    prob[1,1]=[1-V**3,V**3]
    for n in range(2,209):
        raw=samples('fixed',n,half)
        hist_in=np.bincount(raw[raw>=0],minlength=n+1)
        outside=(1-V**3)**n
        for j,(hist,pj) in enumerate(((shell[n],outside),(hist_in,1-outside))):
            p1=single[n,j]
            prob[n,1,j]=p1
            counts=hist[2:n+1]
            size=counts.sum()
            if size<2 or pj<p1:
                raise ValueError(f"Invalid fixed-count stratum N={n}, J={j}")
            prob[n,2:n+1,j]=(pj-p1)*counts/size

            # Only K >= 2 is sampled. The K = 1 mass and P(J | N) are known.
            # Estimate Var(mean(q^K)) within each independent (N,J) stratum.
            # Center first to avoid subtracting nearly equal moments near q = 1.
            freq=counts/size
            values=powers[:,2:n+1]
            centered=values-(values@freq)[:,None]
            variance[n]+=(pj-p1)**2 * ((centered**2)@freq)/(size-1)
    if not (np.max(np.abs(prob.sum(axis=(1,2))-1))<2e-12):
        raise ValueError("Fixed-count probabilities are not normalized")
    return prob,variance


def qkernel(k,lo,hi):
    """Integral of q^k over a q interval and derivative with respect to k."""
    n=np.asarray(k,dtype=float)+1.
    if not lo:
        value = hi**n / n
        return value, value * (np.log(hi) - 1 / n)
    # Use the log derivative and its small-x series near q=1.
    x = n * np.log1p((hi - lo) / lo)
    value = hi**n * (-np.expm1(-x)) / n
    z = np.minimum(x, 700.0)
    offset = np.where(
        x < 0.02, -x / 2 + x**2 / 12 - x**4 / 720 + x**6 / 30240, z / np.expm1(z) - 1
    )
    return value, value * (np.log(hi) + offset / n)


def log_pgf(k,mean,q):
    lq=np.log(q); ex=(k-mean)*lq
    if np.max(np.abs(ex))<4 and np.std(ex)<.95:
        r=np.expm1(ex)-ex
        cv=1+r.mean()
        return mean*lq+np.log(cv), r.std(ddof=1)/np.sqrt(len(k))/cv,'mean-controlled MC'
    ex=k*lq;center=ex.max();weights=np.exp(ex-center)
    rse=weights.std(ddof=1)/np.sqrt(len(k))/weights.mean()
    return center+np.log(weights.mean()),rse,'direct MC'


def first_source_estimate(index,mu,q):
    import pandas as pd
    records = pd.concat([read_first_batch(f"runs/first_{i:02d}_{b}.csv") for i, b in FIRST_JOBS if i == index])
    p=0.; variance=0.
    for _,g in records.groupby(['time_bin','radius_bin']):
        n=g['count'].to_numpy(); k=g.K.to_numpy(); count=n.sum()
        mass=g.stratum_mass.iloc[0]; vals=np.exp(k*np.log(q))
        m=np.average(vals,weights=n)
        p+=mass*m;variance+=mass**2*np.average((vals-m)**2,weights=n)/(count-1)
    surv=-np.expm1(-mu)
    total=np.exp(-mu)+surv*p
    return np.log(total),surv*np.sqrt(variance)/total


def posterior_nodes(half=None, details=False):
    with np.load(OUT/'one_source.npz') as data:
        single=data['mass']
    fixed,fixed_variance=hist_fixed(half,single)
    bins=list(zip(EDGES[:-1],EDGES[1:], strict=True))+[(0.,1.),(0.,.9)]
    indices=np.arange(209.)
    fixed_kernel=np.stack([qkernel(indices,lo,hi)[0] for lo,hi in bins],axis=1)
    node=[]; outside=[]; weight_rows=[]; diag=[]
    if details:
        with np.load(OUT/'coverage_enclosures.npz') as data:
            enc=dict(data)
        slabs=prepare_slices()
    for i,(lg,mu,mean) in enumerate(zip(X,MUS,MEAN, strict=True)):
        raw=samples('grid',i,half);k=np.where(raw>=0,raw,-1-raw)
        j=(raw>=0)
        if mu<=100:
            pn=poisson.pmf(indices,mu)
            mix=np.tensordot(pn,fixed,axes=(0,0))
            # Independent estimates combine with squared Poisson weights.
            fixed_se=np.sqrt((pn**2)@fixed_variance)
            pk=mix.sum(axis=1)
            kr=pk@fixed_kernel
            o=float(mix[:,0]@fixed_kernel[:,-2])
        else:
            kr=[]
            for lo,hi in bins:
                base,deriv=qkernel(mean,lo,hi)
                ker=qkernel(k,lo,hi)[0]
                # g is convex. Subtract its tangent, whose mean is known analytically.
                res=ker-base-(k-mean)*deriv
                kr.append(float(base+np.maximum(0,res).mean()))
            kr=np.array(kr)
            # The first high node still has accurately covered shell-Poisson
            # strata. At larger mu the unconditional outside probability alone
            # is already below 7e-18.
            if mu<200:
                pn=poisson.pmf(indices,(1-V**3)*mu)
                outside_n=fixed[:,:,0]/(1-V**3)**indices[:,None]
                cond=(pn@outside_n)@fixed_kernel[:,-2]/pn.sum()
            else:
                cond=kr[-2]
            o=float(np.exp(-mu*V**3)*cond)
        node.append(kr);outside.append(o)
        if not details: continue
        se=float(k.std(ddof=1)/np.sqrt(len(k)))
        diag.append(dict(log10_mu=lg,mu=mu,histories=len(k),mean_K_exact=mean,
                         mean_K_simulated=k.mean(),SE_mean_K=se,z_mean_K=(k.mean()-mean)/se,
                         sd_K=k.std(ddof=1),min_sample_K=k.min(),max_sample_K=k.max(),
                         reached_fraction_simulated=j.mean(),reached_fraction_exact=-np.expm1(-mu*V**3)))
        for iq,q in enumerate(Q):
            lb=quiet_lower(mu,q,enc)
            if q not in [0.,1.]: lb=min(lb,1-2e-15)
            upper=(1+np.log(mu)+fine_slab_bound(mu,q,slabs)) if q not in [0.,1.] else (1+np.log(mu)-(mu if q==0 else 0))
            if q==0 or q==1:
                logp=-mu if q==0 else 0.
                frac=0. if q==0 else -np.expm1(-mu/8)
                method='exact'; status='exact'; frac_method='exact';rse=0.
            elif mu<=100:
                powq=q**indices
                p=pk@powq;logp=np.log(p); frac=(mix[:,1]@powq)/p
                method='fixed-count strata with exact zero- and one-launch masses'
                rse=fixed_se[iq]/p;frac_method='stratified MC'
                if lb>.999:
                    frac=None;frac_method='coverage lower bound'
            else:
                logp,rse,method=log_pgf(k,mean,q)
                if 13<=i<=17 and q==.9:
                    logp,rse=first_source_estimate(i,mu,q)
                    method='first-origin stratified MC'
                if j.all() or lb>.999:
                    frac=None;frac_method='coverage lower bound'
                else:
                    frac=np.mean(np.exp(np.log(q)*k-logp)*j);frac_method='direct MC'
            logw=1+np.log(mu)+logp
            lowlogp=max(-mu*(1-q),mean*np.log(q) if q>0 else -mu)
            loglo=(1+np.log(mu)+lowlogp)/LN10
            if q not in (0.,1.):
                # Report bounds and sub-threshold weights first. The SE field
                # still records the precision of every numeric estimate.
                if upper<np.log(1e-4):
                    status='bounded below reporting threshold'
                elif logw<np.log(1e-4):
                    status='estimated below reporting threshold'
                else:
                    status='estimate' if rse<=.1 else 'rare-tail estimate; low precision'
            # If a rare tail has a rigorous upper bound below the reporting
            # threshold, publish the bound rather than spurious tiny digits.
            blank=status=='bounded below reporting threshold'
            w=np.exp(logw) if logw>-744 else 0.
            fw='' if frac is None or (blank and q not in (0.,1.)) else w*frac
            weight_rows.append(dict(log10_mu=lg,mu=mu,q=q,
                relative_SIA_weight='' if blank else w, log10_relative_weight='' if blank else logw/LN10,
                log10_relative_weight_lower_bound=loglo, log10_relative_weight_upper_bound=upper/LN10,
                empty_sky_probability='' if blank else np.exp(logp),
                relative_weight_inside=fw,conditional_quiet_probability='' if frac is None else frac,
                relative_inside_weight_interval_low_using_estimated_W='' if blank else w*lb,
                relative_inside_weight_interval_high_using_estimated_W='' if blank else w*(frac if method=='exact' else 1.),
                log10_relative_inside_weight_lower_bound=loglo+np.log10(lb) if lb else -np.inf,
                log10_relative_inside_weight_upper_bound=upper/LN10 if q else -np.inf,
                conditional_quiet_probability_lower_bound=lb,conditional_method=frac_method,
                relative_MC_SE='' if blank else rse,weight_method=method,weight_status=status))
    if details:
        write_table('weights_and_territory.csv',weight_rows);write_table('launch_simulation_checks.csv',diag)
    # Keep one row per N for integration between grid points. The last two
    # columns integrate all q and q <= 0.9 independently of the ten bins.
    by_count = fixed.sum(axis=2) @ fixed_kernel
    outside_by_count = fixed[:, :, 0] @ fixed_kernel[:, -2]
    return np.array(node), np.array(outside), by_count, outside_by_count


@cache
def launch_means(abundances):
    """Integrate the surviving potential launches in cosmic time at each quadrature node."""
    t, _, _, _, _, measure, _, volume, tau = load_rate()
    # The 8,192 uniform time intervals reproduce the full 65,536-interval
    # means to within 2e-11 relative error over the abundance range.
    t, measure, tau = t[::8], measure[::8], tau[::8]
    mu = np.array(abundances)
    result = np.empty_like(mu)
    for start in range(0, len(mu), 32):
        block = slice(start, start + 32)
        density = measure * np.exp(-mu[block, None] * tau)
        result[block] = mu[block] * simpson(density, x=t, axis=1) / volume
    result.setflags(write=False)
    return result


def integrate(nodes, outside, by_count, outside_by_count, mask=None):
    if mask is None:mask=np.ones(len(X),dtype=bool)
    grid=X[mask]; n=nodes[mask]
    # The last two columns integrate [0,1] and [0,0.9] directly from K.
    # Keep both separate from the bin fractions for the closure check.
    def approx(y):return PchipInterpolator(grid,np.log(np.maximum(1e-300,y)),axis=0)
    fractions = approx(n[:, :-2] / n[:, [-2]])
    aggregates = approx(n[:, -2:])
    # Factor out the exactly known probability of an unreached location.
    valid=X<=2.25
    mf=mask&valid
    cout=PchipInterpolator(X[mf],np.log(outside[mf])+MUS[mf]*V**3)
    def cond(ys):
        highx=X[mf][-1]; r=cout(np.minimum(ys,highx))
        return np.clip(np.exp(r),0,1)
    # Refine the abundance integration independently of the fitted grid,
    # including when every other simulation node is withheld.
    fine = np.r_[np.arange(2, 8, .0625), np.arange(8, 10, .03125)]
    z,w=roots_legendre(24); edges=np.unique(np.r_[grid,np.arange(-1.,11.),fine])
    y=((edges[1:,None]+edges[:-1,None])/2+(edges[1:,None]-edges[:-1,None])*z/2).ravel()
    dy=((edges[1:,None]-edges[:-1,None])*w/2).ravel(); mu=10**y
    # Mix N=0,...,208 directly at each low-abundance quadrature point,
    # including in half-sample and coarse-grid checks. Use the interpolators
    # only where the omitted Poisson tail can no longer be neglected.
    direct = mu <= 100
    pn = poisson.pmf(np.arange(len(by_count)), mu[direct, None])
    mixed = pn @ by_count
    integrals = np.empty((len(mu), len(EDGES) - 1))
    integrals[direct] = mixed[:, :-2]
    high_y = y[~direct]
    unbinned = np.empty((len(mu), 2))
    unbinned[direct] = mixed[:, -2:]
    unbinned[~direct] = np.exp(aggregates(high_y))
    frac = np.exp(fractions(high_y))
    frac /= frac.sum(axis=1)[:, None]
    integrals[~direct] = unbinned[~direct, :1] * frac
    unreached = np.empty_like(mu)
    unreached[direct] = pn @ outside_by_count
    unreached[~direct] = np.exp(-mu[~direct] * V**3) * cond(high_y)
    # The 24-point quadrature uses the same physical bounds as analysis/fixed.py.
    bins = bounded_bins(integrals, mu, launch_means(tuple(mu)), EDGES)
    # This script also runs in isolation. Verification matches these cells
    # by both bin edges against the independently integrated 32-point table.
    unresolved_from = {0.1: 1, 0.5: 3, 0.9: 4, 0.99: 8}
    out=[]; joint=[]
    for prior,shape in [('Log-uniform',np.ones_like(y)),('Soft cutoff',ndtr(7-y))]:
        wt=dy*shape*mu
        atom=wt*np.exp(-mu); us=wt*bins.sum(axis=1); weight_out=wt*unreached
        all_u, za = us.sum(), atom.sum()
        whole, low = wt @ unbinned
        for name,eps in EPS.items():
            norm=(1-eps)*za+eps*all_u
            # Use a separate denominator too, so errors in the adjusted bin
            # total cannot silently rescale both posterior estimates.
            high_unbinned = eps * (whole - low) / ((1 - eps) * za + eps * whole)
            inside = eps * (all_u - weight_out.sum()) / norm
            probs=[]
            for l,r in zip(range(-1,10),range(0,11), strict=True):
                use=(y>=l)&(y<r)
                weights=np.r_[(1-eps)*atom[use].sum(),eps*np.sum(wt[use,None]*bins[use],axis=0)]/norm
                probs.append(weights)
                for b,val in enumerate(weights):
                    unresolved = b > 0 and l >= unresolved_from.get(EDGES[b], 11)
                    joint.append(dict(mu_prior=prior,q_prior=name,log10_mu_lo=l,log10_mu_hi=r,
                        q_bin='zero_atom' if b==0 else 'continuous',q_lo=0. if b==0 else EDGES[b-1],
                        q_hi=0. if b==0 else EDGES[b],posterior_probability=None if unresolved else val,
                        unresolved=unresolved))
            probs=np.array(probs); mxr,mxc=np.unravel_index(np.argmax(probs),probs.shape)
            phibins=probs[:,4:].sum()
            if not (abs(probs.sum()-1)<1e-9):
                raise ValueError("Posterior bins are not normalized")
            out.append(dict(mu_prior=prior,q_prior=name,prior_continuous_mass=eps,
                Pr_q_ge_90=phibins,Pr_inside_quiet=inside,Pr_q_zero=(1-eps)*za/norm,
                Pr_no_origin=za/norm,Pr_no_origin_with_positive_q=eps*za/norm,
                Pr_unreached_with_quiet_origins=1-za/norm-inside,Pr_our_civilization_can_expand=1-inside,
                Pr_mu_ge_1e9=probs[-1].sum(),conditional_uniform_q_weight_vs_all_grabby=all_u/za,
                marginal_weight_vs_all_grabby=norm/za,modal_log10_mu_lo=mxr-1,
                modal_q_low=0. if mxc==0 else EDGES[mxc-1],
                modal_q_high=0. if mxc==0 else EDGES[mxc],modal_bin_probability=probs[mxr,mxc],
                independent_q_bin_closure=phibins - high_unbinned))
    return out,joint


def demographic():
    t,a,u,h,R,m,F,S,tau=load_rate()
    amount=simpson(h,x=t);mw=173000.
    potential=PchipInterpolator(t,F)
    exposure=PchipInterpolator(t,tau)
    without_blocking=brentq(lambda x:potential(x)-.5,t[0],t[-1],xtol=2e-14)
    out=[]
    for (_,lg,mu,K,*_) in GRID:
        survival=np.exp(-mu*tau); A=mu/S
        f=m*survival
        cumul=cumulative_simpson(f,x=t,initial=0)
        accepted=PchipInterpolator(t,cumul)
        median=brentq(lambda x, curve=accepted, total=cumul[-1]:curve(x)-.5*total,t[0],t[-1],xtol=2e-14)
        actual=A*simpson(h*survival,x=t)
        later=A*simpson(h*(-np.expm1(-mu*tau)),x=t)/actual
        covered=-np.expm1(-mu/8); mass=mw*covered/actual
        first_quantile=-np.log1p(-.5*(-np.expm1(-mu)))/mu
        first=brentq(lambda x, target=first_quantile:potential(x)-target,t[0],t[-1],xtol=2e-14)
        out.append(dict(log10_mu=lg,mu=mu,A_per_Gly3_Gyr=A,mean_K=K,median_PLC_launch_Gyr=median,
            median_first_PLC_launch_given_any_Gyr=first,space_claimed_fraction=covered,
            surviving_origin_density_per_Gly3=actual,mean_subsequent_civilizations_per_quiet_territory=later,
            stellar_mass_per_territory_Milky_Way_equivalents=mass,
            underlying_civilizations_per_Milky_Way_stellar_mass=A*amount/mw,
            median_would_be_PLC_launch_without_blocking_Gyr=without_blocking,
            median_first_delay_after_5_Myr=(first-START)*1000,median_actual_delay_after_5_Myr=(median-START)*1000,
            claimed_at_median_actual_launch=-np.expm1(-mu*exposure(median)),
            would_be_PLC_launches_by_median_actual_launch=mu*potential(median),
            share_of_would_be_PLC_launches_blocked=1-K/mu))
    write_table('unconditional_launch_and_territory_statistics.csv',out)
    timegrid=np.unique(np.r_[np.arange(0,t[-1],.025),4.99999,5.,5+np.geomspace(1e-6,1.,97),t[-1]])
    vals=raw_cook(timegrid)/raw_cook(t[-1]); vals[timegrid<=START]=0.
    write_table('emergence_shape.csv',[dict(time_Gyr=tt,h=hh) for tt,hh in zip(timegrid,vals, strict=True)])
    return out


def main():
    for mode,i,n,b,_ in tasks():
        path=Path(f'runs/{mode}_{i:03d}_{b:02d}.bin')
        if not path.exists() or path.stat().st_size!=4*n:raise RuntimeError(f'Missing batch {path}')
    raw, outs, by_count, outside_by_count = posterior_nodes(details=True)
    np.savez_compressed(OUT/'posterior_kernels.npz', nodes=raw, outside=outs, x=X, by_count=by_count)
    summary,joint=integrate(raw, outs, by_count, outside_by_count)
    write_table('posterior_joint_bins.csv',joint)
    alt=[integrate(*posterior_nodes(half))[0] for half in [0,1]]
    halfmask=np.arange(len(X))%2==0
    coarser,_=integrate(raw, outs, by_count, outside_by_count, halfmask)
    for i,row in enumerate(summary):
        for key in ['Pr_q_ge_90','Pr_inside_quiet']:
            row[key+'_half_sample_diff_pp']=100*abs(alt[0][i][key]-alt[1][i][key])
            row[key+'_coarser_grid_diff_pp']=100*abs(coarser[i][key]-row[key])
    write_table('posterior_summary.csv',summary)
    demographic()
    t,a,u,h,R,m,F,S,tau=load_rate()
    other=load_rate(32769)
    def count_rows(path, column):
        with path.open(newline="", encoding="utf-8") as stream:
            return sum(int(row[column]) for row in csv.DictReader(stream))

    with np.load(OUT / "one_source.npz") as data:
        source_grid = np.stack(list(data.values()))
    checks=dict(p=1.,v=.5,n=2,H_Gyr=H,d_Gyr=D,Lmax_Gyr=L,u=U,t0_Gyr=t[-1],mu_per_A=S,
        evolution_begins='max(planet_birth_Gyr,5)', survival_age='actual planetary age',absolute_onset_Gyr=START,
        mu_per_A_grid_refinement_diff=S-other[7],h_5_right=h[0],h_8=np.interp(8,t,h),
        h_10=np.interp(10,t,h),h_12=np.interp(12,t,h),tau_t0=tau[-1],
        direct_histories=sum(n for mode,_,n,_,_ in tasks() if mode=='grid'),
        fixed_N_histories=sum(n for mode,_,n,_,_ in tasks() if mode=='fixed'),
        conditional_shell_histories=sum(count_rows(Path(f"runs/shell_{b}.csv"), "histories") for b in (0, 1)),
        first_origin_histories=sum(count_rows(Path(f"runs/first_{i:02d}_{b}.csv"), "count") for i, b in FIRST_JOBS),
        max_abs_single_source_grid_diff=np.max(np.abs(np.diff(source_grid, axis=0))),
        rare_time_truncation_abs_relative_weight_bound=np.e*1e20*np.exp(-75),
        max_low_mu_truncated_Poisson_tail=poisson.sf(208,100))
    (OUT/'model_checks.json').write_text(json.dumps(checks,indent=2), encoding="utf-8")
    for rr in summary:
        print(rr['mu_prior'],rr['q_prior'],*(round(100*rr[k],5) for k in ['Pr_q_ge_90','Pr_inside_quiet','Pr_q_zero']),
              'half diff',rr['Pr_q_ge_90_half_sample_diff_pp'],'grid diff', rr['Pr_q_ge_90_coarser_grid_diff_pp'])
    print(checks)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
