"""Check small-q occupancy from the retained first-origin and tempered histories."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp


def normalizer_nodes(path, pattern):
    series=[np.loadtxt(f,skiprows=1) for f in sorted(path.glob(pattern))]
    # Pilots used adaptive schedules at mu=100. Combine at common log-q via
    # interpolation, taking the arithmetic mean of the normalizers.
    grid=np.unique(np.concatenate([np.log(s[:,1]) for s in series]))
    grid=grid[(grid>=max(np.log(s[-1,1]) for s in series))&(grid<=0)]
    logs=[np.interp(grid,np.log(s[::-1,1]),s[::-1,2]) for s in series]
    return grid,logsumexp(logs,axis=0)-np.log(len(series))


def checks(path,output):
    hist=np.load(path/"history_summaries.npz")
    intervals=[.0001,.01,.05,.1,.5,.9,.99,1.]
    records=[]
    for mu in (100.,1000.,10000.):
        label=int(mu)
        x,ls=normalizer_nodes(path,"prod100_*.tsv" if mu==100 else f"fixed{label}_*.tsv")
        # Very closely spaced adaptive knots can generate a noisy slope in
        # extrapolation. For q below the last simulated temperature, use the
        # wider, prespecified q=.01 to .05 secant.
        first,second=np.log([.01,.05])
        slope=(np.interp(second,x,ls)-np.interp(first,x,ls))/(second-first)
        log1=np.interp(first,x,ls)
        files=sorted(path.glob("prod100_*.tsv" if mu==100 else f"fixed{label}_*.tsv"))
        # At beta=-log(q), the tilted mean of K is the derivative of log S
        # in log q. Its tangent is a second lower estimate below the final q.
        final=np.array([np.loadtxt(f,skiprows=1)[-1] for f in files])
        lognorm=logsumexp(final[:,2])
        tilted_mean=np.dot(np.exp(final[:,2]-lognorm),final[:,3])
        slope=min(slope,tilted_mean)
        if mu==1000:
            bx,lb=normalizer_nodes(path,"shell1000.tsv")
        if mu==100:
            # Direct unoccupied histories sampled under an unoccupied-cone proposal.
            # At small q, the zero-origin contribution is analytic.
            def shell(logq):
                k,_,_,n,w,_=hist["shell100low" if logq<np.log(.16) else "shell100half"].T
                if logq>=np.log(.65):
                    k,_,n=hist["shell100high"].T
                    return -mu/8+logsumexp(np.log(n)+k*logq)-np.log(n.sum())
                return np.logaddexp(-mu,logsumexp(np.log(w)+k*logq)-np.log(n.sum()))
        elif mu==1000:
            def shell(logq):
                i=min(len(bx)-1,np.searchsorted(bx,logq))
                return lb[i]
        else:
            def shell(logq):
                return -mu/8
        for a,b in zip(intervals[:-1],intervals[1:]):
            bounds=[]
            pts=np.linspace(np.log(a),np.log(b),129)
            for lo,hi in zip(pts[:-1],pts[1:]):
                # Use monotonicity across the small interval. All inputs except
                # the analytic void weight are finite-sample estimates.
                lower=log1+(lo-first)*slope if lo<first else ls[max(0,np.searchsorted(x,lo,side="right")-1)]
                bounds.append(min(0.,shell(hi)-lower))
            u=max(bounds)
            records.append([label,a,b,u,-np.expm1(u)])
    estimates = pd.DataFrame(records, columns=[
        "mu", "q_min", "q_max", "ln_outside_probability_upper_estimate", "inside_probability_lower_estimate"
    ])
    estimates.to_csv(output / "hanson_small_q_checks.csv", index=False)
    return estimates


def high_abundance(output):
    """Independent change-of-measure bound for the high-mu occupancy statement.

    Use a proposal that changes the candidate intensity only where a launch
    would be accepted. Its accepted process has the same law as a deterministic
    time-scaled candidate rate m(t)*lambda at all locations. For the latter
    law the probability of remaining unreached is an analytic Poisson void.
    Jensen/change of measure gives -log E[q^K] <= E[-K log q + log(dQ/dP)].
    The conditional intensity entropy adds m*log(m)-m+1 per base intensity
    while unreached. The outside numerator never exceeds exp(-mu*v^3).
    Holding q and the proposal fixed, the cost divided by mu decreases
    with mu: its integrand is a positive factor times exp(-mu*cone).
    A negative log bound at mu=50,000 thus extends to every larger mu.
    Increasing q also improves the bound, since q^K increases there.
    """
    from common import cosmology
    from scipy.integrate import cumulative_trapezoid, simpson
    from scipy.interpolate import PchipInterpolator
    _,time,eta=cosmology(65537)
    q=.0001
    def integrate(mu,resolution):
        # Split at the only jump so each quadrature sees a smooth integrand.
        onset,split=5.,5.47
        left=np.linspace(onset,split,resolution//4+1)
        right=np.linspace(split,time[-1],resolution+1)
        t=np.r_[left,right[1:]]
        z=PchipInterpolator(time,eta)(t)
        r=eta[-1]-z
        z=z-z[0]
        h=((t-onset)/(time[-1]-onset))**5
        f=h*r**3
        cut=len(left)-1
        S=simpson(f[:cut+1],x=left)+simpson(f[cut:],x=right)
        moment=[]
        for j in range(4):
            a=cumulative_trapezoid(1300*h[:cut+1]*z[:cut+1]**j,left,initial=0.)
            b=cumulative_trapezoid(.003*h[cut:]*z[cut:]**j,right,initial=0.)+a[-1]
            moment.append(np.r_[a,b[1:]])
        cone=np.maximum(0,(z**3*moment[0]-3*z*z*moment[1]+3*z*moment[2]-moment[3])/(8*S))
        u=f*np.exp(-mu*cone)/S
        def factor(m):
            return m*np.log(m/q)-m+1
        cost=mu*(factor(1300)*simpson(u[:cut+1],x=left)+factor(.003)*simpson(u[cut:],x=right))
        return cost-mu/8
    rows=[]
    for mu in (5e4,1e5,1e6,1e7,1e8,1e9,1e10):
        coarse,fine=(integrate(mu,n) for n in (4096,16384))
        rows.append((mu,q,fine,abs(fine-coarse)))
    pd.DataFrame(rows,columns=["mu","q_min","ln_outside_probability_upper","absolute_quadrature_change"]).to_csv(
        output/"hanson_high_abundance_occupancy_bound.csv",index=False)
