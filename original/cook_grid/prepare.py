import numpy as np
from scipy.integrate import simpson


def main():
    from rates import load_rate
    t,a,u,h,R,m,F,S,tau=load_rate()
    grid=np.r_[np.arange(-1,8+.001,.25),np.arange(8.125,10+.001,.125)]
    rows=[]
    for i,lg in enumerate(grid):
        mu=10**lg
        K=mu/S*simpson(m*np.exp(-mu*tau),x=t)
        # Beyond cut the expected number of missed launches is bounded by mu e^-75.
        cut_t=np.interp(75/mu,tau,t)
        Fcut=np.interp(cut_t,t,F)
        # Scale splitting and spatial binning to the region where actual launches occur.
        med_w=m*np.exp(-mu*tau)
        im=np.searchsorted(np.cumsum(med_w),np.sum(med_w)/2)
        cell=np.cbrt(4*np.pi/3*R[im]**3/max(1.,K))
        rows.append((i,lg,mu,K,Fcut,cell))
    np.savetxt('grid.txt',rows,fmt=['%i','%.8f','%.17g','%.16g','%.17g','%.16g'])
    from scipy.interpolate import PchipInterpolator
    from scipy.integrate import cumulative_simpson
    B=512
    # Quantiles of both the observer cone process (F) and the spatially homogeneous local rate (G).
    # The right half is looked up in survival probability to resolve the present endpoint.
    s=.5*u
    G=cumulative_simpson(h,x=t,initial=0)/S
    pq=np.concatenate([np.ldexp(1+np.arange(B)/B,e) for e in range(-72,-1)]+[np.array([.5])])
    extra=[]
    for c,density in [(F,m),(G/G[-1],h)]:
        surv=cumulative_simpson(density[::-1],x=-t[::-1],initial=0)[::-1]
        surv=surv/surv[0]
        for x,y in ((c,s),(surv[::-1],s[::-1])):
            keep=np.r_[True,np.diff(x)>0]
            extra.append(PchipInterpolator(x[keep],y[keep])(pq))
    forward_s=np.linspace(0.,s[-1],len(s))
    forward_G=PchipInterpolator(s,G/G[-1])(forward_s)
    np.r_[R[0],s[-1],G[-1],len(forward_s),*extra,forward_G].astype('float64').tofile('inverse.bin')
    split=np.interp(2.0/(10**grid),tau,t)
    stops=np.interp(75.0/(10**grid),tau,t)
    np.savetxt('split.txt',np.c_[np.interp(split,t,F),np.interp(split,t,s),np.interp(split,t,G/G[-1]),np.interp(stops,t,s)],fmt='%.17g')


if __name__ == "__main__":
    main()
