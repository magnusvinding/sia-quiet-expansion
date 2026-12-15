"""Cosmic time, transition clock, population densities, and scenario summaries."""
import argparse
from pathlib import Path
import numpy as np
from scipy.integrate import cumulative_simpson, simpson


def main():
    from rates import load_rate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--age-padding-gyr", type=float, default=.005,
                        help="Padding for elapsed-time histograms (default: original Cook run)")
    args = parser.parse_args()
    if not np.isfinite(args.age_padding_gyr) or args.age_padding_gyr < 0:
        parser.error("Age padding must be finite and nonnegative.")
    ROOT=Path(__file__).resolve().parent
    t,a,u,h,R,light,F,S,tau=load_rate()
    t0=t[-1]; B=tau*8
    H=simpson(h,x=t)
    # A moderately sized time grid suffices to tabulate smooth integrals and medians.
    sel=np.unique(np.r_[np.arange(0,len(t),4),len(t)-1])
    tt,bb,hh,ll=[x[sel] for x in (t,B,h,light)]
    gz=np.arange(-16.,10.00001,.004)
    D,CLAIMED,MED,FRAC,MAD_DENS=[],[],[],[],[]
    for group in np.array_split(gz,160):
        z=10.**group[:,None]
        surv=np.exp(-z*bb)
        ds=simpson(hh*surv,x=tt,axis=-1)
        cs=simpson(hh*(-np.expm1(-z*bb)),x=tt,axis=-1)
        cumulative=cumulative_simpson(ll*surv,x=tt,axis=-1,initial=0.)
        median=np.array([np.interp(a[-1]/2,a,tt) for a in cumulative])
        dens=np.array([np.interp(q,tt,row)/val for q,row,val in zip(median,ll*surv,cumulative[:,-1], strict=True)])
        D.extend(ds);CLAIMED.extend(cs);MED.extend(median);FRAC.extend(cumulative[:,-1]/S);MAD_DENS.extend(dens)
    age_max_gyr = max(8.8, float(t0-t[0]) + args.age_padding_gyr)
    np.savez(ROOT/'geometry.npz',t=t,u=u,F=F,B=B,S=S,H=H,gz=gz,age_max_gyr=age_max_gyr,
             D=D,claimed=CLAIMED,med=MED,f=FRAC,density_at_median=MAD_DENS)
    # Spatial simulation may use a new arbitrary speed per history. Arguments to the
    # neutral full-history simulator are in conformal distances multiplied by v.
    G=cumulative_simpson(h,x=t,initial=0.)/S
    np.c_[u, F, G/G[-1], B, t].astype('<f8').tofile(ROOT/'cell_geometry.bin')
    print('t0, S, int h dt, spatial density per mu',t0,S,H,G[-1])


if __name__ == "__main__":
    main()
