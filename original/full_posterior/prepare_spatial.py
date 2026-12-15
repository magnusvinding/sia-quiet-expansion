"""Create the two inverse time distributions used for dense spatial histories."""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import cumulative_simpson


def main():
    from rates import load_rate
    ROOT=Path(__file__).resolve().parent
    t,a,u,h,R,measure,F,S,tau=load_rate()
    s=.5*u
    G=cumulative_simpson(h,x=t,initial=0.)/S
    B=512
    pq=np.r_[np.concatenate([np.ldexp(1+np.arange(B)/B,e) for e in range(-72,-1)]),.5]
    tables=[]
    for c,density in [(F,measure),(G/G[-1],h)]:
        surv=cumulative_simpson(density[::-1],x=-t[::-1],initial=0)[::-1]
        surv/=surv[0]
        for cx,y in ((c,s),(surv[::-1],s[::-1])):
            keep=np.r_[True,np.diff(cx)>0]
            tables.append(PchipInterpolator(cx[keep],y[keep])(pq))
    sgrid=np.linspace(0.,s[-1],len(s))
    forward=PchipInterpolator(s,G/G[-1])(sgrid)
    np.r_[R[0],s[-1],G[-1],len(sgrid),*tables,forward].astype('<f8').tofile(ROOT/'spatial_inverse.bin')


if __name__ == "__main__":
    main()
