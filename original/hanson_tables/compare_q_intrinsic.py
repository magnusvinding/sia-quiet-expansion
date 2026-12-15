"""Compare fixed q with matched intrinsic non-expansion under the same prior."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from numpy.polynomial.legendre import leggauss

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'hanson_grid'


def main():
    meta=json.loads((DATA/'history_metadata.json').read_text(encoding="utf-8"))
    with np.load(DATA/'launch_histograms.npz') as archive:
        hist = dict(archive)
    with np.load(DATA/'mean_count_grid.npz') as means:
        expected=PchipInterpolator(means['log10_mu'],np.log(means['expected_K']))
    ys=np.array([r['log10_mu'] for r in meta]);den=np.exp(-.1)-np.exp(-1e10)

    def fixed_q(q,order=48):
        if q==0:return 1.
        if q==1:return (1e10-.1)/den
        s=np.log(q);nodes=[];correction=[]
        for r in meta:
            mu=r['mu'];ek=r['expected_K'];y=r['log10_mu']
            h=np.concatenate([hist[f'y{y:.3f}_half{i}'] for i in [0,1]])
            h=h[h[:,0]>0];k=h[:,0];n=h[:,2]
            plus=-np.expm1(-mu);m=ek/plus
            if s*m < -550:continue
            z=s*(k-m)
            ratio=1+float(n@(np.expm1(z)-z)/n.sum())
            nodes.append(y);correction.append(np.log(ratio))
        curve=PchipInterpolator(nodes,correction,extrapolate=True)
        x,w=leggauss(order);knots=np.unique(np.r_[ys,np.arange(-1,11)])
        y=np.concatenate([(a+b)/2+(b-a)*x/2 for a,b in zip(knots[:-1],knots[1:], strict=True)])
        weights=np.concatenate([(b-a)*w/2 for a,b in zip(knots[:-1],knots[1:], strict=True)])
        mu=10**y;plus=-np.expm1(-mu);m=np.exp(expected(y))/plus
        logc=np.clip(curve(np.minimum(y,nodes[-1])),0,300)
        F=np.exp(-mu)+plus*np.exp(np.clip(s*m+logc,-745,700))
        F[s*m+logc < -745]=np.exp(-mu[s*m+logc < -745])
        return float(np.log(10)*np.dot(weights,mu*F)/den)

    rows=[]
    for f in [0.,.1,.5,.9,.99,.999,.9999,.99999,.999999,1.]:
        p=1-f
        intrinsic=(np.exp(-.1*p)*(-np.expm1(-(1e10-.1)*p))/(p*den)) if p else (1e10-.1)/den
        quiet=fixed_q(f);check=fixed_q(f,24)
        if not (abs(quiet/check-1)<1e-8):
            raise ValueError("Quiet-weight quadrature did not converge")
        if not (quiet>=intrinsic*(1-1e-10)):
            raise ValueError("Matched intrinsic weight exceeds quiet weight")
        row=dict(fraction=f,intrinsic_weight=float(intrinsic),quiet_weight=quiet,ratio=quiet/intrinsic,quadrature_relative_change=quiet/check-1)
        rows.append(row);print(json.dumps(row),flush=True)
    (ROOT/'q_vs_intrinsic.json').write_text(json.dumps(dict(mu0_prior='continuous log-uniform on [0.1,1e10]',source='retained radiation-inclusive 53-node histograms; fixed-q mean-controlled kernels; PCHIP correction interpolation',rows=rows),indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
