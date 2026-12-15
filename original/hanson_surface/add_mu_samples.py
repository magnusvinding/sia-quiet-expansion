from pathlib import Path
import json
import os
import sys
import time
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parent.parent
PRIOR=ROOT/'hanson_production/sia_highmu/prior/extracted/sia_shifted_run'
OUT=Path(__file__).resolve().parent
def main():
    sys.path.insert(0, str(ROOT / "hanson_production"))
    from history_files import sample_history, SURFACE_SEEDS

    OUT.mkdir(exist_ok=True)
    c=json.loads((PRIOR/'config.json').read_text(encoding="utf-8"))
    with np.load(PRIOR/'cosmology_grid.npz') as data:
        d=dict(data)
    t,e=d['t'],d['eta']
    e5=float(PchipInterpolator(t,e)(5))
    x=np.maximum(e-e5,0)
    h=(np.maximum(t-5,0)/(c['t0_Gyr']-5))**5
    m=[cumulative_trapezoid(h*x**i,t,initial=0) for i in range(4)]
    C=np.maximum(0,4*np.pi/3*(x**3*m[0]-3*x*x*m[1]+3*x*m[2]-m[3]))

    def geometry(mu):
        A=mu/c['kappa_Gly3_Gyr']
        den=A*h*4*np.pi/3*(e[-1]-e)**3*np.exp(-A*.125*C)
        cum=cumulative_trapezoid(den,t,initial=0)
        tail=-cumulative_trapezoid(den[::-1],t[::-1],initial=0)[::-1]
        idx=np.flatnonzero((tail<1e-30)&(t>5))[0]
        return dict(mu=float(mu),A=float(A),EK=float(cum[-1]),cut_t=float(t[idx]),
            cut_cdf=float(d['cdf'][idx]),tail_EK=float(tail[idx]))

    def samples(mu):
        if mu<1e3:return 100000
        if mu<1e4:return 3000
        if mu<1e5:return 1600
        if mu<1e6:return 600
        if mu<1e7:return 240
        if mu<1e8:return 120
        if mu<1e9:return 80
        return 60

    rows=[]
    for power in np.arange(-.5,10,.5):
        if abs(power-round(power))<1e-8:continue
        mu=10.**power
        g=geometry(mu);g['samples']=samples(mu)
        rows.append(g)
        (OUT/'added_geometry.json').write_text(json.dumps(rows,indent=2)+'\n', encoding="utf-8")
        for j,seed in enumerate(SURFACE_SEEDS):
            path=OUT/f'production_{mu:.12g}_{seed}.tsv'
            start=time.monotonic()
            executable = "simulate_fast.exe" if os.name == "nt" else "simulate_fast"
            args=[str(ROOT/'hanson_production/sia_mu10'/executable),str(PRIOR/'birth_cdf.tsv'),str(mu),'.5',str(g['cut_cdf']),
                str(g['samples']//2),str(seed),'8',path,'0',str(g['EK'])]
            with (OUT/'simulation_log.txt').open('a', encoding="utf-8") as log:
                sample_history(path, g['samples']//2, args, log=log)
            print(f'mu={mu:.8g}, half={j+1}, samples={g["samples"]//2}, seconds={time.monotonic()-start:.2f}',flush=True)
    print('Completed all intermediate emergence rates.',flush=True)


if __name__ == "__main__":
    main()
