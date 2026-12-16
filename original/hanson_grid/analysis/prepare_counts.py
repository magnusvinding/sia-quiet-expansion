"""Recover recorded launch histories and fill a quarter-decade emergence grid.

The geometry and sampler are the retained original Planck-2018 calculation.
No quiet labels are sampled.  K and J suffice for every q value and q integral.
"""
from pathlib import Path
import concurrent.futures as cf
import json
import os
import sys
import tempfile
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT.parent/'hanson_production'
HIGH = OLD/'sia_highmu'
TOP = OLD/'sia_mu10'
LOW = HIGH/'prior/extracted/sia_shifted_run'
NEW = HERE/'new_histories'
def main():
    sys.path.insert(0, str(OLD))
    from history_files import production_histories, sample_history

    NEW.mkdir(exist_ok=True)
    CONFIG = json.loads((LOW/'config.json').read_text(encoding="utf-8"))
    with np.load(LOW/'cosmology_grid.npz') as data:
        GRID = dict(data)
    T, ETA = GRID['t'], GRID['eta']
    E5 = float(PchipInterpolator(T, ETA)(5.))
    X = np.maximum(ETA-E5, 0.)
    H = (np.maximum(T-5., 0.)/(CONFIG['t0_Gyr']-5.))**5
    M = [cumulative_trapezoid(H*X**i,T,initial=0.) for i in range(4)]
    CONE = np.maximum(0.,4*np.pi/3*(X**3*M[0]-3*X**2*M[1]+3*X*M[2]-M[3]))
    BASE = H*4*np.pi/3*(ETA[-1]-ETA)**3

    def geometry(mu):
        A=mu/CONFIG['kappa_Gly3_Gyr']
        den=A*BASE*np.exp(-A*.125*CONE)
        ek=float(np.trapezoid(den,T))
        tail=-cumulative_trapezoid(den[::-1],T[::-1],initial=0.)[::-1]
        idx=np.flatnonzero((tail<1e-20)&(T>5.))[0]
        cut=float(GRID['cdf'][idx])
        return dict(mu=float(mu),expected_K=ek,cdf_cut=cut,
                    omitted_expected_origins=float(tail[idx]))

    def hist_from_raw(raw):
        pair,n=np.unique(np.asarray(raw[:,:2],dtype=np.int64),axis=0,return_counts=True)
        return np.c_[pair,n]

    def recover():
        with np.load(LOW/'history_summaries.npz') as data:
            hist=dict(data)
        out={}; meta=[]
        for y in range(-1,11):
            mu=10.**y
            if y<=4:
                groups=[hist[f'base{mu:g}_half{i}'] for i in [0,1]]
                source=str(LOW/'history_summaries.npz')
            else:
                folder=HIGH if y<=7 else TOP
                runs = list(production_histories(folder, mu))
                groups = [hist_from_raw(data) for _, data in runs]
                source = [str(path) for path, _ in runs]
            for i,g in enumerate(groups):out[f'y{y:.3f}_half{i}']=g
            row=geometry(mu);row.update(log10_mu=float(y),samples=int(sum(g[:,2].sum() for g in groups)),source=source,kind='recovered original histories')
            meta.append(row)
        return out,meta

    def samples(y):
        if y<1: return 32768
        if y<2: return 8192
        if y<3: return 2048
        if y<4: return 1024
        if y<5: return 256
        if y<6: return 128
        if y<7: return 64
        if y<8: return 32
        if y<9: return 24
        return 16

    def run(y):
        mu=10.**y; reps=samples(y); g=geometry(mu)
        path=NEW/f'logmu_{y:.3f}.tsv'
        executable = TOP / ("simulate_fast.exe" if os.name == "nt" else "simulate_fast")
        command = [executable, LOW / "birth_cdf.tsv", str(mu), ".5", str(g["cdf_cut"]),
                   str(reps), str(202611120000 + int(round((y + 1) * 1000))), "4", path, "0", str(g["expected_K"])]
        with (NEW / f"logmu_{y:.3f}.log").open("a", encoding="utf-8") as log:
            raw = sample_history(path, reps, command, log=log)
        groups=[hist_from_raw(a) for a in np.array_split(raw,2)]
        g.update(log10_mu=float(y),samples=reps,source=str(path),kind='supplementary histories')
        (NEW/f'logmu_{y:.3f}.json').write_text(json.dumps(g,indent=2), encoding="utf-8")
        print(f'Finished log10(mu)={y:.3f}',flush=True)
        return groups,g

    arrays,meta=recover()
    # Quarter-decade nodes plus independent eighth-decade checks where most
    # posterior weight lies.  The latter are excluded for a convergence test.
    ys=list(np.arange(-1.,10.0001,.25))
    ys += list(np.arange(8.125,10.,.25))
    ys=sorted(y for y in set(ys) if abs(y-round(y))>1e-10)
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        for groups,g in pool.map(run,ys):
            for i,h in enumerate(groups):arrays[f'y{g["log10_mu"]:.3f}_half{i}']=h
            meta.append(g)
    # Individual simulations can be resumed. Publish the aggregate files only
    # after all the scheduled histories and mean-count calculations succeed.
    fine_y=np.linspace(-1,10,2201)
    fine_ek=np.array([geometry(10.**y)['expected_K'] for y in fine_y])
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        staged = Path(temp)
        np.savez_compressed(staged/'launch_histograms.npz', **arrays)
        (staged/'history_metadata.json').write_text(json.dumps(sorted(meta,key=lambda d:d['mu']),indent=2), encoding="utf-8")
        (staged/'model_config.json').write_text(json.dumps(CONFIG,indent=2), encoding="utf-8")
        np.savez_compressed(staged/'mean_count_grid.npz',log10_mu=fine_y,expected_K=fine_ek)
        for file in staged.iterdir():
            file.replace(ROOT/file.name)
    print('All launch histories and geometry retained.',flush=True)


if __name__ == "__main__":
    main()
