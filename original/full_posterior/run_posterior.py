from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
from scipy.stats import qmc

ROOT=Path(__file__).resolve().parent
FULL_HISTORY = ROOT / ("full_history.exe" if os.name == "nt" else "full_history")

def batch(job):
    i, power = job
    (ROOT/'draws').mkdir(exist_ok=True)
    target=ROOT/'draws'/f'batch-{i:03d}.bin'
    expected=(2**power)*11*8
    if target.exists() and target.stat().st_size==expected:
        return
    sample=qmc.Sobol(7,scramble=True,bits=52,seed=156071+104729*i).random_base2(power)
    with target.with_suffix('.part').open('wb') as f:
        subprocess.run([FULL_HISTORY,str(3674153+3419021*i)],cwd=ROOT,
                       input=sample.astype('<f8').tobytes(),stdout=f,check=True)
    target.with_suffix('.part').replace(target)
    assert target.stat().st_size==expected

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batches',type=int,default=32)
    parser.add_argument('--power',type=int,default=17)
    parser.add_argument('--workers',type=int,default=7)
    args=parser.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(batch,[(i,args.power) for i in range(args.batches)]),1):
            if i%8==0: print('Completed',i,'of',args.batches,'scrambles.',flush=True)
