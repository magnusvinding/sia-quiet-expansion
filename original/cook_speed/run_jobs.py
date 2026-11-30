"""Run each independent job and verify the output size before publishing it."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import subprocess, os, sys, time
import numpy as np
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
data=Path('direct_runs');data.mkdir(exist_ok=True)
jobs=np.loadtxt('jobs.txt')
def run(row):
    i=int(row[0]); dest=data/f'{i:03d}.bin'
    expected=4*4*int(row[-2])
    if dest.exists() and dest.stat().st_size==expected and '--fresh' not in sys.argv: return
    temp=dest.with_suffix('.partial')
    subprocess.run(['./direct','jobs.txt',str(i),str(temp)],check=True)
    if temp.stat().st_size!=expected: raise RuntimeError(f'incomplete job {i}')
    temp.replace(dest)
rng=np.random.default_rng(191106)
rng.shuffle(jobs)
start=time.monotonic()
with ThreadPoolExecutor(max_workers=int(os.getenv('COOK_WORKERS','7'))) as pool:
    tasks=[pool.submit(run,row) for row in jobs]
    for i,future in enumerate(as_completed(tasks),1):
        future.result()
        if i%40==0 or i==len(jobs):
            print(i,len(jobs),round(time.monotonic()-start,1),flush=True)
