"""Run independently seeded spatial histories and fixed-count strata."""
import concurrent.futures
import os
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent


def size(logmu):
    if logmu <= 2:
        return 36000 if logmu.is_integer() else 12000
    if logmu <= 3:
        return 12000 if logmu.is_integer() else 3500
    if logmu <= 4:
        return 3600 if logmu.is_integer() else 1300
    if logmu <= 5:
        return 1500 if logmu.is_integer() else 640
    if logmu <= 6:
        return 800 if logmu.is_integer() else 360
    if logmu <= 7:
        return 420 if logmu.is_integer() else 160
    if logmu <= 8:
        return 192 if logmu.is_integer() else 80
    if logmu <= 9:
        return 48 if logmu <= 8.5 or logmu == 9 else 32
    return 24 if logmu <= 9.5 else 16


def tasks():
    all_tasks = []
    for index, lg, *_ in np.loadtxt(ROOT/'grid.txt'):
        index = int(index)
        for batch, n in enumerate(np.full(8,size(float(lg))//8)+
                                  (np.arange(8)<size(float(lg))%8)):
            all_tasks.append(('grid', index, int(n), batch, 7357351+57111*index+20000291*batch))
    for n in range(2,209):
        if n <= 12: reps = 120000
        elif n <= 30: reps = 50000
        elif n <= 60: reps = 16000
        elif n <= 100: reps = 6000
        elif n <= 150: reps = 2400
        else: reps = 600
        for b in range(2):
            all_tasks.append(('fixed', n, reps//2, b, 385553111+30241*n+21786651*b))
    return all_tasks


def run_task(task):
    mode, i, n, b, seed = task
    out = ROOT/f'runs/{mode}_{i:03d}_{b:02d}.bin'
    if not out.exists() or out.stat().st_size!=4*n:
        out.parent.mkdir(exist_ok=True)
        partial = out.with_suffix('.partial')
        executable = ROOT / ("simulate.exe" if os.name == "nt" else "simulate")
        subprocess.run([str(executable),mode,str(i),str(n),str(seed),str(partial)],
                       cwd=ROOT,check=True)
        if partial.stat().st_size!=4*n:
            raise ValueError(f'Incomplete {out.name}')
        partial.replace(out)
    return mode, i


if __name__=='__main__':
    all_tasks = tasks()
    np.random.default_rng(6231202).shuffle(all_tasks)
    # Spread the largest jobs over the run while getting a full grid early.
    all_tasks.sort(key=lambda t:(t[0]=='grid' and t[3]>=2, t[0]=='grid' and t[3]>=5))
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.getenv('COOK_WORKERS','8'))) as pool:
        done = [pool.submit(run_task,t) for t in all_tasks]
        start = time.monotonic()
        for i, result in enumerate(concurrent.futures.as_completed(done),1):
            result.result()
            if i%75==0 or i==len(done):
                print(i,'/',len(done),'batches, elapsed',round(time.monotonic()-start),'s',flush=True)
