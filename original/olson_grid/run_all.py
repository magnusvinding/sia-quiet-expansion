import concurrent.futures as futures
from pathlib import Path
import os
import subprocess
import numpy as np

def jobs():
    tasks=[]
    grid=np.loadtxt('grid.txt')
    for ii,lg,*_ in grid:
        i=int(ii); decade=lg==int(lg)
        if lg<=2: amount=150000 if decade else 60000
        elif lg<=3: amount=32000 if decade else 6500
        elif lg<=4: amount=6000 if decade else 1800
        elif lg<=5: amount=3200 if decade else 1000
        elif lg<=6: amount=1800 if decade else 500
        elif lg<=7: amount=640 if decade else 176
        elif lg<=8: amount=512 if decade else 144
        else: amount=640 if decade else 96
        blocks=8 if lg>=3 else 2
        for b,n in enumerate([len(a) for a in np.array_split(np.arange(amount),blocks)]):
            tasks.append(('grid',i,n,16042601+11031*i+1381023*b,b))
    for n in range(2,208):
        N=240000 if n<=12 else 90000 if n<=30 else 25000 if n<=60 else 10000 if n<=90 else 6000 if n<=146 else 1000
        tasks.append(('fixed',n,N,908241115+71097*n,0))
    return tasks


def run(task):
    mode,i,n,seed,b=task
    path=Path(f'runs/{mode}_{i:03d}_{b:02d}.bin')
    if not path.exists() or path.stat().st_size!=n*4:
        executable = Path.cwd() / ("simulate.exe" if os.name == "nt" else "simulate")
        subprocess.run([executable,mode,str(i),str(n),str(seed),str(path)],check=True)
    return mode,i,b
if __name__=='__main__':
    Path('runs').mkdir(exist_ok=True)
    tasks = jobs()
    gen=np.random.default_rng(1734)
    gen.shuffle(tasks)
    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        for j,_ in enumerate(pool.map(run,tasks)):
            if j%80==0: print(j,'/',len(tasks),flush=True)
    print('Complete',len(tasks),flush=True)
