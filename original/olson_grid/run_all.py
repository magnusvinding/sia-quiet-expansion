import concurrent.futures as futures
from pathlib import Path
import sys
import numpy as np

if __package__:
    from ..grid_batches import OLSON_STRATA, check_olson_strata as check_olson_strata, read_grid, run_batch
else:
    # Standalone commands run from the historical driver directory.
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here if (here / "grid_batches.py").is_file() else here.parent))
    try:
        from grid_batches import OLSON_STRATA, check_olson_strata as check_olson_strata, read_grid, run_batch
    finally:
        sys.path.pop(0)


def jobs():
    tasks=[]
    grid=read_grid(Path.cwd())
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
    for n, N in OLSON_STRATA.items():
        tasks.append(('fixed',n,N,908241115+71097*n,0))
    return tasks


def run(task):
    mode,i,n,seed,b=task
    run_batch(Path.cwd(), mode, i, n, seed, b)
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
