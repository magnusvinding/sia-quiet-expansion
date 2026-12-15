from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

FIRST_JOBS = [(i, b) for b in range(4) for i in range(13, 18)]


def run(task):
    i,b=task
    dest=Path(f'runs/first_{i:02d}_{b}.csv')
    if not dest.exists():
        temp=dest.with_suffix('.part')
        subprocess.run(['./first_origin', str(i), '200', str(27547791+40147*i+71139319*b), str(temp)],check=True)
        temp.replace(dest)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run,FIRST_JOBS))
