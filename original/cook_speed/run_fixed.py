"""Run four independent sets of the common-speed fixed-count simulation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, subprocess
os.chdir(Path(__file__).resolve().parent)
Path('fixed_runs').mkdir(exist_ok=True)
def run(i):
    target=Path('fixed_runs')/f'batch-{i}.csv'
    temp=target.with_suffix('.partial')
    subprocess.run(['./small_counts',str(i),str(temp)],check=True)
    temp.replace(target)
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(run,range(4)))
