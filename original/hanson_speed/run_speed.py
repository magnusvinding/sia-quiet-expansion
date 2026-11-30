from pathlib import Path
import json,subprocess,concurrent.futures,time
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'histories';OUT.mkdir(exist_ok=True)
jobs=json.loads((ROOT/'jobs.json').read_text())
start=time.monotonic()
def run(pair):
 i,j=pair
 out=OUT/f"v{j['v']:.3f}_y{j['y']:.3f}.tsv"
 if out.exists():return out.name+' reused'
 cmd=[str(ROOT/'simulate_fast'),str(ROOT/'birth_cdf.tsv'),str(j['mu']),str(j['v']),str(j['cut']),str(j['n']),str(j.get('seed',20261117000+i*100003)),'1',str(out),'0',str(j['ek'])]
 r=subprocess.run(cmd,capture_output=True,text=True)
 if r.returncode:raise RuntimeError(r.stderr)
 return r.stdout.strip()+f" v={j['v']}"
with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
 for k,s in enumerate(pool.map(run,enumerate(jobs))):
  print(k+1,len(jobs),round(time.monotonic()-start,1),s,flush=True)
