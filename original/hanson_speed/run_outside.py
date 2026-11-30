from pathlib import Path
import json,subprocess,concurrent.futures,time,numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outside_histories';OUT.mkdir(exist_ok=True)
if (ROOT/'outside_jobs.json').exists():jobs=json.loads((ROOT/'outside_jobs.json').read_text())
else:
 nodes=json.loads((ROOT/'node_results.json').read_text())
 jobs=[r for r in nodes if r['v']<1 and r['noutside']<500 and np.exp(-r['mu']*r['v']**3)>1e-12]
 (ROOT/'outside_jobs.json').write_text(json.dumps(jobs,indent=2))
def run(pair):
 i,j=pair
 out=OUT/f"v{j['v']:.3f}_y{j['y']:.3f}.tsv"
 n=20000 if j['ek']<1000 else 2000
 cmd=[str(ROOT/'simulate_outside'),str(ROOT/'birth_cdf.tsv'),str(j['mu']*(1-j['v']**3)),str(j['v']),'1',str(n),str(20261118000+i*100003),'1',str(out),'3',str(j['ek'])]
 if not out.exists():
  r=subprocess.run(cmd,capture_output=True,text=True)
  if r.returncode:raise RuntimeError(r.stderr)
  return r.stdout.strip()+f" v={j['v']}"
 return out.name+' reused'
with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
 for k,s in enumerate(pool.map(run,enumerate(jobs))):print(k+1,len(jobs),s,flush=True)
