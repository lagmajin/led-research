"""Paired CPU preparation benchmark for cached and uncached geometry."""
from pathlib import Path
import json,subprocess,sys,time
root=Path(__file__).resolve().parent;rows=[]
for i in range(4):
 for mode in ('uncached','cached'):
  out=root/f'output-cpu79-{mode}-{i}';cmd=[sys.executable,str(root/'office_mixed_lighting.py'),'--lamp','fluorescent','--lights','desk','--desk-ratio','.5','--width','640','--height','360','--spp','64','--seed','910','--cc0-chair','--sampler','multijitter','--prepare-only','--output',str(out)]
  if mode=='cached':cmd.append('--geometry-cache')
  t=time.perf_counter();r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace');wall=time.perf_counter()-t
  if r.returncode:raise RuntimeError(r.stdout)
  profile=json.loads((out/'profile.json').read_text());print(mode,'run',i,'preprocess_sec',f"{profile['preprocess_seconds']:.6f}",'wall_sec',f'{wall:.6f}','hit',profile['cache_hit'],flush=True);rows.append({'mode':mode,'run':i,'preprocess':profile['preprocess_seconds'],'wall':wall,'hit':profile['cache_hit']})
(root/'output-cpu79-summary.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
