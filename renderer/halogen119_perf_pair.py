"""Interleave FHD roulette depths on the same glass-and-lead scene."""
from pathlib import Path
import json,subprocess,sys
root=Path(__file__).resolve().parent;records=[]
for index,seed in enumerate(range(11961,11965)):
 for depth in ((5,3) if index%2==0 else (3,5)):
  folder=root/f'output119-pair-{depth}-{seed}';log=root/f'halogen119-pair-{depth}-{seed}.log'
  cmd=[sys.executable,str(root/'halogen114.py'),'--model','physical','--integrator','ptracer','--mirror','nist-al','--inner-top-mm','6.5','--mirror-facets','24','--tilt-deg','5','--source-lm','234.92463621319428','--capsule','--leads','--sampler','independent','--rr-depth',str(depth),'--width','1920','--height','1080','--spp','256','--passes','1','--seed',str(seed),'--output',str(folder)]
  with log.open('w',encoding='utf8') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
  profile=json.loads((folder/'profile.json').read_text());meta=json.loads((folder/'halogen114.json').read_text());assert meta['rr_depth']==depth
  row={'seed':seed,'rr_depth':depth,'render_s':profile['render_seconds'][0]};records.append(row);print(row,flush=True)
(root/'output119-perf-pair.json').write_text(json.dumps(records,indent=2),encoding='utf8')
