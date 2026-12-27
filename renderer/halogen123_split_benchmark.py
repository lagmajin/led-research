"""Interleave FHD camera correction runs near matched wall-clock time."""
from pathlib import Path
import argparse,json,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--seed-start',type=int,default=12381);a=p.parse_args()
root=Path(__file__).resolve().parent;records=[]
for index,seed in enumerate(range(a.seed_start,a.seed_start+16,4)):
 for splits in ((1,4) if index%2==0 else (4,1)):
  spp=1024 if splits==1 else 640;folder=root/f'output123-pair-{splits}-{seed}';log=root/f'halogen123-pair-{splits}-{seed}.log'
  cmd=[sys.executable,str(root/'halogen122_office_delta.py'),'--width','1920','--height','1080','--spp',str(spp),'--passes','4','--seed',str(seed),'--inner-splits',str(splits),'--output',str(folder)]
  with log.open('w',encoding='utf8') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
  profile=json.loads((folder/'profile.json').read_text());meta=json.loads((folder/'camera-delta.json').read_text());assert meta['inner_splits']==splits and profile['spp']==spp
  row={'seed':seed,'inner_splits':splits,'camera_spp_per_pass':spp,'render_seconds':profile['render_seconds']};records.append(row);print(row,flush=True)
(root/f'output123-split-benchmark-{a.seed_start}.json').write_text(json.dumps(records,indent=2),encoding='utf8')
