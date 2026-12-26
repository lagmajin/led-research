from pathlib import Path
import json
p=Path(__file__).resolve().parent/'local-data/isfh-history-sanitized.json';a=json.loads(p.read_text(encoding='utf8'));new=next(x for x in a if x['version']=='2.0');old=next(x for x in a if x['version']=='1.0' and x['timestamp'].startswith('2026-11-16'))
def get(v,n):return next(r for r in v['resources'] if r['name']==n)
for v in (old,new):
 print('snapshot',v['timestamp'],'version',v['version'])
 for n in ('brdf_data_spectral.csv','brdf_data_am15g.csv'):
  r=get(v,n);print(f"resource={n} size={r['size']} modified={r['last_modified']} id={r['id']}")
s0,s1=get(old,'brdf_data_spectral.csv'),get(new,'brdf_data_spectral.csv');b0,b1=get(old,'brdf_data_am15g.csv'),get(new,'brdf_data_am15g.csv')
assert s0['id']==s1['id'] and s0['size']!=s1['size'] and b0==b1
print('assert: passed; metadata identity does not establish identical file bytes')
