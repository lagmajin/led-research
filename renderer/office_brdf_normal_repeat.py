"""Repeat hash-verified raw evaluation in separate processes; check fixed stability."""
from pathlib import Path
import argparse,re,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('--runs',type=int,default=8);p.add_argument('--variant',default='cuda_ad_spectral');p.add_argument('--plugin-root',type=Path);a=p.parse_args();assert a.runs>0
script=Path(__file__).with_name('office_brdf_normal_compare.py')
for plugin in ('measured','measured_fixed'):
 hashes=[];values=[]
 for _ in range(a.runs):
  cmd=[sys.executable,str(script),'--plugin',plugin,'--variant',a.variant]
  if a.plugin_root:cmd+=['--plugin-root',str(a.plugin_root)]
  out=subprocess.check_output(cmd,text=True);hashes.append(re.search(r'prediction_sha256\s+(\w+)',out).group(1));values.append(float(re.search(r'all count \d+ relative_rmse\s+([\d.eE+-]+)',out).group(1)))
 print('variant',a.variant,'plugin',plugin,'runs',a.runs,'distinct_outputs',len(set(hashes)),'distinct_rmse',sorted(set(values)))
 if plugin=='measured_fixed':assert len(set(hashes))==1
print('fixed repeat stability passed for this sample and machine; not a proof for every material')
