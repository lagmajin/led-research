"""Paired-seed bootstrap of RMS changes; does not include measurement error."""
from pathlib import Path
import json
import numpy as np
import halogen116_fit as fit

root=Path('renderer/output118-sensitivity');ref,_=fit.reference();rng=np.random.default_rng(118)
def load(n,tilt):return np.load(root/f'samples-{n}-{tilt:g}.npz')['curves']
def score(curves):return fit.score(curves.mean(0),ref,np.arange(36))
tests=[('tilt_2.5_vs_0',(24,0),(24,2.5)),('tilt_5_vs_0',(24,0),(24,5)),('tilt_15_vs_0',(24,0),(24,15)),('facets_12_vs_24',(24,5),(12,5)),('facets_48_vs_24',(24,5),(48,5)),('facets_512_vs_24',(24,5),(512,5))]
rows=[]
for name,base,other in tests:
 a=load(*base);b=load(*other);delta=score(b)-score(a);boot=[]
 for _ in range(5000):
  ix=rng.integers(0,4,4);boot.append(score(b[ix])-score(a[ix]))
 row={'comparison':name,'paired_rms_delta':delta,'bootstrap_2.5_pct':float(np.quantile(boot,.025)),'bootstrap_97.5_pct':float(np.quantile(boot,.975))};rows.append(row);print(json.dumps(row),flush=True)
(root/'bootstrap.json').write_text(json.dumps({'method':'paired bootstrap of four simulation seeds; excludes measurement and model systematic error','comparisons':rows},indent=2))
