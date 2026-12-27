"""Paired precision and steady-state timing for two GPU loop implementations."""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi
import halogen117_trace as old
import halogen118_trace as new

mi.set_variant('cuda_ad_spectral');root=Path('renderer/output118-benchmark');root.mkdir(exist_ok=True)
records=[]
for facets,tilt in ((24,0.),(24,5.),(512,0.),(512,5.)):
 scene,mirror=old.build_scene(root/f'mirror-{facets}-{int(tilt)}.ply',facets,tilt,.0065)
 for seed in (11751,11752,11753):
  pos,direction=old.sample_rays(200000,seed,tilt)
  original=old.trace_chunk(scene,mirror,pos,direction);optimized=new.trace_chunk(scene,mirror,pos,direction)
  assert all(np.array_equal(x,y) for x,y in zip(original,optimized)),(facets,tilt,seed)
  times={'legacy':[],'symbolic':[]}
  for repeat in range(4):
   order=(('legacy',old.trace_chunk),('symbolic',new.trace_chunk)) if repeat%2==0 else (('symbolic',new.trace_chunk),('legacy',old.trace_chunk))
   for name,func in order:
    start=time.perf_counter();out=func(scene,mirror,pos,direction);times[name].append(time.perf_counter()-start)
    assert all(np.array_equal(x,y) for x,y in zip(original,out))
  row={'facets':facets,'tilt_deg':tilt,'seed':seed,'escaped':len(original[0]),'remaining':original[2],'legacy_s':times['legacy'],'symbolic_s':times['symbolic']};records.append(row)
  print('case',facets,tilt,seed,'remaining',original[2],'legacy_median',np.median(times['legacy']),'symbolic_median',np.median(times['symbolic']),flush=True)
edge_pos=np.array([[0,0,.0275],[0,0,.0275],[.0065,0,.039],[.021,0,0]],dtype='float32')
edge_dir=np.array([[0,0,-1],[1,0,0],[0,1,0],[0,0,-1]],dtype='float32')
edge_old=old.trace_chunk(scene,mirror,edge_pos,edge_dir);edge_new=new.trace_chunk(scene,mirror,edge_pos,edge_dir)
assert all(np.array_equal(x,y) for x,y in zip(edge_old,edge_new))
before=np.array([t for row in records for t in row['legacy_s']]);after=np.array([t for row in records for t in row['symbolic_s']])
result={'rays':200000,'cases':len(records),'repeats_per_case':4,'bitwise_equal':True,'boundary_test_rays':len(edge_pos),'legacy_median_s':float(np.median(before)),'symbolic_median_s':float(np.median(after)),'speed_ratio':float(np.median(before)/np.median(after)),'legacy_samples':before.tolist(),'symbolic_samples':after.tolist(),'records':records,'scope':'warmed Python wall time of GPU trace and GPU-to-CPU output copies; sampling and setup excluded'}
print(json.dumps({k:v for k,v in result.items() if k not in ('records','legacy_samples','symbolic_samples')},indent=2));(root/'result.json').write_text(json.dumps(result,indent=2))
