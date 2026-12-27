"""Measure the CPU work omitted only for the physical emitter model."""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi
import halogen114 as h

mi.set_variant('scalar_rgb');out=Path('renderer/output120-bench');out.mkdir(exist_ok=True)
theta,intensity,_,_=h.measured_inputs();size=2049;cutoff=76.;times=[];nbytes=0
for i in range(5):
 start=time.perf_counter();q=(np.arange(size)+.5)/size*2-1;xx,yy=np.meshgrid(q,q)
 angle=np.rad2deg(np.arctan(np.sqrt(xx*xx+yy*yy)*np.tan(np.deg2rad(cutoff))))
 profile=np.interp(angle,theta,intensity,left=intensity[0],right=0)/intensity[0]
 path=out/f'profile{i}.exr';mi.Bitmap(profile.astype('float32')).write(str(path));times.append(time.perf_counter()-start);nbytes=path.stat().st_size
result={'old_profile_build_seconds':times,'old_profile_median_s':float(np.median(times)),'old_exr_bytes':nbytes,'new_physical_profile_builds':0,'new_physical_profile_file_bytes':0,'scope':'CPU texture construction and EXR write only; not a GPU render speedup.'}
print(json.dumps(result,indent=2));(out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
