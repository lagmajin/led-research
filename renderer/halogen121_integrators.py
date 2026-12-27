"""Report local Mitsuba integrator availability; no rendering."""
import json
from pathlib import Path
import office_realistic
import mitsuba as mi
results={}
for variant in ('llvm_ad_rgb','cuda_ad_spectral'):
 mi.set_variant(variant);results[variant]={}
 for name in ('path','ptracer','bdpt','bidir','manifold'):
  try:mi.load_dict({'type':name});results[variant][name]={'available':True}
  except Exception as e:results[variant][name]={'available':False,'error':str(e).splitlines()[0]}
out={'mitsuba_version':mi.__version__,'plugins':results}
Path('renderer/output121-bdpt').mkdir(exist_ok=True);Path('renderer/output121-bdpt/integrators.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out,indent=2))
