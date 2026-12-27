"""Experimental first-non-null delta camera pass for the office.

This is a diagnostic, not a generally validated unbiased integrator. Alpha
contains null-cap hit rate, not opacity. Output requires separate linear
composition with ptracer, after checking cap hits and path overlap.
"""
from pathlib import Path
import argparse,json,runpy,sys
import office_realistic
import mitsuba as mi

p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);p.add_argument('--spp',type=int,default=256);p.add_argument('--passes',type=int,default=4);p.add_argument('--seed',type=int,default=12271);p.add_argument('--inner-splits',type=int,default=1);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert a.width>0 and a.height>0 and a.spp>0 and a.passes>=2
mi.set_variant('cuda_ad_spectral')
import halogen122_camera_plugin as plugin
plugin.register();original=mi.load_dict
def intercept(obj,*args,**kwargs):
 if isinstance(obj,dict) and obj.get('type')=='scene':
  obj['integrator']={'type':'first_nonnull_delta_122','max_depth':16,'rr_depth':3,'track_cap':True,'null_cap':128,'inner_splits':a.inner_splits}
  obj['sensor']['film']['pixel_format']='rgba'
 return original(obj,*args,**kwargs)
mi.load_dict=intercept
root=Path(__file__).resolve().parent
sys.argv=[str(root/'halogen114.py'),'--model','physical','--integrator','path','--mirror','nist-al','--inner-top-mm','6.5','--mirror-facets','24','--tilt-deg','5','--source-lm','234.92463621319428','--capsule','--leads','--rr-depth','3','--width',str(a.width),'--height',str(a.height),'--spp',str(a.spp),'--passes',str(a.passes),'--seed',str(a.seed),'--output',str(a.output)]
runpy.run_path(str(root/'halogen114.py'),run_name='__main__')
(a.output/'camera-delta.json').write_text(json.dumps({'integrator':'first_nonnull_delta_122','max_depth':16,'rr_depth':3,'null_cap':128,'inner_splits':a.inner_splits,'alpha':'fraction of samples that hit null cap; not opacity','warning':'Experimental partial camera-path estimator; no general proof of non-overlap or completeness.'},indent=2),encoding='utf8')
