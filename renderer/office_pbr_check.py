"""Check the authored glTF channels are transferred without color decoding."""
from pathlib import Path
from PIL import Image
import numpy as np
import json
import office_pbr_assets as p
out=Path(__file__).resolve().parent/'output-pbr81-check';maps=p.prepare(out)
stats={}
for name,rel in [('desk','metal_office_desk/textures/metal_office_desk_arm_1k.jpg'),('table','modern_coffee_table_01/textures/modern_coffee_table_01_rough_1k.jpg')]:
 a=np.asarray(Image.open(p.office_mixed_assets.ROOT/rel).convert('RGB'));rough,metal=maps[name];r=np.asarray(Image.open(rough));stats[name+'_roughness_mean']=float(r.mean()/255);assert np.array_equal(r,a[:,:,1]);print(name,'roughness_pixel_count',r.size,'min',r.min(),'max',r.max(),'mean',r.mean()/255)
 if metal:
  m=np.asarray(Image.open(metal));stats[name+'_metallic_mean']=float(m.mean()/255);assert np.array_equal(m,a[:,:,2]);print(name,'metallic_pixel_count',m.size,'min',m.min(),'max',m.max(),'mean',m.mean()/255)

(out/'stats.json').write_text(json.dumps(stats,indent=2),encoding='utf8')

# Mitsuba must interpret roughness/metalness as linear scalar values.
import office_realistic
import mitsuba as mi
mi.set_variant('cuda_ad_spectral')
for name,(rough,metal) in maps.items():
 for path in (rough,metal):
  if path is None:continue
  a=np.asarray(Image.open(path));tex=mi.load_dict({'type':'bitmap','filename':str(path),'raw':True,'filter_type':'nearest'})
  for x,y in ((0,0),(a.shape[1]-1,0),(0,a.shape[0]-1),(a.shape[1]-1,a.shape[0]-1)):
   si=mi.SurfaceInteraction3f();si.uv=mi.Point2f((x+.5)/a.shape[1],(y+.5)/a.shape[0]);actual=float(np.asarray(tex.eval_1(si))[0]);expected=float(a[y,x])/255;assert abs(actual-expected)<1e-6
  print('linear_map_samples_ok',path.name)
