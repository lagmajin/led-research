"""Prepare authored glTF metallic/roughness channels as linear scalar maps."""
from pathlib import Path
import numpy as np
from PIL import Image
import office_mixed_assets

def prepare(output):
 office_mixed_assets.fetch();output=Path(output);output.mkdir(parents=True,exist_ok=True)
 pairs={'desk':('metal_office_desk/textures/metal_office_desk_arm_1k.jpg',True),'table':('modern_coffee_table_01/textures/modern_coffee_table_01_rough_1k.jpg',False)}
 result={}
 for name,(rel,has_metal) in pairs.items():
  a=np.asarray(Image.open(office_mixed_assets.ROOT/rel).convert('RGB'))
  rough=output/(name+'_roughness.png');Image.fromarray(a[:,:,1]).save(rough)
  metal=None
  if has_metal:
   metal=output/(name+'_metallic.png');Image.fromarray(a[:,:,2]).save(metal)
  result[name]=(rough,metal)
  print('authored_pbr',name,'roughness_range',int(a[:,:,1].min()),int(a[:,:,1].max()),'metal_range',int(a[:,:,2].min()) if has_metal else 0,int(a[:,:,2].max()) if has_metal else 0,flush=True)
 return result
