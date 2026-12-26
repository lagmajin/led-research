"""Content-addressed cache for the immutable mixed-office geometry conversion."""
from pathlib import Path
import hashlib,json,os,platform,tempfile
import numpy as np
import trimesh
import PIL
import office_realistic as office
import office_asset_monitor,office_asset_sofa,office_mixed_assets,office_window
ROOT=Path(__file__).resolve().parent;CACHE=ROOT/'local-data/mixed-geometry-cache'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def prepare(lamp_facing='toward',chair=False):
 import office_asset_chair
 office_asset_monitor.get();office_asset_sofa.get();office_mixed_assets.fetch()
 if chair:office_asset_chair.get()
 source=[office.DATA/'t70_reference_office_lab518.3dm',office_asset_monitor.DATA,office_asset_sofa.DATA,office_mixed_assets.ROOT/'mint-clamp-lamp.glb']
 if chair:source.append(office_asset_chair.DATA)
 for name,(_,files) in office_mixed_assets.ASSETS.items():source.extend(office_mixed_assets.ROOT/name/f for f in files)
 source.extend(ROOT/f for f in ('office_realistic.py','office_asset_monitor.py','office_asset_sofa.py','office_asset_chair.py','office_mixed_assets.py','office_window.py','office_mixed_cache.py'))
 descriptor={'format':1,'lamp_facing':lamp_facing,'chair':chair,'python':platform.python_version(),'numpy':np.__version__,'trimesh':trimesh.__version__,'pillow':PIL.__version__,'rhino3dm':getattr(office.rh,'__version__','unknown'),'inputs':{str(p.resolve()):digest(p) for p in source}}
 key=hashlib.sha256(json.dumps(descriptor,sort_keys=True).encode()).hexdigest();CACHE.mkdir(parents=True,exist_ok=True);dest=CACHE/key;hit=dest.exists()
 if not hit:
  with tempfile.TemporaryDirectory(prefix='building-',dir=CACHE) as tmp:
   p=Path(tmp);office.scene_meshes(p);office_asset_monitor.prepare(p);office_asset_sofa.prepare(p)
   if chair:office_asset_chair.prepare(p)
   extra=office_mixed_assets.prepare(p,lamp_facing=lamp_facing);office_window.write_glazing(office.rh,p/'window.ply')
   files={x.name:digest(x) for x in sorted(p.iterdir()) if x.is_file()};meta={'key':key,'files':files,'emitter_area':extra['emitter_area']};(p/'manifest.json').write_text(json.dumps(meta,sort_keys=True,indent=2),encoding='utf8')
   try:os.rename(p,dest)
   except FileExistsError:pass
 meta=json.loads((dest/'manifest.json').read_text(encoding='utf8'));assert meta['key']==key
 for name,h in meta['files'].items():
  if not (dest/name).is_file() or digest(dest/name)!=h:raise RuntimeError(f'geometry cache integrity error: {dest/name}')
 assert {'cc0_lamp_emitter.ply','window.ply','cc0_monitor.ply','cc0_sofa.ply'}.issubset(meta['files'])
 if chair:assert 'cc0_chair.ply' in meta['files']
 cached_area=float(trimesh.load(dest/'cc0_lamp_emitter.ply',process=False).area)
 if not np.isfinite(meta['emitter_area']) or abs(cached_area-meta['emitter_area'])>1e-7:raise RuntimeError('geometry cache emitter area mismatch')
 extra={key:(dest/('cc0_'+file+'.ply'),dest/('cc0_'+file+'.png')) for key,file in [('desk','office_desk'),('table','coffee_table'),('monitor','second_monitor'),('lamp_body','lamp_body')]}
 extra['lamp_emitter']=(dest/'cc0_lamp_emitter.ply',None);extra['emitter_area']=meta['emitter_area']
 print('geometry_cache', 'hit' if hit else 'miss', 'key',key,'files',len(meta['files']),flush=True)
 return dest,extra,hit
