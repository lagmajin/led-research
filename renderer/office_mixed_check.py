"""Check geometry/texture equality across light modes in both lamp orientations."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
sets=[('away',['output-mixed-ceiling-seed830','output-mixed-desk-seed830','output-mixed-both-seed850']),('toward',['output-mixed-front-ceiling','output-mixed-front-desk','output-mixed-front-both'])]
checked=0
for label,dirs in sets:
 paths=[root/d/'meshes' for d in dirs]
 if not all(p.exists() for p in paths):
  print(label,'skipped_missing_render_outputs');continue
 checked+=1
 files=[sorted(p.name for p in d.iterdir() if p.suffix in ('.ply','.png')) for d in paths];assert files[0]==files[1]==files[2]
 for name in files[0]:
  hashes=[hashlib.sha256((d/name).read_bytes()).hexdigest() for d in paths];assert len(set(hashes))==1,name
 required={'cc0_office_desk.ply','cc0_coffee_table.ply','cc0_second_monitor.ply','cc0_lamp_body.ply','cc0_lamp_emitter.ply','cc0_sofa.ply','cc0_monitor.ply','window.ply'};assert required.issubset(files[0]);print(label,'geometry_texture_files',len(files[0]),'equal_across_three_modes',True,'required_present',len(required))
assert checked>0,'no complete set of render outputs'
print('assert: passed; source radiance and renderer settings require separate check')
