from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[3];renderer=root/'renderer';sys.path.insert(0,str(renderer))
def run(name):
 sys.argv=[str(renderer/name)]
 try:runpy.run_path(str(renderer/name),run_name='__main__')
 except SystemExit as exc:
  if exc.code not in (0,None):raise
run('check_extrapolation.py')
if all((renderer/'output-bounce-study-48'/str(seed)/'depth_xyz.npy').exists() for seed in (651,652,653,654)):run('check_convergence_deep.py')
else:print('deep convergence skipped: run renderer/check_convergence_deep.py --run')
if all((renderer/name/'room_xyz.npy').exists() for name in ('output-acuvivid-fhd','output-acuvivid-fhd-512-seed651','output-acuvivid-fhd-2048','output-acuvivid-fhd-2048-seed651')):run('check_fhd_noise.py')
else:print('FHD noise check skipped: render the four independent images')
