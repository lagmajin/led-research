from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[3];renderer=root/'renderer';sys.path.insert(0,str(renderer))
def run(name):
 sys.argv=[str(renderer/name)];runpy.run_path(str(renderer/name),run_name='__main__')
run('check_interpolation.py')
if (renderer/'local-data/acuvivid.ies').exists() and (renderer/'local-data/acuvivid.csv').exists():run('check_acuvivid.py')
else:print('same-LED photometric check skipped: run renderer/fetch_acuvivid.py')
if all((renderer/'output-bounce-study'/str(seed)/'depth_xyz.npy').exists() for seed in (651,652,653,654)):run('check_convergence.py')
else:print('bounce study skipped: run renderer/check_convergence.py --run')
