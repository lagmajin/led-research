from pathlib import Path
import runpy,sys
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'renderer'))
runpy.run_path(str(root/'renderer'/'check_material.py'),run_name='__main__')
