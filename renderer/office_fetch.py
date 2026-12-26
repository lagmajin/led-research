"""Fetch only required Task 70 reference office files; validate archive SHA-256."""
from pathlib import Path
import argparse, hashlib, io, urllib.request, zipfile
URL='https://zenodo.org/api/records/20344638/files/Models.zip/content'
SHA256='b24f2785707e875784e7bc5b9d7b3dcf03e75e006383d7096a68687e30e67f0f'
TARGET=Path(__file__).resolve().parent/'local-data/task70'
parser=argparse.ArgumentParser()
parser.add_argument('--archive',type=Path,help='use a previously downloaded Models.zip')
args=parser.parse_args()
if args.archive is not None:
 data=args.archive.read_bytes()
else:
 with urllib.request.urlopen(URL, timeout=120) as r:
  data=r.read()
actual=hashlib.sha256(data).hexdigest()
if actual != SHA256: raise RuntimeError('Archive SHA-256 mismatch: '+actual)
outer=zipfile.ZipFile(io.BytesIO(data))
inner=zipfile.ZipFile(io.BytesIO(outer.read('Models/T70_Office.zip')))
names=['T70_Office/README.md','T70_Office/geometry/t70_reference_office_lab518.3dm','T70_Office/luminaire/2722-001_98W.ldt','T70_Office/spectra/Fluorescent_840.csv','T70_Office/spectra/BauIng_518_Window_t_vis.csv']
names += [n for n in inner.namelist() if n.startswith('T70_Office/spectra/T70_office_') and n.endswith('.csv')]
TARGET.mkdir(parents=True,exist_ok=True)
for name in names:
 target=TARGET/Path(name).name
 content=inner.read(name)
 if target.exists() and target.read_bytes()!=content: raise RuntimeError(f'Existing file differs; refusing to overwrite: {target}')
 target.write_bytes(content); print(target.name,len(content))
print('archive sha256',actual,'files',len(names))
