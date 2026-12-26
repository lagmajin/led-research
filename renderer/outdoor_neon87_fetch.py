"""Fetch pinned Poly Haven CC0 textures for the outdoor material experiment."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib
ROOT=Path(__file__).resolve().parent/'local-data/outdoor87'
FILES={
 'brick_wall_02_diff_2k.jpg':'58c268fc076af4f8a6f645db037141ae12b6a8e045320ad4526e02e9840753ac',
 'brick_wall_02_rough_2k.jpg':'1345da86696c75612ff4d76db9a6f2294376eb48c9a1579b008e43459046e97e',
 'brick_wall_02_nor_gl_2k.jpg':'87fb0bb453347772015ba124db0ebb39fb5a9687a8f3e4d77172fabd017a0fd3',
 'asphalt_02_diff_2k.jpg':'28f5ba8690553f192c0e5e1a5ff40f34765b4b93f4cc7059b1a3e9c795b6c28c',
 'asphalt_02_rough_2k.jpg':'b9a516b61b7040a9245ac206642d5f767ad9589a0169c4a1668221429e8a998c',
 'asphalt_02_nor_gl_2k.jpg':'ffe49db71a0fd34c1e259625df66a302a237597d6ef655307987ec4e45bc6f21'}
ROOT.mkdir(parents=True,exist_ok=True)
for name,digest in FILES.items():
 asset='brick_wall_02' if name.startswith('brick') else 'asphalt_02';target=ROOT/name
 if not target.exists():
  url=f'https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{asset}/{name}'
  with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=60) as f:data=f.read()
  if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('download hash differs: '+name)
  target.write_bytes(data)
 if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('existing file differs; refusing overwrite: '+name)
 print(name,digest)

hdr=ROOT/'cobblestone_street_night_2k.hdr'
hdrsha='e3c95d049ea26dc5d54b24a2904bfdd1929fac65d655e83328dfb958715e779a'
if not hdr.exists():
 url='https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/cobblestone_street_night_2k.hdr'
 with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=90) as f:data=f.read()
 if hashlib.sha256(data).hexdigest()!=hdrsha:raise ValueError('HDRI hash differs')
 hdr.write_bytes(data)
if hashlib.sha256(hdr.read_bytes()).hexdigest()!=hdrsha:raise ValueError('existing HDRI differs; refusing overwrite')
print(hdr.name,hdrsha)
