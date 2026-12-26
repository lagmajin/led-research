"""Use RGL measured spectral BRDF for a replacement wall-paint sample (CC0)."""
from pathlib import Path
import hashlib, urllib.request
NAME='colodur_kalahari_2a'
URL=f'https://d38rqfq1h7iukm.cloudfront.net/media/materials/{NAME}/{NAME}_spec.bsdf'
SHA256='baa9adc41745960c58002affe402eeabea91fead3e64f58c1a966caa80995154'
PATH=Path(__file__).resolve().parent/'local-data/rgl'/f'{NAME}_spec.bsdf'
def fetch(path=PATH):
 path=Path(path)
 if not path.exists():
  with urllib.request.urlopen(URL,timeout=90) as r: data=r.read()
  if hashlib.sha256(data).hexdigest()!=SHA256: raise ValueError('download hash mismatch')
  path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
 if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA256: raise ValueError('existing BRDF hash mismatch')
 return path
def material(path=PATH):
 return {'type':'twosided','material':{'type':'measured','filename':str(fetch(path).resolve())}}
if __name__=='__main__':print('verified',fetch())
