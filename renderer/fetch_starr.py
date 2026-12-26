from pathlib import Path
import hashlib,urllib.request
url='https://anyhere.com/gward/brdf/data/grey_metal_brdf.dat'; expected='c4cff8e86e1909ae877be0d2e427b0eedc28675e5a579decc074c38718ae171b';data=urllib.request.urlopen(url,timeout=40).read();digest=hashlib.sha256(data).hexdigest()
if digest!=expected:raise ValueError('NIST mirror data changed: '+digest)
p=Path(__file__).resolve().parent/'local-data/starr-grey.dat';p.parent.mkdir(exist_ok=True);p.write_bytes(data);print('saved',p,'sha256',digest)
