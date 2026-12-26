from pathlib import Path
import hashlib, urllib.request
url='https://artcolorled.com/photometry/AS2835-12V-120-5mm/AS2835-12V-120-5mm-3000K.ies'
expected='19379f09ba1ae443e00b9b82bbd9f6f46c94d8f3bfe84f0a13b96def5f759fcf'
data=urllib.request.urlopen(url,timeout=30).read();digest=hashlib.sha256(data).hexdigest()
if digest!=expected: raise ValueError('IES content changed; recheck provenance: '+digest)
p=Path(__file__).resolve().parent/'local-data'/'artcolor.ies';p.parent.mkdir(exist_ok=True);p.write_bytes(data)
print('saved',p,'sha256',digest)
