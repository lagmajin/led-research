from pathlib import Path
import hashlib
import urllib.request
import numpy as np

def lamps():
    root = Path(__file__).resolve().parents[3]
    path = root/'renderer/hp124.csv'
    if not path.exists():
        urllib.request.urlretrieve('https://files.cie.co.at/Publications-datasets/CIE_illum_HPs.csv', path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '035e09d62b27f4b1e362ff1ba99a50235f0d7886c2781c50d49851b6e4bb4552'
    w,*hp = np.loadtxt(path, delimiter=',').T
    cie = np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv', delimiter=',')
    nm = np.arange(380,781)
    xyz = cie[20:421,1:].copy()
    assert np.array_equal(nm,cie[20:421,0])
    xyz[[0,-1]] *= .5
    p = np.array([np.interp(nm,w,s) for s in hp])
    flux = 683*(p@xyz[:,1])
    return nm, xyz, p*(1000/flux[:,None])

if __name__ == '__main__':
    nm, xyz, p = lamps()
    v = 683*p@xyz
    assert np.allclose(v[:,1],1000,rtol=1e-12)
    red = 683*(p*np.where(nm>=610,.8,.05))@xyz[:,1]
    assert np.ptp(red)>50
    print('HP x y lm red_lm')
    for i,(a,b) in enumerate(zip(v,red),1):
        print(i,*(a[:2]/a.sum()),a[1],b)
