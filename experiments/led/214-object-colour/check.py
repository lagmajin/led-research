"""Validate derived XYZ and CIEDE2000 results with NumPy."""
from pathlib import Path
import numpy as np


def de00(first, second):
    L, a, b = np.stack([first, second]).T
    C = np.hypot(a, b).mean(axis=1)
    def ratio(c):
        return np.sqrt(c**7/(c**7+25**7))
    ap = a*(1+.5*(1-ratio(C)))[:, None]
    cp = np.hypot(ap, b)
    h = np.degrees(np.arctan2(b, ap)) % 360
    def cos(x):
        return np.cos(np.radians(x))
    def diff(x):
        return x[:, 1]-x[:, 0]
    prod = cp.prod(axis=1)
    dh = diff(h)
    dh = np.where(abs(dh)>180, dh-360*np.sign(dh), dh)
    H = h.mean(axis=1)
    H = np.where(abs(diff(h))>180, (H+180)%360, H)
    H = np.where(prod==0, h.sum(axis=1), H)
    T = 1-.17*cos(H-30)+.24*cos(2*H)+.32*cos(3*H+6)-.20*cos(4*H-63)
    C = cp.mean(axis=1)
    q = (L.mean(axis=1)-50)**2
    dl = diff(L)/(1+.015*q/np.sqrt(20+q))
    dc = diff(cp)/(1+.045*C)
    dH = 2*np.sqrt(prod)*np.sin(np.radians(dh/2))/(1+.015*C*T)
    rt = -2*ratio(C)*np.sin(np.radians(60*np.exp(-((H-275)/25)**2)))
    return np.sqrt(dl**2+dc**2+dH**2+rt*dc*dH)


data = np.loadtxt(Path(__file__).with_name('reference.csv'), delimiter=',').reshape(2,3,24,7)
for name, group in zip(['YAG','Luxeon'],data):
    white = group[0,0,4:]
    for label, rows in zip(['source','single','red'],group):
        W = rows[0,4:]
        assert np.allclose(W[1],1)
        t = rows[:,:3]/white
        d = 6/29
        x,y,z = np.where(t>d**3,np.cbrt(t),t/(3*d*d)+4/29).T
        lab = np.c_[116*y-16,500*(x-y),200*(y-z)]
        if label=='source':
            base = lab
        e = de00(base,lab)
        np.testing.assert_allclose(e, rows[:,3], atol=1e-9)
        if label=='single':
            single = e
            assert e.max() < .3 if name=="YAG" else e.max() > 2
        if label=='red':
            assert sum(e>single) == (12 if name=="YAG" else 2)
            assert (e.mean()<single.mean()) == (name=="Luxeon")
            print('worse',sum(e>single))
        print(name,label,*(f'{v:.5f}' for v in [*(W/W.sum())[:2],W[1],e.mean(),np.median(e),e.max()]),e.argmax()+1)
