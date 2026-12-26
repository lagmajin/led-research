"""Strict EULUMDAT subset and far-field-to-area reconstruction."""
from pathlib import Path
import numpy as np


class Eulumdat:
    def __init__(self,path):
        lines=Path(path).read_text(encoding='utf-8-sig').splitlines()
        if not (int(lines[2])==4 and int(lines[3])==100 and int(lines[5])==115 and int(lines[25])==1):
            raise ValueError('unsupported EULUMDAT header')
        c=np.array(lines[42:142],float);gamma=np.array(lines[142:257],float)
        self.values=np.array(lines[257:],float).reshape(26,115)
        if not (np.allclose(c[:26],np.arange(26)*3.6) and np.allclose(gamma,np.arange(115)) and np.isfinite(self.values).all() and np.all(self.values>=0) and self.values.max()>0):
            raise ValueError('unsupported angles or invalid values')
        self.maximum=self.values.max()

    def shape(self,v):
        gamma=np.degrees(np.arccos(np.clip(v[:,2],-1,1)))
        phi=np.mod(np.degrees(np.arctan2(-v[:,1],-v[:,0])),180);phi=np.minimum(phi,180-phi)
        f=phi/3.6;i=np.minimum(f.astype(int),24);a=f-i;g=np.minimum(gamma,114);j=np.minimum(g.astype(int),113);t=g-j;cd=self.values
        val=(1-a)*((1-t)*cd[i,j]+t*cd[i,j+1])+a*((1-t)*cd[i+1,j]+t*cd[i+1,j+1])
        return np.where(gamma<=114,val/self.maximum,0.)


def area_scale(profile,cap_degrees=85.,n_mu=128,n_phi=360):
    nodes,weights0=np.polynomial.legendre.leggauss(n_mu)
    cap=np.cos(np.radians(cap_degrees))
    mu=np.concatenate([(nodes+1)*cap/2,cap+(nodes+1)*(1-cap)/2])
    weights=np.concatenate([weights0*cap/2,weights0*(1-cap)/2])
    phi=(np.arange(n_phi)+.5)*2*np.pi/n_phi
    mm,pp=np.meshgrid(mu,phi,indexing='ij');r=np.sqrt(1-mm*mm)
    vectors=np.stack([r*np.cos(pp),r*np.sin(pp),mm],axis=-1).reshape(-1,3)
    cap=np.cos(np.radians(cap_degrees))
    values=profile(vectors).reshape(len(mu),n_phi)
    integral=np.sum(values*(mu/np.maximum(mu,cap))[:,None]*weights[:,None])*2*np.pi/n_phi
    if not np.isfinite(integral) or integral<=0:raise ValueError('no positive downward flux')
    return 4*np.pi/integral,integral


def area_strength(profile,wi,scale,cap_degrees=85.):
    mu=np.maximum(wi[:,2],0);cap=np.cos(np.radians(cap_degrees))
    return scale*profile(wi)*mu/np.maximum(mu,cap)

class IESFullTypeC:
    """LM-63 Type C, full 0..360 or quarter-symmetric 0..90 azimuth."""
    def __init__(self,path):
        raw=Path(path).read_text(encoding='utf-8-sig')
        if 'TILT=NONE' not in raw: raise ValueError('only TILT=NONE supported')
        t=np.fromstring(raw.split('TILT=NONE',1)[1],sep=' ')
        if len(t)<13: raise ValueError('incomplete IES')
        nv,nh,typ=map(int,t[3:6]); factor=t[2]
        if typ!=1 or nv<2 or nh<2 or len(t)!=13+nv+nh+nv*nh: raise ValueError('unsupported IES Type C dimensions')
        self.vertical=t[13:13+nv];self.horizontal=t[13+nv:13+nv+nh]
        self.values=t[13+nv+nh:].reshape(nh,nv)*factor
        if not (np.isclose(self.vertical[0],0) and np.isclose(self.vertical[-1],180) and np.isclose(self.horizontal[0],0) and (np.isclose(self.horizontal[-1],360) or np.isclose(self.horizontal[-1],90)) and np.all(np.diff(self.vertical)>0) and np.all(np.diff(self.horizontal)>0) and np.isfinite(self.values).all() and np.all(self.values>=0) and self.values.max()>0): raise ValueError('unsupported IES angular coverage or invalid intensity')
        self.maximum=self.values.max()
        self.quarter=np.isclose(self.horizontal[-1],90)
    def shape(self,v):
        g=np.degrees(np.arccos(np.clip(v[:,2],-1,1)))
        c=np.mod(np.degrees(np.arctan2(-v[:,1],-v[:,0])),360)
        if self.quarter: c=np.minimum(np.mod(c,180),180-np.mod(c,180))
        i=np.clip(np.searchsorted(self.horizontal,c,side='right')-1,0,len(self.horizontal)-2)
        j=np.clip(np.searchsorted(self.vertical,g,side='right')-1,0,len(self.vertical)-2)
        a=(c-self.horizontal[i])/(self.horizontal[i+1]-self.horizontal[i]);b=(g-self.vertical[j])/(self.vertical[j+1]-self.vertical[j])
        x=self.values
        return ((1-a)*((1-b)*x[i,j]+b*x[i,j+1])+a*((1-b)*x[i+1,j]+b*x[i+1,j+1]))/self.maximum
