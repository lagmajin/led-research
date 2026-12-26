"""Isotropic single-scattering GGX dielectric approximation, vectorized."""
import numpy as np


def evaluate(n, wo, wi, f0, roughness):
    ni=np.maximum(np.sum(n*wi,axis=1),0)
    no=np.maximum(np.sum(n*wo,axis=1),0)
    h=wi+wo
    norm=np.linalg.norm(h,axis=1)
    h=h/np.maximum(norm[:,None],1e-20)
    nh=np.maximum(np.sum(n*h,axis=1),0)
    oh=np.maximum(np.sum(wo*h,axis=1),0)
    alpha=max(roughness*roughness,1e-4)
    a2=alpha*alpha
    D=a2/(np.pi*(nh*nh*(a2-1)+1)**2)
    def g1(c):
        return 2*c/(c+np.sqrt(a2+(1-a2)*c*c)+1e-30)
    fresnel=f0+(1-f0)*(1-oh)**5
    valid=(ni>0)&(no>0)&(oh>0)&(norm>1e-12)
    spec=np.where(valid,fresnel*D*g1(ni)*g1(no)/np.maximum(4*ni*no,1e-30),0.)
    pdf=np.where(valid,D*nh/np.maximum(4*oh,1e-30),0.)
    fi=f0+(1-f0)*(1-ni)**5
    fo=f0+(1-f0)*(1-no)**5
    return np.where(valid,(1-fi)*(1-fo),0.),spec,pdf


def sample_directions(n,wo,u,v,roughness):
    """Sample GGX NDF half-vector and reflect wo; may land below the surface."""
    tangent=np.cross(n,np.array([0.,0.,1.]))
    bad=np.linalg.norm(tangent,axis=1)<.01
    tangent[bad]=np.cross(n[bad],np.array([0.,1.,0.]))
    tangent/=np.linalg.norm(tangent,axis=1)[:,None]
    bitangent=np.cross(n,tangent)
    alpha=max(roughness*roughness,1e-4);a2=alpha*alpha
    cosh=np.sqrt((1-u)/(1+(a2-1)*u));sinh=np.sqrt(np.maximum(0,1-cosh*cosh));phi=2*np.pi*v
    h=cosh[:,None]*n+sinh[:,None]*(np.cos(phi)[:,None]*tangent+np.sin(phi)[:,None]*bitangent)
    return 2*np.sum(wo*h,axis=1)[:,None]*h-wo
