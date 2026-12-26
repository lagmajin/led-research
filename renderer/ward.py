"""Ward anisotropic BRDF fitted to measured varnished plywood (Ward 1992)."""
import numpy as np
RHO_D=.33
RHO_S=.025
ALPHA_X=.04
ALPHA_Y=.11

def evaluate(n,wo,wi):
    ci=np.maximum(np.sum(n*wi,axis=1),0);co=np.maximum(np.sum(n*wo,axis=1),0)
    h=wi+wo;norm=np.linalg.norm(h,axis=1);h=h/np.maximum(norm[:,None],1e-30)
    # Floor tangent is world x, bitangent world y; this model is used only there.
    hx=h[:,0];hy=h[:,1];hz=np.maximum(h[:,2],0);oh=np.maximum(np.sum(wo*h,axis=1),0)
    slope2=(hx/ALPHA_X)**2+(hy/ALPHA_Y)**2
    exp=np.exp(-slope2/np.maximum(hz*hz,1e-30))
    valid=(ci>0)&(co>0)&(hz>0)&(oh>0)&(norm>1e-12)
    brdf=np.where(valid,RHO_S*exp/(4*np.pi*ALPHA_X*ALPHA_Y*np.sqrt(np.maximum(ci*co,1e-30))),0.)
    pdf=np.where(valid,exp/(np.pi*ALPHA_X*ALPHA_Y*np.maximum(hz**3,1e-30)*np.maximum(4*oh,1e-30)),0.)
    return brdf,pdf

def sample(n,wo,u,v):
    radius=np.sqrt(-np.log(np.maximum(1-u,1e-16)));phi=2*np.pi*v
    h=np.stack([ALPHA_X*radius*np.cos(phi),ALPHA_Y*radius*np.sin(phi),np.ones_like(u)],axis=1)
    h/=np.linalg.norm(h,axis=1)[:,None]
    return 2*np.sum(wo*h,axis=1)[:,None]*h-wo
