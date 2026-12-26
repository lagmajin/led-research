"""Task 70 glazing CAD mesh and approximate spectral thin-glass BSDF.

Geometry and spectrum: Geisler-Moroder et al., Task 70 reference models v2,
CC BY 4.0, https://doi.org/10.5281/zenodo.20344638. Spectrum is OPTICS
calculated, not in-situ measured. No angle-dependent glazing data fitted.
"""
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/'local-data/task70'


def write_glazing(rh, out):
    model=rh.File3dm.Read(str(DATA/'t70_reference_office_lab518.3dm'))
    if model is None: raise FileNotFoundError('Task 70 Rhino file')
    vertices=[]; triangles=[]
    for obj in model.Objects:
        if model.Layers[obj.Attributes.LayerIndex].Name != 'glazing': continue
        for face in obj.Geometry.Faces:
            mesh=face.GetMesh(rh.MeshType.Render)
            if mesh is None: continue
            base=len(vertices)
            vertices.extend((p.X,p.Y,p.Z) for p in mesh.Vertices)
            for a,b,c,d in mesh.Faces:
                triangles.append((base+a,base+b,base+c))
                if c!=d: triangles.append((base+a,base+c,base+d))
    vertices=np.asarray(vertices,np.float64); triangles=np.asarray(triangles,np.int32)
    if len(vertices)==0 or len(triangles)==0: raise RuntimeError('No glazing meshes')
    a,b,c=vertices[triangles[:,0]],vertices[triangles[:,1]],vertices[triangles[:,2]]
    cross=np.cross(b-a,c-a)
    area=float(np.linalg.norm(cross,axis=1).sum()/2)
    # Normals are oriented from exterior to interior (+x).
    bad=cross[:,0]<0;triangles[bad]=triangles[bad][:,[0,2,1]]
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',encoding='ascii',newline='\n') as fp:
        fp.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(triangles)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(fp,vertices,fmt='%.8f')
        np.savetxt(fp,np.c_[np.full(len(triangles),3),triangles],fmt='%d')
    print('window area_m2',area,'vertices',len(vertices),'triangles',len(triangles),flush=True)
    return area


def glass_bsdf():
    a=np.loadtxt(DATA/'BauIng_518_Window_t_vis.csv',delimiter=',',skiprows=1)
    assert a.shape==(81,2) and np.all(np.diff(a[:,0])==5) and np.all((a[:,1]>=0)&(a[:,1]<=1))
    wave=np.arange(380,731,5)
    tau=np.interp(wave,a[:,0],a[:,1]); n=1.5
    f=((n-1)/(n+1))**2
    # Normal-incidence transmission of a lossless two-interface thin dielectric.
    base=(1-f)/(1+f)
    scale=tau/base
    assert np.max(scale)<=1
    values=', '.join(str(float(v)) for v in scale)
    return {'type':'thindielectric','int_ior':n,'ext_ior':1.,
            'specular_transmittance':{'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':values}}


def scene_entry(filename):
    return {'type':'ply','filename':str(filename), 'bsdf':glass_bsdf()}

if __name__=='__main__':
    import rhino3dm as rh
    out=HERE/'local-data/task70/window_surface.ply'
    area=write_glazing(rh,out)
    assert 6.0 < area < 6.4
    w=np.loadtxt(DATA/'BauIng_518_Window_t_vis.csv',delimiter=',',skiprows=1)
    n=1.5;f=((n-1)/(n+1))**2;base=(1-f)/(1+f)
    print('normal Fresnel F',f,'thin glass T',base,'source T range',w[:,1].min(),w[:,1].max())
    print('normal transmittance scale check',np.max(np.abs(base*(w[:,1]/base)-w[:,1])))

def diffuse_daylight_entry(mi, filename, scale=0.04):
    """Approximate uniform overcast D65 sky transmitted by the Task70 glazing.

    Emits only from the measured CAD window planes into the room. This means
    standard D65 illumination (not observed weather), normally incident
    spectral OPTICS transmittance independent of direction, and no reflected
    glass, view through the window, sky texture, or direct solar beam. The
    source scale is relative to the office lamp, not an absolute radiance.
    """
    if scale<0 or not np.isfinite(scale): raise ValueError('invalid daylight scale')
    data=np.loadtxt(DATA/'BauIng_518_Window_t_vis.csv',delimiter=',',skiprows=1)
    wave=np.arange(380,731,5)
    t=np.interp(wave,data[:,0],data[:,1])
    d65=mi.load_dict({'type':'d65'})
    vals=[]
    for j in range(0,len(wave),4):
        w=wave[np.minimum(np.arange(j,j+4),len(wave)-1)]
        si=mi.SurfaceInteraction3f();si.wavelengths=mi.Spectrum(*[float(x) for x in w])
        vals.extend(np.asarray(d65.eval(si),dtype=float).reshape(-1)[:min(4,len(wave)-j)])
    values=np.asarray(vals)*t*scale
    assert np.all(np.isfinite(values)) and np.all(values>=0)
    spd={'type':'regular','wavelength_min':380.,'wavelength_max':730.,
         'values':', '.join(str(float(v)) for v in values)}
    return {'type':'ply','filename':str(filename), 'emitter':{'type':'area','radiance':spd}}
