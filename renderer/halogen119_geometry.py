"""Assumed fused-silica capsule and bent support leads, dimensions in metres."""
from pathlib import Path
import numpy as np
import halogen117_trace as old

R_OUT=.0038
THICKNESS=.0005
CENTER=.0275
HALF_STRAIGHT=.0045
GLASS_IOR=1.46
WIRE_RADIUS=.00016


def capsule_mesh(path, facets=64, latitudes=12):
    """Closed shell: outer surface points out, inner surface points to cavity."""
    vertices=[];faces=[]
    def surface(radius,reverse):
        offset=len(vertices); prof=[]
        for a in np.linspace(-np.pi/2,0,latitudes+1)[1:]:
            prof.append((radius*np.cos(a),CENTER-HALF_STRAIGHT+radius*np.sin(a)))
        prof.append((radius,CENTER+HALF_STRAIGHT))
        for a in np.linspace(0,np.pi/2,latitudes+1)[1:-1]:
            prof.append((radius*np.cos(a),CENTER+HALF_STRAIGHT+radius*np.sin(a)))
        bottom=len(vertices);vertices.append((0,0,CENTER-HALF_STRAIGHT-radius))
        rings=[]
        for r,z in prof:
            start=len(vertices);rings.append(start)
            vertices.extend((r*np.cos(t),r*np.sin(t),z) for t in np.arange(facets)*2*np.pi/facets)
        top=len(vertices);vertices.append((0,0,CENTER+HALF_STRAIGHT+radius))
        def add(a,b,c):faces.append((a,c,b) if reverse else (a,b,c))
        for j in range(facets):
            k=(j+1)%facets;add(bottom,rings[0]+k,rings[0]+j)
        for lo,hi in zip(rings[:-1],rings[1:]):
            for j in range(facets):
                k=(j+1)%facets;add(lo+j,lo+k,hi+j);add(lo+k,hi+k,hi+j)
        for j in range(facets):
            k=(j+1)%facets;add(top,rings[-1]+j,rings[-1]+k)
    surface(R_OUT,False);surface(R_OUT-THICKNESS,True)
    path=Path(path)
    with path.open('w',newline='\n') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for v in vertices:f.write('%g %g %g\n'%v)
        for face in faces:f.write('3 %d %d %d\n'%face)


def leads(tilt_deg=5.):
    """Two black wire polylines, including an assumed leftward bend."""
    p=old.coil_points(tilt_deg)
    return [np.stack((p[0],[-.0022,-.0018,.0235],[-.0030,-.0024,.0190])),
            np.stack((p[-1],[.0015,.0018,.0350],[.0020,.0020,.0390]))]


def add_shapes(obj,mi,mesh,origin=(0.,0.,0.),capsule=True,lead=True,prefix='',tilt_deg=5.):
    origin=np.asarray(origin,dtype=float)
    if capsule:
        obj[prefix+'capsule']={'type':'ply','filename':str(Path(mesh).resolve()),'to_world':mi.ScalarTransform4f.translate(origin.tolist()),'bsdf':{'type':'dielectric','int_ior':GLASS_IOR,'ext_ior':1.0}}
    if lead:
        for i,line in enumerate(leads(tilt_deg)):
            for j,(a,b) in enumerate(zip(line[:-1],line[1:])):
                obj[f'{prefix}lead{i}_{j}']={'type':'cylinder','p0':(a+origin).tolist(),'p1':(b+origin).tolist(),'radius':WIRE_RADIUS,'bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':0}}}
