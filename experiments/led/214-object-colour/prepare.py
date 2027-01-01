"""Generate local inputs and independent reference results with colour-science 0.4.7."""
import colour as c
import numpy as np
from scipy.optimize import least_squares

w = np.arange(380, 731, 5)
M = c.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'][w]
cards = c.SDS_COLOURCHECKERS['BabelColor Average']
R = np.column_stack([np.interp(w, s.wavelengths, s.values) for s in cards.values()])
columns = [w, *M.T, *R.T]
names = ['nm','xbar','ybar','zbar',*cards]
refs = []
for key in ['Phosphor LED YAG','Luxeon WW 2880']:
    sd = c.SDS_LIGHT_SOURCES[key]
    print(key, c.colour_rendering_index(sd))
    s = sd[w] / sd[w].max()
    def model(p):
        a,b,d,e,f,g,h = p[:7]
        return (a*np.exp(-.5*((w-b)/d)**2) +
                e*np.exp(-.5*((w-f)/np.where(w<f,g,h))**2) +
                (p[7]*np.exp(-.5*((w-p[8])/p[9])**2) if len(p)>7 else 0))
    p = [1,450,12,.6,560,40,60]
    lo = [0,430,5,0,510,15,15]
    hi = [2,480,30,2,610,100,100]
    spectra = [s]
    for i in range(2):
        starts = [p, [.2,450,12,.8,590,65,45,*p[7:]], [.4,460,10,.7,540,35,65,*p[7:]]]
        p = min((least_squares(lambda t:model(t)-s,x,bounds=(lo,hi)) for x in starts),key=lambda r:r.cost).x
        spectra.append(model(p))
        print(p)
        p = [*p,.2,630,25]
        lo += [0,600,8]
        hi += [2,690,70]
    for label,t in zip(['source','single','red'],spectra):
        columns.append(t)
        names.append(key+' '+label)
        t = t/(t@M[:,1])
        if label=='source':
            white = c.XYZ_to_xy(t@M)
        xyz = R.T@(t[:,None]*M)
        lab = c.XYZ_to_Lab(xyz,white)
        if label=='source':
            base = lab
        refs.extend(np.c_[xyz,c.delta_E(base,lab),np.tile(t@M,(24,1))])
np.savetxt('spectra.csv',np.array(columns).T,delimiter=',',header=','.join(names))
np.savetxt('reference.csv',refs,delimiter=',',header='X,Y,Z,DE00,Xw,Yw,Zw')
