"""Two-interface refractive connection: geometry, Jacobian, MC estimates."""
import numpy as np
H=2.;t=.2;n=1.46;side=.6;albedo=.6;N=150000
def radius(theta):
 s=np.sin(theta);return H*np.tan(theta)+t*(s/n)/np.sqrt(1-(s/n)**2)
def derivative(theta):
 c=np.cos(theta);ct=np.sqrt(1-(np.sin(theta)/n)**2);return H/c**2+t*c/(n*ct**3)
def transmit(c,ct):
 rs=((c-n*ct)/(c+n*ct))**2;rp=((n*c-ct)/(n*c+ct))**2
 return ((1-rs)**2+(1-rp)**2)/2
print('angle_deg radius_m dr_dtheta finite_diff_abs_error T_primary')
for deg in (0,30,60,80):
 theta=np.deg2rad(deg);eps=1e-6;fd=(radius(theta+eps)-radius(theta-eps))/(2*eps);err=abs(fd-derivative(theta));ct=np.sqrt(1-(np.sin(theta)/n)**2)
 print(f'{deg:3d} {radius(theta):.9f} {derivative(theta):.9f} {err:.3e} {transmit(np.cos(theta),ct):.9f}')
 assert err<1e-7
print('seed area_estimate hemisphere_estimate bisection_max_residual_m')
rows=[]
for seed in range(12101,12109):
 rng=np.random.default_rng(seed);x=.5+(rng.random(N)-.5)*side;y=(rng.random(N)-.5)*side;r=np.hypot(x,y)
 lo=np.zeros(N);hi=np.full(N,np.pi/2-1e-12)
 for _ in range(38):
  mid=(lo+hi)/2;lt=radius(mid)<r;lo=np.where(lt,mid,lo);hi=np.where(lt,hi,mid)
 theta=(lo+hi)/2;c=np.cos(theta);ct=np.sqrt(1-(np.sin(theta)/n)**2);jac=np.sin(theta)/(r*derivative(theta))
 val=np.mean(albedo/np.pi*c*transmit(c,ct)*jac*side**2);res=np.max(np.abs(radius(theta)-r))
 c2=rng.random(N);phi=2*np.pi*rng.random(N);s2=np.sqrt(1-c2*c2);ct2=np.sqrt(1-(s2/n)**2);rr=H*s2/c2+t*s2/n/ct2
 hit=(np.abs(rr*np.cos(phi)-.5)<=side/2)&(np.abs(rr*np.sin(phi))<=side/2);other=np.mean(2*albedo*c2*transmit(c2,ct2)*hit)
 rows.append((val,other));print(f'{seed} {val:.12f} {other:.12f} {res:.3e}');assert res<1e-8
a=np.array(rows);d=a[:,0]-a[:,1];se=d.std(ddof=1)/np.sqrt(len(d))
print('summary area_mean hemisphere_mean diff diff_se area_seed_sd hemisphere_seed_sd')
print(f'{a[:,0].mean():.12f} {a[:,1].mean():.12f} {d.mean():.12f} {se:.12f} {a[:,0].std(ddof=1):.12f} {a[:,1].std(ddof=1):.12f}')
assert abs(d.mean())<5*se
