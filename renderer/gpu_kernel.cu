struct V{float x,y,z;};
__device__ V v(float x,float y,float z){return {x,y,z};}
__device__ V add(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ V sub(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ V mul(V a,float b){return v(a.x*b,a.y*b,a.z*b);}
__device__ float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V cross(V a,V b){return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ V unit(V a){return mul(a,rsqrtf(fmaxf(dot(a,a),1.e-30f)));}
__device__ float clip(float a,float lo,float hi){return fminf(fmaxf(a,lo),hi);}
__device__ unsigned mixbits(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}
__device__ float rnd(unsigned &s){s^=s<<13;s^=s>>17;s^=s<<5;return (s>>8)*5.960464477539063e-8f;}
__device__ float ray_sphere(V p,V d){V oc=sub(p,v(0,0,.65f));float b=dot(oc,d),h=b*b-dot(oc,oc)+.65f*.65f;if(h<0)return 1.e30f;float t=-b-sqrtf(h);return t>1.e-5f?t:1.e30f;}
struct Hit {V p,n;int id;};
__device__ Hit hit(V p,V d,float length,float width){
 float best=1.e30f;int id=0;float s[6]={-p.z/d.z,(4.f-p.z)/d.z,(-3.f-p.x)/d.x,(3.f-p.x)/d.x,(-3.f-p.y)/d.y,(3.f-p.y)/d.y};
 float orient[6]={-d.z,d.z,-d.x,d.x,-d.y,d.y};
 for(int i=0;i<6;i++)if(orient[i]>1.e-12f&&s[i]>1.e-5f&&s[i]<best){best=s[i];id=i;}
 float st=ray_sphere(p,d);if(st<best){best=st;id=6;}
 if(d.z>1.e-12f){float t=(3.99f-p.z)/d.z;V q=add(p,mul(d,t));if(t>1.e-5f&&t<best&&fabsf(q.x)<=length*.5f&&fabsf(q.y)<=width*.5f){best=t;id=7;}}
 V pos=add(p,mul(d,best)),norms[6]={v(0,0,1),v(0,0,-1),v(1,0,0),v(-1,0,0),v(0,1,0),v(0,-1,0)};
 V n=id<6?norms[id]:(id==6?mul(sub(pos,v(0,0,.65f)),1.f/.65f):v(0,0,-1));return {pos,n,id};
}
__device__ void basis(V n,V &t,V &b){t=cross(n,v(0,0,1));if(dot(t,t)<.0001f)t=cross(n,v(0,1,0));t=unit(t);b=cross(n,t);}
__device__ V local(V w,V n){V t,b;basis(n,t,b);return v(dot(w,t),dot(w,b),dot(w,n));}
__device__ float brdf(V wo,V wi,int il,float fw,const float*table,int nw){
 float ti=acosf(clip(wi.z,0,1))*57.2957795f,to=acosf(clip(wo.z,0,1))*57.2957795f;
 float da=fabsf((atan2f(wi.y,wi.x)-atan2f(wo.y,wo.x))*57.2957795f);if(da>180)da=360-da;
 float x=clip(ti/3,0,24),y=clip(to/2.5f,0,27),z=clip(da/5,0,36);int i=min((int)x,23),j=min((int)y,26),k=min((int)z,35);x-=i;y-=j;z-=k;
 float ans=0.f;
 for(int a=0;a<2;a++)for(int b=0;b<2;b++)for(int c=0;c<2;c++){
  int at=((((i+a)*28+j+b)*37+k+c)*nw+il);float q=table[at]*(1-fw)+table[at+1]*fw;
  ans+=(a?x:1-x)*(b?y:1-y)*(c?z:1-z)*q;
 }return ans;
}
__device__ float profile(V wi,const float*ies,int nv,int nh,float maxv){
 float gamma=acosf(clip(wi.z,-1,1))*57.2957795f;float phi=atan2f(-wi.y,-wi.x)*57.2957795f;if(phi<0)phi+=360;phi=fmodf(phi,180.f);if(phi>90)phi=180-phi;
 float gx=clip(gamma*2,0,nv-1),cx=clip(phi/22.5f,0,nh-1);int j=min((int)gx,nv-2),i=min((int)cx,nh-2);float g=gx-j,c=cx-i;
 return ((1-c)*((1-g)*ies[i*nv+j]+g*ies[i*nv+j+1])+c*((1-g)*ies[(i+1)*nv+j]+g*ies[(i+1)*nv+j+1]))/maxv;
}
extern "C" __global__ void render(float*out,float*tailout,int tail_after,int W,int H,int S,int K,unsigned seed,float length,float width,const float*ies,int nv,int nh,float maxv,float scale,const float*table,int nw,const float*spd_cdf,const float*xyz,const float*rho,const int*wi0,const float*wf,int ns,int rr_start,float rr_prob,int jitter,int pixel_offset,int pixel_end){
 int pixel=pixel_offset+blockIdx.x*blockDim.x+threadIdx.x;if(pixel>=pixel_end||pixel>=W*H)return;int px=pixel%W,py=pixel/W;V camera=v(0,-7,3.2f),target=v(0,0,1.45f),forward=unit(sub(target,camera)),right=unit(cross(forward,v(0,0,1))),up=cross(right,forward);float X=0,Y=0,Z=0;
#ifdef COLLECT_TAIL
 float TX=0,TY=0,TZ=0;
#endif
 for(int sample=0;sample<S;sample++){
  unsigned state=mixbits(seed^mixbits((unsigned)pixel+1)^mixbits((unsigned)sample+0x9e3779b9u));if(!state)state=1;
  float xx=((float)px+(jitter?rnd(state):.5f)-W*.5f)/(H*.5f);float yy=(H*.5f-((float)py+(jitter?rnd(state):.5f)))/(H*.5f);V d=unit(add(forward,add(mul(right,xx*.62f),mul(up,yy*.62f))));float entry=(-3-camera.y)/d.y;V op=add(camera,mul(d,entry));if(!(entry>0&&fabsf(op.x)<3&&op.z>0&&op.z<4))continue;
  float u=((float)sample+rnd(state))/S;int low=0,hi=ns-1;while(low<hi){int mid=(low+hi)>>1;if(spd_cdf[mid]<u)low=mid+1;else hi=mid;}int wave=low;float wX=xyz[3*wave],wY=xyz[3*wave+1],wZ=xyz[3*wave+2];int il=wi0[wave];float fw=wf[wave];
  Hit h=hit(camera,d,length,width);V wo=mul(d,-1);float through=1;
  if(h.id==7){float mu=fmaxf(d.z,0.f);float emission=scale*profile(d,ies,nv,nh,maxv)/(length*width*fmaxf(mu,0.0871557427f));X+=wX*emission;Y+=wY*emission;Z+=wZ*emission;continue;}
  for(int depth=0;depth<=K;depth++){
   V lp=v((rnd(state)-.5f)*length,(rnd(state)-.5f)*width,3.99f),dl=sub(lp,h.p);float distance=sqrtf(dot(dl,dl));V in=mul(dl,1.f/distance);float cost=fmaxf(dot(h.n,in),0.f),mu=fmaxf(in.z,0.f);float visible=ray_sphere(add(h.p,mul(h.n,1.e-5f)),in)>=distance-1.e-5f?1.f:0.f;
   float strength=scale*profile(in,ies,nv,nh,maxv)*mu/fmaxf(mu,0.0871557427f);
   int measured=h.id==0||h.id==2;int mat=(h.id==3?3:(h.id==2?2:1));if(h.id==0)mat=0;
   float f=measured?brdf(local(wo,h.n),local(in,h.n),il,fw,table,nw):rho[mat*ns+wave]*0.3183098861837907f;
   float weight=through*visible*cost*strength/(distance*distance)*f;X+=wX*weight;Y+=wY*weight;Z+=wZ*weight;
#ifdef COLLECT_TAIL
   if(depth>tail_after){TX+=wX*weight;TY+=wY*weight;TZ+=wZ*weight;}
#endif
   if(depth==K)break;
   if(depth>=rr_start){if(rnd(state)>=rr_prob)break;through/=rr_prob;}
   float r=rnd(state),phi=6.283185307179586f*rnd(state),sn=sqrtf(r),co=sqrtf(1-r);V t,b;basis(h.n,t,b);d=add(mul(h.n,co),add(mul(t,sn*cosf(phi)),mul(b,sn*sinf(phi))));
   f=measured?brdf(local(wo,h.n),local(d,h.n),il,fw,table,nw):rho[mat*ns+wave]*0.3183098861837907f;through*=f*3.141592653589793f;
   h=hit(add(h.p,mul(h.n,1.e-5f)),d,length,width);if(h.id==7)break;wo=mul(d,-1);
  }
 }
 out[3*pixel]=X/S;out[3*pixel+1]=Y/S;out[3*pixel+2]=Z/S;
#ifdef COLLECT_TAIL
 tailout[3*pixel]=TX/S;tailout[3*pixel+1]=TY/S;tailout[3*pixel+2]=TZ/S;
#endif
}
