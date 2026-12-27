// Adjoint random walks for Fig. 3. Units are mm. The beam footprint is circular
// on the interface. Only one smooth boundary at z=0, material at z>0.
// The output excludes the common transmission and incident beam scale.
using u64 = unsigned long long;

struct Random {
    u64 state,inc;
    __device__ unsigned next(){
        // PCG-XSH-RR 64/32. Different odd increment for each path.
        u64 old=state;
        state=old*6364136223846793005ULL+inc;
        unsigned x=(unsigned)(((old>>18)^old)>>27);
        unsigned n=old>>59;
        return (x>>n)|(x<<((-n)&31));
    }
    __device__ Random(u64 id,u64 seed):state(0),inc(2*id+1){
        next();
        state+=seed*0x9E3779B97F4A7C15ULL+0x853C49E6748FEA9BULL;
        next();
        next();
    }
    __device__ float get(){
        return (float(next()>>9)+0.5f)*0x1p-23f;
    }
};

__device__ float fr(float u,float eta){
    float a=1-eta*eta*(1-u*u);
    if (a<=0) return 1;
    float v=sqrtf(a);
    float s=(eta*u-v)/(eta*u+v);
    float p=(u-eta*v)/(u+eta*v);
    return .5f*(s*s+p*p);
}

__device__ float terminal(float3 p,float3 d,float si,float ci,float t,float radius){
    float ox=p.x-p.z*(si/ci);
    float dx=d.x-d.z*(si/ci);
    float a=dx*dx+d.y*d.y;
    float b=dx*ox+d.y*p.y;
    float c=ox*ox+p.y*p.y-radius*radius;
    float h=b*b-a*c;
    float wall=(d.z<0) ? -p.z/d.z : 1.e20f;
    float l=0, r=wall;
    if (a<1.e-18f){
        if(c>0)return 0;
        if(d.z>=0)return expf(-t*p.z/ci)/(1+d.z/ci);
    }else{
        if(h<=0)return 0;
        float q=-b-copysignf(sqrtf(h),b);
        l=fmaxf(0.f,fminf(q/a,c/q));
        r=fminf(wall,fmaxf(q/a,c/q));
        if(r<=l)return 0;
    }
    float k=1+d.z/ci;
    float base=t*fmaxf(0.f,p.z/ci+k*(k<0?r:l));
    float delta=t*fabsf(k)*(r-l);
    float phi=delta<1.e-4f?1.f-.5f*delta:-expm1f(-delta)/delta;
    return t*(r-l)*expf(-base)*phi;
}

__device__ float3 hg(float3 d, float g, Random &rng){
    float u=rng.get(),w=1.f;
    if (g!=0.f) {
        float b=(1-g*g)/(1-g+2*g*u);
        w=fminf(1.f,fmaxf(-1.f,(1+g*g-b*b)/(2*g)));
    }else w=1-2*u;
    float sn,cs;
    sincosf(6.283185307179586f*rng.get(),&sn,&cs);
    float st=sqrtf(fmaxf(0.f,1-w*w));
    if (g==0.f)return make_float3(st*cs,st*sn,w);
    float sign=copysignf(1.f,d.z);
    float inv=1.f/(1.f+fabsf(d.z));
    float m=-d.x*d.y*inv;
    return make_float3(w*d.x+st*((1-d.x*d.x*inv)*cs+m*sign*sn),
                       w*d.y+st*(m*cs+sign*(1-d.y*d.y*inv)*sn),
                       w*d.z-st*(sign*d.x*cs+d.y*sn));
}

// One thread per independent path. Each block estimates the first collision,
// higher orders, their squared contributions, number of steps, and any overflow.
extern "C" __global__ void simulate(double *out,int count,int countAngles,
                int angleBase, unsigned long long seed, int conditional,
                float t,float rho,float g,float eta,float offset,float radius,float azimuth){
    int row=blockIdx.y;
    int ix=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=countAngles||ix>=count)return;
    int angleIndex=angleBase+row;
    Random rng(((u64)angleIndex<<37)+(u64)ix,seed);
    const float rad=0.017453292519943295f;
    float si=sinf(20*rad)/eta, ci=sqrtf(1-si*si);
    float so=sinf((angleIndex*5-75)*rad)/eta;
    float3 p=make_float3(offset,0,0);
    float3 d=make_float3(so*cosf(azimuth*rad),so*sinf(azimuth*rad),sqrtf(1-so*so));
    float single=0.f,multiple=0.f;
    int hits=0,steps=0;
    bool active=true;
    while(active && steps<2048){
        ++steps;
        float l=-logf(rng.get())/t;
        float3 end=make_float3(p.x+l*d.x,p.y+l*d.y,p.z+l*d.z);
        bool inside=end.z>=0;
        float q=0.f;
        if(conditional)q=terminal(p,d,si,ci,t,radius);
        else if(inside){
            float x=end.x-end.z*si/ci;
            if(x*x+end.y*end.y<=radius*radius)q=expf(-t*end.z/ci);
        }
        if(q>0){
            float ct=fminf(1.f,fmaxf(-1.f,-(d.x*si+d.z*ci)));
            float b=1+g*g-2*g*ct;
            float value=rho*q*(1-g*g)/(b*sqrtf(b));
            if(hits)multiple+=value;
            else single+=value;
        }
        if(inside){
            active=rng.get()<rho;
            if(active){
                p=end;
                d=hg(d,g,rng);
                ++hits;
            }
        }else{
            active=rng.get()<fr(-d.z,eta);
            if(active){
                l=-p.z/d.z;
                p=make_float3(p.x+l*d.x,p.y+l*d.y,0.f);
                d.z=-d.z;
            }
        }
    }
    double values[7]={single,multiple,double(single)*single,double(multiple)*multiple,
                      double(single+multiple)*(single+multiple),double(steps),double(active)};
    // One partial record per warp. Independent double reductions on the host.
    for(int j=0;j<7;j++){
        double v=values[j];
        for(int i=16;i>0;i/=2)v+=__shfl_down_sync(0xffffffff,v,i);
        if((ix&31)==0)out[((size_t)row*(count/32)+ix/32)*7+j]=v;
    }
}
