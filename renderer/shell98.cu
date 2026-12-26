#ifndef BANDS
#define BANDS 32
#endif
__device__ float3 add(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ float3 mul(float3 a,float f){return make_float3(a.x*f,a.y*f,a.z*f);}
__device__ float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ float3 unit(float3 a){return mul(a,rsqrtf(dot(a,a)));}
__device__ float3 cross3(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
// Counter-based, disjoint sample coordinates within each launch.
// Mix seed, condition and ray in separate 64-bit fields.
typedef unsigned long long State;
__device__ State stream(unsigned seed,unsigned i,unsigned j){
    return ((State)seed<<44) | ((State)i<<34) | ((State)j<<14);
}
__device__ float rnd(State &s){
    State z=(++s)*0x9e3779b97f4a7c15ULL;
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    z^=z>>31;
    return (float(z>>41)+.5f)*0x1p-23f;
}
__device__ float3 scatter(float3 d,State &s){
    float g=.60f, k=(1-g*g)/(1-g+2*g*rnd(s));
    float c=(1+g*g-k*k)/(2*g),a=6.28318531f*rnd(s);
    float3 x=unit(cross3(d,fabsf(d.z)<.9f?make_float3(0,0,1):make_float3(1,0,0)));
    return unit(add(mul(d,c),mul(add(mul(x,cosf(a)),mul(cross3(d,x),sinf(a))),sqrtf(fmaxf(0,1-c*c)))));
}
extern "C" __global__ void transport(const float *q,float *out,unsigned seed,int limit){
    int i=blockIdx.y,j=blockIdx.x*blockDim.x+threadIdx.x;
    State state=stream(seed,i,j);
    float radius=103.f,inner=radius-q[3*i],ms=q[3*i+1],ma=q[3*i+2];
    float c=sqrtf(rnd(state)),w=1;
    float3 p=make_float3(0,0,inner),d=make_float3(sqrtf(1-c*c),0,c);
    bool glass=false,done=false;
    int collisions=0;
    for(int it=0;it<limit;it++){
        bool outer=false;
        if(glass){
            float b=dot(p,d),r=dot(p,p),h=b*b+inner*inner-r;
            outer=!(b<0&&h>0);
            float wall=outer?-b+sqrtf(fmaxf(0,b*b+radius*radius-r)):-b-sqrtf(h);
            wall=fmaxf(0,wall);
            float free=-logf(rnd(state))/ms;
            float t=fminf(free,wall);
            w*=expf(-ma*t);
            p=add(p,mul(d,t));
            if(free<wall){d=scatter(d,state);collisions++;continue;}
        }
        float3 n=unit(p);
        p=mul(n,outer?radius:inner);
        if(glass&&!outer)n=mul(n,-1);
        float ci=fminf(1,fmaxf(0,dot(n,d))),eta=glass?1.5f:1.f/1.5f;
        float h=1-eta*eta*(1-ci*ci);
        bool refl=h<=0;
        float ct=sqrtf(fmaxf(0,h));
        if(!refl){
            float a=(eta*ci-ct)/(eta*ci+ct),b=(ci-eta*ct)/(ci+eta*ct);
            refl=rnd(state)<.5f*(a*a+b*b);
        }
        if(refl)d=unit(add(d,mul(n,-2*ci)));
        else{
            if(outer){done=true;break;}
            d=unit(add(mul(d,eta),mul(n,ct-eta*ci)));
            glass=!glass;
        }
        if(!glass)p=add(p,mul(d,-2*dot(p,d)));
    }
    float x=fminf(1,fmaxf(-1,p.z/radius)),a=1,b=x;
    if(!done)w=0;
    for(int k=0;k<BANDS+2;k++){
        float v=k==BANDS?float(!done):k==BANDS+1?float(done&&collisions>=2):w*a;
        for(int l=16;l;l/=2)v+=__shfl_down_sync(0xffffffff,v,l);
        if((threadIdx.x%32)==0)atomicAdd(out+((i*gridDim.x+blockIdx.x)*(BANDS+2)+k),v);
        float t=((2*k+3)*x*b-(k+1)*a)/(k+2);a=b;b=t;
    }
}

// Normal-incidence integrating-sphere comparison on an infinite plane slab.
extern "C" __global__ void slab(const float *q,float *out,unsigned seed){
    int i=blockIdx.y,j=blockIdx.x*256+threadIdx.x;
    State s=stream(seed,i,j);
    float w=.96f,z=0,T=0,ballistic=0;
    float3 d=make_float3(0,0,1);
    for(int k=0;k<4096;k++){
        float wall=((d.z>0?q[3*i]:0)-z)/d.z;
        float free=-logf(rnd(s))/q[3*i+1];
        w*=expf(-q[3*i+2]*fminf(wall,free));
        if(free<wall){z+=d.z*free;d=scatter(d,s);continue;}
        z=d.z>0?q[3*i]:0;
        float ci=fabsf(d.z),h=1-2.25f*(1-ci*ci);
        if(h>0){
            float ct=sqrtf(h),a=(1.5f*ci-ct)/(1.5f*ci+ct),b=(ci-1.5f*ct)/(ci+1.5f*ct);
            if(rnd(s)>.5f*(a*a+b*b)){
                if(d.z>0){T=w;if(k==0)ballistic=w;}
                break;
            }
        }
        d.z=-d.z;
    }
    for(int l=16;l;l/=2){
        T+=__shfl_down_sync(0xffffffff,T,l);
        ballistic+=__shfl_down_sync(0xffffffff,ballistic,l);
    }
    if(threadIdx.x%32==0){
        atomicAdd(out+2*(i*gridDim.x+blockIdx.x),T);
        atomicAdd(out+2*(i*gridDim.x+blockIdx.x)+1,ballistic);
    }
}

extern "C" __global__ void lut_interp(const float *q,const float *lut,float *out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*32)return;
    int cell=0;
    float weight[3];
    for(int d=0;d<3;d++){
        float v=q[3*(i/32)+d];
        float u=6*(d==0?logf(v)/logf(4.f):d==1?logf(v/.25f)/logf(14.f):logf(v/.001f)/logf(100.f));
        int a=min(5,max(0,int(u)));
        cell=7*cell+a;
        weight[d]=u-a;
    }
    float value=0;
    for(int j=0;j<8;j++){
        int b=cell+(j&1)+7*((j>>1)&1)+49*(j>>2);
        value+=lut[32*b+i%32]*(j&1?weight[2]:1-weight[2])*(j&2?weight[1]:1-weight[1])*(j&4?weight[0]:1-weight[0]);
    }
    out[i]=value;
}
