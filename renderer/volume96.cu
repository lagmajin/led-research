__device__ float interp(const float *m,float x,float y) {
    int i=max(0,min(63,int(x))),j=max(0,min(31,int(y)));
    m+=65*j+i;x-=i;y-=j;
    return (1-y)*((1-x)*m[0]+x*m[1])+y*((1-x)*m[65]+x*m[66]);
}
extern "C" __global__ void evaluate(const float *u,const float *q,const float *m,float *out,int n,int phase,int stride){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
#if MODE==3
    unsigned h=i*747796405u+2891336453u;
    h=((h>>((h>>28)+4))^h)*277803737u;
    i=4*i+(((h^(h>>22))+phase)&3);
#endif
    if(i>=n)return;
    q+=(i/stride)*10;
    float a=.68f*u[3*i]-.7332121112f*u[3*i+1],b=.7332121112f*u[3*i]+.68f*u[3*i+1],c=u[3*i+2];
    float S=q[7]*q[8],K=q[7]*q[9],T,B,F=0;
    int shape=int(q[0]),count=int(q[1]);
#if MODE==1
    float lon=atan2f(fabsf(b),a)*20.371832716f;
    float lat=asinf(fminf(1,fmaxf(-1,c)))*10.18591636f+16;
    float d=(q[4]-25)/14.5f;
    int z=min(1,int(d));
    float f[5]={(q[2]-10)/12,(q[3]-24)/26,d-z,(q[5]+8)/22,(q[6]-26)/10};
    for(int j=0;j<32;j++){
        int k=shape*3+count-1;
        float w=1;
        #pragma unroll
        for(int l=0;l<5;l++){
            int r=(j>>l)&1;
            k=k*(l==2?3:2)+r+(l==2?z:0);
            w*=r?f[l]:1-f[l];
        }
        F+=w*interp(m+k*2145,lon,lat);
    }
    float s=(S-.25f)*64/3.15f,k=(K-.005f)*32/.275f;
    T=interp(m+288*2145,s,k);
    B=interp(m+289*2145,s,k);
#else
    float x=a-q[4]/103,y=c-q[5]/103,w=q[2]/103,h0=q[3]/103;
#if MODE==2
    float g=logf(S),l=0,r=0;
    const float* p=m+960;
    for(int j=0;j<40;j++,p+=5){
        float v=tanhf(g*p[0]+5*K*p[1]+p[2]);
        l+=p[3]*v;r+=p[4]*v;
    }
    T=expf(l);B=expf(r);
#else
    float g=sqrtf(K*(K+2*S)),s=sinhf(g)/g,D=coshf(g)+K*s;
    T=1/(D+S*s);B=S*s/D;
#endif
    for(int j=0;j<count;j++){
        float t=b-(j-(count-1)*.5f)*q[6]/103;
#if MODE==2
        float rr=x*x+t*t+y*y,dot=a*x+b*t+c*y;
        float L=w*w/rr/(shape?16:12),M=h0*h0/rr/(shape?16:12);
        float ft=L*(-2+12*t*t/rr-4*b*t/dot),fy=M*(-2+12*y*y/rr-4*c*y/dot);
        float v=0;
        const float *p=m;
        #pragma unroll 4
        for(int l=0;l<96;l++,p+=10)
            v+=p[9]*tanhf(p[0]*10*ft+p[1]*10*fy+p[2]*50*L+p[3]*20*M+p[4]*t*t/rr+p[5]*y*y/rr+p[6]*b*t/dot+p[7]*c*y/dot+p[8]);
        F+=expf(v)*dot/(rr*rr);
#else
        float v=0;
        for(int k=0;k<36;k++){
            float dt=t-w*m[shape*72+2*k],dy=y-h0*m[shape*72+2*k+1];
            float rr=x*x+dt*dt+dy*dy;
            v+=(a*x+b*dt+c*dy)/(rr*rr);
        }
        F+=v/36;
#endif
    }
    F*=2*fabsf(x)/count;
#endif
    float ans=T*(F+B);
#if MODE==3
    ans=out[i]+4*(ans-out[i]);
#endif
    out[i]=ans;
}
