// A warp evaluates 16 points and 8 hidden neurons per m16n8k8 operation.
// Input pairs and first-layer weights use FP16. Nonlinearities, output and slab use FP32.
__device__ unsigned pack(float a,float b){
    unsigned h;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;":"=r"(h):"f"(b),"f"(a));
    return h;
}
__device__ float sum4(float a){
    a+=__shfl_xor_sync(0xffffffff,a,1);
    return a+__shfl_xor_sync(0xffffffff,a,2);
}
extern "C" __global__ void tensor(const float *u,const float *q,const float *m,float *out,int n,int phase,int stride){
    int lane=threadIdx.x%32, row=lane/4,pair=lane%4;
    int start=(blockIdx.x*blockDim.x+threadIdx.x)/32*16;
    if(start>=n)return;
    // A warp shares a single fixture. Tail samples are padded, never written.
    q+=(start/stride)*10;
    float S=q[7]*q[8],K=q[7]*q[9],g=logf(S);
    float l=0,r=0;
    const float *p=m+576;
    for(int j=lane;j<40;j+=32){
        float v=tanhf(g*p[j*5]+5*K*p[j*5+1]+p[j*5+2]);
        l+=v*p[j*5+3];r+=v*p[j*5+4];
    }
    for(int k=16;k;k/=2){
        l+=__shfl_xor_sync(0xffffffff,l,k);
        r+=__shfl_xor_sync(0xffffffff,r,k);
    }
    float T=expf(l),B=expf(r);
    int count=int(q[1]);
    float w=q[2]/103,h=q[3]/103;
    float F[2]={0,0};
    for(int j=0;j<count;j++){
        unsigned A[2];float factor[2];
        #pragma unroll
        for(int s=0;s<2;s++){
            int i=min(n-1,start+row+8*s);
            float a=.68f*u[3*i]-.7332121112f*u[3*i+1],b=.7332121112f*u[3*i]+.68f*u[3*i+1],c=u[3*i+2];
            float x=a-q[4]/103,y=c-q[5]/103,t=b-(j-(count-1)*.5f)*q[6]/103;
            float rr=x*x+t*t+y*y,dot=a*x+b*t+c*y;
            float L=w*w/rr/(q[0]?16:12),M=h*h/rr/(q[0]?16:12);
            float ft=L*(-2+12*t*t/rr-4*b*t/dot),fy=M*(-2+12*y*y/rr-4*c*y/dot);
            A[s]=pair==0?pack(ft*10,fy*10):pair==1?pack(L*50,M*20):pair==2?pack(t*t/rr,y*y/rr):pack(b*t/dot,c*y/dot);
            factor[s]=2*fabsf(x)*dot/(rr*rr);
        }
        float v=0,z=0;
        #pragma unroll
        for(int k=0;k<96;k+=8){
            float a=0,b=0,c=0,d=0;
            unsigned W=((const unsigned*)m)[4*(k+row)+pair];
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                :"+f"(a),"+f"(b),"+f"(c),"+f"(d):"r"(A[0]),"r"(A[1]),"r"(W));
            const float *o=m+384+(k+pair*2)*2;
            v+=o[1]*tanhf(a+o[0])+o[3]*tanhf(b+o[2]);
            z+=o[1]*tanhf(c+o[0])+o[3]*tanhf(d+o[2]);
        }
        F[0]+=factor[0]*expf(sum4(v));
        F[1]+=factor[1]*expf(sum4(z));
    }
    if(!pair)for(int s=0;s<2;s++){
        int i=start+row+s*8;
        if(i<n)out[i]=T*(F[s]/count+B);
    }
}
