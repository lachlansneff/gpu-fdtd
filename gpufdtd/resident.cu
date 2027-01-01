
// Resident FDTD engine. One block of the grid per GPU core for the whole run; sizes are compile-time constants (see eng.py, which builds and caches one library per shape).
// Each thread owns a z column and keeps its fields in registers. Shared memory holds one exchange copy (E or H) plus the PML memory.
// Block faces go through global mailboxes whose 16-byte words carry the step number, so neighbours wait for data and never for a global barrier.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
// macros: MX MY LZ (largest block), C0 C1 C2 (most PML planes per block along x y z), NA (loss-table size), NTH (threads)
#define ROW (MY+1)
#define SL ((MX+1)*ROW)
#define W_ (SL*LZ)
#define HO (ROW+1)
#define O_AT (3*W_)
#define O_Z (O_AT+6*NA)     // material table: 6 words per entry (3 B factors, 3 loss factors), only the entries this block uses
#define O_C (O_Z+8*LZ)      // PML coefficients along x and y
#define O_P0 (O_C+4*MX+4*MY)
#define S0 (C0*MY)            // stride per l inside one psi component
#define V0 (S0*LZ)            // stride per component
#define O_P1 (O_P0+4*V0)
#define S1 (C1*MX)
#define V1 (S1*LZ)
#define O_P2 (O_P1+4*V1)
#define V2 NTH
#define S2 (4*NTH)
#define SHW (O_P2+C2*S2)
#define FM ((MX>MY?MX:MY)*(MY>LZ?MY:LZ))
#define NFX ((MY*LZ+NTH-1)/NTH)
#define NFY ((MX*LZ+NTH-1)/NTH)
struct P{ int N[3]; int nb[3]; int m[3]; int nt, ch, ts, nport; int shw; int snapw;
  const int* st[3]; const float *d[3],*dd[3]; const float *be[3],*ce[3],*bh[3],*chh[3];
  const int* port; const float *cs,*wt,*src; float *out; float *mail; float *snap; int *err; float dm; float kap; int nthr; int na; const uint16_t* ida; const float* atab; float dte; };
#define DI __device__ __forceinline__
DI void st4(float* p,float a,float b,int t){ asm volatile("st.volatile.global.v4.f32 [%0], {%1,%2,%3,%4};"::"l"(p),"f"(a),"f"(b),"f"(0.f),"f"(__int_as_float(t))); }
DI int ld4(const float* p,float&a,float&b){ float c,t; asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(a),"=f"(b),"=f"(c),"=f"(t):"l"(p)); return __float_as_int(t); }
DI float opf(float x){ float y; asm volatile("mov.b32 %0, %1;":"=f"(y):"f"(x)); return y; }
DI int opq(int x){ int y; asm volatile("mov.b32 %0, %1;":"=r"(y):"r"(x)); return y; }
DI float* opp(float* x){ float* y; asm volatile("mov.b64 %0, %1;":"=l"(y):"l"(x)); return y; }
DI float SQ(float x){ return x>0.f?__fsqrt_rn(x):0.f; }
DI float IS(float x){ return x>0.f?1.f/__fsqrt_rn(x):0.f; }
#define SPIN(ptr,tag,u,v) { int n=0; const float* pp_=(ptr); while(ld4(pp_,u,v)!=(tag)){ if((++n&0xffff)==0&&(*(volatile int*)p.err||n>20000000)){ *(volatile int*)p.err=1; break; } } }
#define EACH _Pragma("unroll") for(int l=0;l<LZ;l++)
__global__ void __launch_bounds__(NTH) run(const P p){
  extern __shared__ float S[];
  const int tid=threadIdx.x, b=blockIdx.x; const int NT=NTH;
  const int bz=b%p.nb[2], by=(b/p.nb[2])%p.nb[1], bx=b/(p.nb[2]*p.nb[1]);
  const int i0=p.st[0][bx],j0=p.st[1][by],k0=p.st[2][bz], nx=p.st[0][bx+1]-i0, ny=p.st[1][by+1]-j0, nz=LZ, nr=p.st[2][bz+1]-k0;   // nr: real layers, the rest are inert padding
  for(int q=tid;q<SHW;q+=NT) S[q]=0.f;
  __syncthreads();
  for(int q=tid;q<6*NA;q+=NT) S[O_AT+q]=p.atab[(size_t)b*6*NA+q];
  if(tid<nr){ float*z=S+O_Z+tid; z[0]=1.f/p.d[2][k0+tid]; z[LZ]=p.dd[2][k0+tid]; z[2*LZ]=p.bh[2][k0+tid]; z[3*LZ]=p.chh[2][k0+tid]; z[4*LZ]=p.be[2][k0+tid]; z[5*LZ]=p.ce[2][k0+tid]; z[6*LZ]=1.f/p.dd[2][k0+tid]; z[7*LZ]=p.d[2][k0+tid]; }
  for(int q=tid;q<nx;q+=NT){ float*z=S+O_C+4*q; z[0]=p.bh[0][i0+q];z[1]=p.chh[0][i0+q];z[2]=p.be[0][i0+q];z[3]=p.ce[0][i0+q]; }
  for(int q=tid;q<ny;q+=NT){ float*z=S+O_C+4*MX+4*q; z[0]=p.bh[1][j0+q];z[1]=p.chh[1][j0+q];z[2]=p.be[1][j0+q];z[3]=p.ce[1][j0+q]; }
  const int i=tid/MY, j=tid%MY; const bool own=i<nx&&j<ny; const int I=i0+(own?i:0), J=j0+(own?j:0);
  #define PM(a,q) (p.ce[a][q]!=0.f||p.chh[a][q]!=0.f)
  int r0=-1,r1=-1; if(own&&PM(0,I)){ r0=0; for(int q=0;q<i;q++) r0+=PM(0,i0+q); } if(own&&PM(1,J)){ r1=0; for(int q=0;q<j;q++) r1+=PM(1,j0+q); }
  int za=0; while(za<nr&&PM(2,k0+za)) za++; int zb=nr; while(zb>za&&PM(2,k0+zb-1)) zb--;
  const float* const kx=S+O_C+4*i; const float* const ky=S+O_C+4*MX+4*j;
  const float c0=p.dm*p.dd[0][I]/p.d[1][J], c1=p.dm*p.dd[1][J]/p.d[0][I], c2=p.dm/(p.d[0][I]*p.d[1][J]);
  const float e0=p.dte*p.d[0][I]/p.dd[1][J], e1=p.dte*p.d[1][J]/p.dd[0][I], e2=p.dte/(p.dd[0][I]*p.dd[1][J]);
  float* const X=S+i*ROW+j; float* const w0=S+O_P0+r0*MY+j; float* const w1=S+O_P1+r1*MX+i; const float* const zt=S+O_Z; const int iw2a=O_P2+tid, iw2b=iw2a+(za-zb)*S2; uint32_t zm=0; for(int l=0;l<nr;l++) if(l<za||l>=zb) zm|=1u<<l;
  float ex[LZ],ey[LZ],ez[LZ],hx[LZ],hy[LZ],hz[LZ]; int ia[LZ]; int ptl=-1,ptq=0; 
  _Pragma("unroll") for(int l=0;l<LZ;l++){ ex[l]=ey[l]=ez[l]=hx[l]=hy[l]=hz[l]=0; ia[l]=1;      // entry 1 is always "no update"; 0 is plain air, which needs no table
    if(own&&l<nr) ia[l]=p.ida[((size_t)I*p.N[1]+J)*p.N[2]+k0+l]; }
  if(own) for(int q=0;q<p.nport;q++) if(p.port[3*q]==I&&p.port[3*q+1]==J){ int l=p.port[3*q+2]-k0; if(l>=0&&l<nr){ ptl=l; ptq=q; } }   // at most one port edge per column
  const int nbx=p.nb[1]*p.nb[2],nby=p.nb[2];
  #define MB(B_,f) (p.mail+((size_t)(B_)*6+(f))*FM*4)
  const bool hx1=bx<p.nb[0]-1,hy1=by<p.nb[1]-1,hz1=bz<p.nb[2]-1,hx0=bx>0,hy0=by>0,hz0=bz>0; int sn=0;
  // ghost cells this thread fetches: gq = offset inside the exchange copy, go = offset in the face
  int gxo[NFX],gyo[NFY]; float *gxq[NFX],*gyq[NFY];
  _Pragma("unroll") for(int f=0;f<NFX;f++){ int g=tid+f*NT,jj=g/LZ,l=g%LZ; gxo[f]=(jj<ny&&l<nz)?4*g:-1; gxq[f]=S+l*SL+jj; }
  _Pragma("unroll") for(int f=0;f<NFY;f++){ int g=tid+f*NT,ii=g/LZ,l=g%LZ; gyo[f]=(ii<nx&&l<nz)?4*g:-1; gyq[f]=S+l*SL+ii*ROW; }
  #define MO(B_,f) (((B_)*6+(f))*FM*4)
  #define ML(o) (p.mail+opq(o))      // mailbox addresses are kept as 32-bit offsets to save registers
  const int b6=MO(b,0);
  #define sx1 (hx1&&opq(i)==nx-1)
  #define sy1 (hy1&&opq(j)==ny-1)
  #define sx0 (hx0&&opq(i)==0)
  #define sy0 (hy0&&opq(j)==0)
  __syncthreads();
  for(int t=1;t<=p.nt;t++){
    float gx=0,gy=0;
    _Pragma("unroll") for(int f=0;f<NFX;f++) if(gxo[f]>=0){ float u=0,v=0; if(hx1) SPIN(ML(MO(opq(b)+nbx,0))+gxo[f],t-1,u,v); float*q=gxq[f]+nx*ROW; q[W_]=u;q[2*W_]=v; }
    _Pragma("unroll") for(int f=0;f<NFY;f++) if(gyo[f]>=0){ float u=0,v=0; if(hy1) SPIN(ML(MO(opq(b)+nby,1))+gyo[f],t-1,u,v); float*q=gyq[f]+ny; q[0]=u;q[2*W_]=v; }
    if(hz1&&own) SPIN(ML(MO(opq(b)+1,2)+4*tid),t-1,gx,gy);
    __syncthreads();
    if(own){
      EACH{ const float nxx=l+1<LZ?ex[(l+1)%LZ]:gx,nyy=l+1<LZ?ey[(l+1)%LZ]:gy; const float*q=X+l*SL;
        float eyx=q[W_+ROW]-ey[l],ezx=q[2*W_+ROW]-ez[l],exy=q[1]-ex[l],ezy=q[2*W_+1]-ez[l],exz=nxx-ex[l],eyz=nyy-ey[l];
        if(r0>=0){ float*w=w0+l*S0; float bh0=kx[0],ch0=kx[1]; float u=bh0*w[0]+ch0*eyx,v=bh0*w[V0]+ch0*ezx; w[0]=u;w[V0]=v; eyx+=u;ezx+=v; }
        if(r1>=0){ float*w=w1+l*S1; float bh1=ky[0],ch1=ky[1]; float u=bh1*w[0]+ch1*exy,v=bh1*w[V1]+ch1*ezy; w[0]=u;w[V1]=v; exy+=u;ezy+=v; }
        if((opq(zm)>>l)&1){ float*w=S+opq(l<opq(za)?iw2a:iw2b)+l*S2; float u=zt[2*LZ+l]*w[0]+zt[3*LZ+l]*exz,v=zt[2*LZ+l]*w[V2]+zt[3*LZ+l]*eyz; w[0]=u;w[V2]=v; exz+=u;eyz+=v; }
        float rz=zt[l]; hx[l]-=c0*rz*(ezy-eyz); hy[l]-=c1*rz*(exz-ezx); hz[l]-=c2*zt[LZ+l]*(eyx-exy); }
      if(sx1){ float*m=ML(opq(b6)+3*FM*4+4*(j*LZ)); EACH{ st4(m,hy[l],hz[l],t); m=opp(m+4); } }
      if(sy1){ float*m=ML(opq(b6)+4*FM*4+4*(i*LZ)); EACH{ st4(m,hx[l],hz[l],t); m=opp(m+4); } }
      if(hz1){ st4(ML(opq(b6)+5*FM*4+4*tid),hx[LZ-1],hy[LZ-1],t); } }
    __syncthreads();
    if(own) EACH{ float*q=X+HO+l*SL; q[0]=hx[l];q[W_]=hy[l];q[2*W_]=hz[l]; }
    gx=gy=0;
    _Pragma("unroll") for(int f=0;f<NFX;f++) if(gxo[f]>=0){ float u=0,v=0; if(hx0) SPIN(ML(MO(opq(b)-nbx,3))+gxo[f],t,u,v); float*q=gxq[f]+1; q[W_]=u;q[2*W_]=v; }
    _Pragma("unroll") for(int f=0;f<NFY;f++) if(gyo[f]>=0){ float u=0,v=0; if(hy0) SPIN(ML(MO(opq(b)-nby,4))+gyo[f],t,u,v); float*q=gyq[f]+ROW; q[0]=u;q[2*W_]=v; }
    if(hz0&&own) SPIN(ML(MO(opq(b)-1,5)+4*tid),t,gx,gy);
    __syncthreads();
    if(own){ float px=gx,py=gy;
      EACH{ const float*q=X+HO+l*SL;
        float hyx=hy[l]-q[W_-ROW],hzx=hz[l]-q[2*W_-ROW],hxy=hx[l]-q[-1],hzy=hz[l]-q[2*W_-1],hxz=hx[l]-px,hyz=hy[l]-py; px=hx[l];py=hy[l];
        if(r0>=0){ float*w=w0+l*S0+2*V0; float be0=kx[2],ce0=kx[3]; float u=be0*w[0]+ce0*hyx,v=be0*w[V0]+ce0*hzx; w[0]=u;w[V0]=v; hyx+=u;hzx+=v; }
        if(r1>=0){ float*w=w1+l*S1+2*V1; float be1=ky[2],ce1=ky[3]; float u=be1*w[0]+ce1*hxy,v=be1*w[V1]+ce1*hzy; w[0]=u;w[V1]=v; hxy+=u;hzy+=v; }
        if((opq(zm)>>l)&1){ float*w=S+opq(l<opq(za)?iw2a:iw2b)+l*S2+2*V2; float u=zt[4*LZ+l]*w[0]+zt[5*LZ+l]*hxz,v=zt[4*LZ+l]*w[V2]+zt[5*LZ+l]*hyz; w[0]=u;w[V2]=v; hxz+=u;hyz+=v; }
        const float rz=zt[6*LZ+l]; hzy=e0*rz*(hzy-hyz); hxz=e1*rz*(hxz-hzx); hyx=e2*zt[7*LZ+l]*(hyx-hxy);
        const int a_=opq(ia[l]); if(a_){ const float*T=S+(O_AT-6)+6*a_; hzy*=T[0];hxz*=T[1];hyx*=T[2]; ex[l]*=T[3];ey[l]*=T[4];ez[l]*=T[5]; }
        ex[l]+=hzy; ey[l]+=hxz; ez[l]+=hyx; }
      if(ptl>=0){ EACH if(l==ptl){ ey[l]+=p.cs[ptq]*p.src[t-1]; atomicAdd(p.out+t-1,p.wt[ptq]*ey[l]); } }
      if(sx0){ float*m=ML(opq(b6)+4*(j*LZ)); EACH{ st4(m,ey[l],ez[l],t); m=opp(m+4); } }
      if(sy0){ float*m=ML(opq(b6)+FM*4+4*(i*LZ)); EACH{ st4(m,ex[l],ez[l],t); m=opp(m+4); } }
      if(hz0) st4(ML(opq(b6)+2*FM*4+4*tid),ex[0],ey[0],t); }
    __syncthreads();
    if(own) EACH{ float*q=X+l*SL; q[0]=ex[l];q[W_]=ey[l];q[2*W_]=ez[l]; }
    if(p.snap && t%p.ch==0 && t>=p.ts){ float* o=p.snap+((size_t)sn*p.nb[0]*p.nb[1]*p.nb[2]+b)*p.snapw; sn++; const float ks=opf(p.kap);
      if(own) EACH{ float* r=o+(size_t)6*MX*MY*opq(l)+tid; float rz=opf(zt[l]),D0=c0*rz,D1=c1*rz,D2=c2*opf(zt[LZ+l]),re=opf(zt[6*LZ+l]); float bX=e0*re,bY=e1*re,bZ=e2*opf(zt[7*LZ+l]); { const int a_=opq(ia[l]); if(a_){ const float*T=S+(O_AT-6)+6*a_; bX*=T[0];bY*=T[1];bZ*=T[2]; } } const int M_=MX*MY;
        r[0]=ex[l]*IS(bX); r[M_]=ey[l]*IS(bY); r[2*M_]=ez[l]*IS(bZ); r[3*M_]=hx[l]*IS(D0); r[4*M_]=hy[l]*IS(D1); r[5*M_]=hz[l]*IS(D2);
        float* Q=o+(size_t)6*M_*LZ-O_P0;
        if(r0>=0){ float*w=w0+l*S0; float*z=Q+(w-S); z[0]=ks*w[0]*SQ(D2); z[V0]=ks*w[V0]*SQ(D1); z[2*V0]=ks*w[2*V0]*SQ(bZ); z[3*V0]=ks*w[3*V0]*SQ(bY); }
        if(r1>=0){ float*w=w1+l*S1; float*z=Q+(w-S); z[0]=ks*w[0]*SQ(D2); z[V1]=ks*w[V1]*SQ(D0); z[2*V1]=ks*w[2*V1]*SQ(bZ); z[3*V1]=ks*w[3*V1]*SQ(bX); }
        if((opq(zm)>>l)&1){ float*w=S+opq(l<opq(za)?iw2a:iw2b)+l*S2; float*z=Q+(w-S); z[0]=ks*w[0]*SQ(D1); z[V2]=ks*w[V2]*SQ(D0); z[2*V2]=ks*w[2*V2]*SQ(bY); z[3*V2]=ks*w[3*V2]*SQ(bX); } } }
    if((t&63)==0 && *(volatile int*)p.err) return;
  }
}
extern "C" int fdtd_run(const P* q){ P p=*q; cudaFuncSetAttribute(run,cudaFuncAttributeMaxDynamicSharedMemorySize,SHW*4);
  run<<<p.nb[0]*p.nb[1]*p.nb[2],NTH,SHW*4>>>(p); cudaError_t e=cudaDeviceSynchronize(); if(e) printf("cuda: %s\n",cudaGetErrorString(e)); return (int)e; }
extern "C" int shared_words(){ return SHW; }
extern "C" int snap_words(){ return 6*MX*MY*LZ+SHW-O_P0; }
extern "C" int max_threads(){ cudaFuncAttributes a; if(cudaFuncGetAttributes(&a,run)) return -1; return a.maxThreadsPerBlock; }
