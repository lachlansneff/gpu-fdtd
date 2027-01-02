
// Resident FDTD engine. One block of the grid per GPU core for the whole run; sizes are compile-time constants (see eng.py, which builds and caches one library per shape).
// Each thread owns a z column and keeps its fields in registers. Shared memory holds one exchange copy (E or H) plus the PML memory.
// Block faces go through global mailboxes whose 16-byte words carry the step number, so neighbours wait for data and never for a global barrier.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
// macros: MX MY LZ (largest block), C0 C1 C2 (most PML planes per block along x y z), NA (loss-table size), NTH (threads)
#define ROW MY
#define YG (((MX+1)*MY+15)/16*16)      // first y ghost of a layer; YGN (from Python): how many places they take
#define SL (YG+YGN)
#define W_ (SL*LZ)
#define HO MY
// Exchange copy. Single 32-bit accesses get half the shared memory bandwidth, so values travel in pairs; and 32 neighbouring threads must hit 32 different banks, so the cells of a layer lie without gaps in thread order.
// The y ghosts have a place of their own, each in the bank that the missing cell would have had. E of cell (i,j) is at i*MY+j, H at (i+1)*MY+j.
// Plane A: (y,z) for the x neighbour. Plane B: (x,z) for the y neighbour. DUP 0: no plane B but a plane of x alone, 3 words per cell instead of 4
#if DUP
#define CW (4*W_)
#define GETB(p_,o,a,b_) { const float2 f_=*(const float2*)((p_)+2*W_+2*(o)); a=f_.x; b_=f_.y; }
#define PUTB(p_,o,a,b_) *(float2*)((p_)+2*W_+2*(o))=make_float2(a,b_)
#define PUT(p_,o,x_,y_,z_) { PUTA(p_,o,y_,z_); PUTB(p_,o,x_,z_); }
#else
#define CW (3*W_)
#define XP(p_,o) S[2*W_+((int)((p_)-S))/2+(o)]
#define GETB(p_,o,a,b_) { a=XP(p_,o); b_=(p_)[2*(o)+1]; }
#define PUTB(p_,o,a,b_) { XP(p_,o)=a; (p_)[2*(o)+1]=b_; }
#define PUT(p_,o,x_,y_,z_) { PUTA(p_,o,y_,z_); XP(p_,o)=x_; }
#endif
#define KA 2
#define GETA(p_,o,a,b_) { const float2 f_=*(const float2*)((p_)+KA*(o)); a=f_.x; b_=f_.y; }
#define PUTA(p_,o,a,b_) *(float2*)((p_)+KA*(o))=make_float2(a,b_)
#define LD2(p_) (*(const float2*)(p_))
#define ST2(p_,a,b_) *(float2*)(p_)=make_float2(a,b_)
#define O_AT CW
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
#define NW ((LZ+1)/2)          // message words per edge column: the pairs of two layers
#define NFX ((MY*NW+NTH-1)/NTH)
#define NFY ((MX*NW+NTH-1)/NTH)
struct P{ int N[3]; int nb[3]; int m[3]; int nt, ch, ts, nport; int shw; int snapw;
  const int* st[3]; const float *d[3],*dd[3]; const float *be[3],*ce[3],*bh[3],*chh[3];
  const int* port; const float *cs,*wt,*src; float *out; float *mail; float *snap; int *err; float dm; float kap; int nthr; int na; const uint16_t* ida; const float* atab; float dte; };
#define DI __device__ __forceinline__
DI int slot(int i){ int b=((i+1)*MY)&15,n=0; for(int q=0;q<i;q++) n+=(((q+1)*MY)&15)==b; return YG+b+16*n; }
// A message word is 16 bytes, which arrive together. The lowest bit of its first number tells odd steps from even ones; a word can never be more than one step old, because its sender waits for an answer before it writes again.
DI float mark(float x,int t){ return __int_as_float((__float_as_int(x)&~1)|(t&1)); }
DI void st4(float* p,float a,float b,float c,float d,int t){ asm volatile("st.volatile.global.v4.f32 [%0], {%1,%2,%3,%4};"::"l"(p),"f"(mark(a,t)),"f"(b),"f"(c),"f"(d)); }
DI void st2(float* p,float a,float b,int t){ asm volatile("st.volatile.global.v2.f32 [%0], {%1,%2};"::"l"(p),"f"(mark(a,t)),"f"(b)); }
DI int ld4(const float* p,float&a,float&b,float&c,float&d){ asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(a),"=f"(b),"=f"(c),"=f"(d):"l"(p)); return __float_as_int(a)&1; }
DI int ld2(const float* p,float&a,float&b){ asm volatile("ld.volatile.global.v2.f32 {%0,%1}, [%2];":"=f"(a),"=f"(b):"l"(p)); return __float_as_int(a)&1; }
DI float opf(float x){ float y; asm volatile("mov.b32 %0, %1;":"=f"(y):"f"(x)); return y; }
DI int opq(int x){ int y; asm volatile("mov.b32 %0, %1;":"=r"(y):"r"(x)); return y; }
DI float* opp(float* x){ float* y; asm volatile("mov.b64 %0, %1;":"=l"(y):"l"(x)); return y; }
DI float SQ(float x){ return x>0.f?__fsqrt_rn(x):0.f; }
DI float IS(float x){ return x>0.f?1.f/__fsqrt_rn(x):0.f; }
// Fetch all ghost values of a thread at once: every load is issued before the first answer is checked, and only late ones are asked for again
#define FETCH(hx_,bx_,fx_,hy_,by_,fy_,hz_,bz_,fz_,tag) \
  float vx[NFX][4],vy[NFY][4]; int tx[NFX],ty[NFY]; const int want=(tag)&1; int tz=((hz_)&&own)?!want:want; gx=gy=0; \
  _Pragma("unroll") for(int f=0;f<NFX;f++){ vx[f][0]=vx[f][1]=vx[f][2]=vx[f][3]=0; tx[f]=((hx_)&&gxo[f]>=0)?!want:want; } \
  _Pragma("unroll") for(int f=0;f<NFY;f++){ vy[f][0]=vy[f][1]=vy[f][2]=vy[f][3]=0; ty[f]=((hy_)&&gyo[f]>=0)?!want:want; } \
  for(int n=0;;){ bool late=false; \
    _Pragma("unroll") for(int f=0;f<NFX;f++) if(tx[f]!=want) tx[f]=ld4(ML(MO(bx_,fx_))+gxo[f],vx[f][0],vx[f][1],vx[f][2],vx[f][3]); \
    _Pragma("unroll") for(int f=0;f<NFY;f++) if(ty[f]!=want) ty[f]=ld4(ML(MO(by_,fy_))+gyo[f],vy[f][0],vy[f][1],vy[f][2],vy[f][3]); \
    if(tz!=want) tz=ld2(ML(MO(bz_,fz_)+2*tid),gx,gy); \
    _Pragma("unroll") for(int f=0;f<NFX;f++) late|=tx[f]!=want; _Pragma("unroll") for(int f=0;f<NFY;f++) late|=ty[f]!=want; late|=tz!=want; \
    if(!late) break; \
    if((++n&0xffff)==0&&(*(volatile int*)p.err||n>20000000)){ *(volatile int*)p.err=1; break; } }
#define SENDF(f_,c_,A_,B_) { float* m=ML(opq(b6)+(f_)*FM*4+4*NW*(c_)); _Pragma("unroll") for(int n=0;n<NW;n++){ const int k_=2*n+1; st4(m,A_[2*n],B_[2*n],k_<LZ?A_[k_%LZ]:0.f,k_<LZ?B_[k_%LZ]:0.f,t); m=opp(m+4); } }
#define EACH _Pragma("unroll") for(int l=0;l<LZ;l++)
__global__ void __launch_bounds__(NTH) run(const P p){
  extern __shared__ float S[];
  const int tid=threadIdx.x, b=blockIdx.x; const int NT=NTH;
  const int bz=b%p.nb[2], by=(b/p.nb[2])%p.nb[1], bx=b/(p.nb[2]*p.nb[1]);
  const int i0=p.st[0][bx],j0=p.st[1][by],k0=p.st[2][bz], nx=p.st[0][bx+1]-i0, ny=p.st[1][by+1]-j0, nz=LZ, nr=p.st[2][bz+1]-k0;   // nr: real layers, the rest are inert padding
  for(int q=tid;q<SHW;q+=NT) S[q]=0.f;
  __syncthreads();
  for(int q=tid;q<6*NA;q+=NT) S[O_AT+q]=p.atab[(size_t)b*6*NA+q];
  if(tid<nr){ float*z=S+O_Z+tid; z+=tid; z[0]=1.f/p.d[2][k0+tid]; z[1]=p.dd[2][k0+tid]; z[2*LZ]=p.bh[2][k0+tid]; z[2*LZ+1]=p.chh[2][k0+tid]; z[4*LZ]=p.be[2][k0+tid]; z[4*LZ+1]=p.ce[2][k0+tid]; z[6*LZ]=1.f/p.dd[2][k0+tid]; z[6*LZ+1]=p.d[2][k0+tid]; }
  for(int q=tid;q<nx;q+=NT){ float*z=S+O_C+4*q; z[0]=p.bh[0][i0+q];z[1]=p.chh[0][i0+q];z[2]=p.be[0][i0+q];z[3]=p.ce[0][i0+q]; }
  for(int q=tid;q<ny;q+=NT){ float*z=S+O_C+4*MX+4*q; z[0]=p.bh[1][j0+q];z[1]=p.chh[1][j0+q];z[2]=p.be[1][j0+q];z[3]=p.ce[1][j0+q]; }
  const int i=tid/MY, j=tid%MY; const bool own=i<nx&&j<ny; const int I=i0+(own?i:0), J=j0+(own?j:0);
  #define PM(a,q) (p.ce[a][q]!=0.f||p.chh[a][q]!=0.f)
  int r0=-1,r1=-1; if(own&&PM(0,I)){ r0=0; for(int q=0;q<i;q++) r0+=PM(0,i0+q); } if(own&&PM(1,J)){ r1=0; for(int q=0;q<j;q++) r1+=PM(1,j0+q); }
  int za=0; while(za<nr&&PM(2,k0+za)) za++; int zb=nr; while(zb>za&&PM(2,k0+zb-1)) zb--;
  const float* const kx=S+O_C+4*i; const float* const ky=S+O_C+4*MX+4*j;
  const float c0=p.dm*p.dd[0][I]/p.d[1][J], c1=p.dm*p.dd[1][J]/p.d[0][I], c2=p.dm/(p.d[0][I]*p.d[1][J]);
  const float e0=p.dte*p.d[0][I]/p.dd[1][J], e1=p.dte*p.d[1][J]/p.dd[0][I], e2=p.dte/(p.dd[0][I]*p.dd[1][J]);
  float* const X=S+KA*(i*ROW+j); float* const YE=S+KA*(j==ny-1?slot(i):i*MY+j+1); float* const YH=S+KA*(j==0?slot(i):(i+1)*MY+j-1); float* const w0=S+O_P0+2*(r0*MY+j); float* const w1=S+O_P1+2*(i*C1+r1); const float* const zt=S+O_Z; const int iw2a=O_P2+2*tid, iw2b=iw2a+(za-zb)*S2; uint32_t zm=0; for(int l=0;l<nr;l++) if(l<za||l>=zb) zm|=1u<<l;
  float ex[LZ],ey[LZ],ez[LZ],hx[LZ],hy[LZ],hz[LZ]; int ia[LZ]; int ptl=-1,ptq=0; 
  _Pragma("unroll") for(int l=0;l<LZ;l++){ ex[l]=ey[l]=ez[l]=hx[l]=hy[l]=hz[l]=0; ia[l]=1;      // entry 1 is always "no update"; 0 is plain air, which needs no table
    if(own&&l<nr) ia[l]=p.ida[((size_t)I*p.N[1]+J)*p.N[2]+k0+l]; }
  if(own) for(int q=0;q<p.nport;q++) if(p.port[3*q]==I&&p.port[3*q+1]==J){ int l=p.port[3*q+2]-k0; if(l>=0&&l<nr){ ptl=l; ptq=q; } }   // at most one port edge per column
  const int nbx=p.nb[1]*p.nb[2],nby=p.nb[2];
  #define MB(B_,f) (p.mail+((size_t)(B_)*6+(f))*FM*4)
  const bool hx1=bx<p.nb[0]-1,hy1=by<p.nb[1]-1,hz1=bz<p.nb[2]-1,hx0=bx>0,hy0=by>0,hz0=bz>0; int sn=0;
  // ghost cells this thread fetches: gq = offset inside the exchange copy, go = offset in the face
  int gxo[NFX],gyo[NFY]; float *gxq[NFX],*gyq[NFY];
  _Pragma("unroll") for(int f=0;f<NFX;f++){ int g=tid+f*NT,jj=g/NW,l=2*(g%NW); gxo[f]=jj<ny?4*g:-1; gxq[f]=S+KA*(l*SL+(jj<ny?jj:0)); }
  _Pragma("unroll") for(int f=0;f<NFY;f++){ int g=tid+f*NT,ii=g/NW,l=2*(g%NW); gyo[f]=ii<nx?4*g:-1; gyq[f]=S+KA*(l*SL+(ii<nx?slot(ii):0)); }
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
    { FETCH(hx1,opq(b)+nbx,0,hy1,opq(b)+nby,1,hz1,opq(b)+1,2,t-1)
      _Pragma("unroll") for(int f=0;f<NFX;f++) if(gxo[f]>=0){ float*q=gxq[f]+KA*nx*ROW; PUTA(q,0,vx[f][0],vx[f][1]); if(!(LZ&1)||q-S<2*(LZ-1)*SL) PUTA(q,SL,vx[f][2],vx[f][3]); }
      _Pragma("unroll") for(int f=0;f<NFY;f++) if(gyo[f]>=0){ float*q=gyq[f]; PUTB(q,0,vy[f][0],vy[f][1]); if(!(LZ&1)||q-S<2*(LZ-1)*SL) PUTB(q,SL,vy[f][2],vy[f][3]); } }
    __syncthreads();
    if(own){ float2 cx={0,0},cy={0,0}; if(r0>=0) cx=LD2(kx); if(r1>=0) cy=LD2(ky);
      EACH{ const float nxx=l+1<LZ?ex[(l+1)%LZ]:gx,nyy=l+1<LZ?ey[(l+1)%LZ]:gy; float ya,za_,xb,zb_; GETA(X,l*SL+ROW,ya,za_); GETB(YE,l*SL,xb,zb_);
        float eyx=ya-ey[l],ezx=za_-ez[l],exy=xb-ex[l],ezy=zb_-ez[l],exz=nxx-ex[l],eyz=nyy-ey[l];
        if(r0>=0){ float*w=w0+2*l*S0; const float2 o_=LD2(w); float u=cx.x*o_.x+cx.y*eyx,v=cx.x*o_.y+cx.y*ezx; ST2(w,u,v); eyx+=u;ezx+=v; }
        if(r1>=0){ float*w=w1+2*l*S1; const float2 o_=LD2(w); float u=cy.x*o_.x+cy.y*exy,v=cy.x*o_.y+cy.y*ezy; ST2(w,u,v); exy+=u;ezy+=v; }
        if((opq(zm)>>l)&1){ float*w=S+opq(l<opq(za)?iw2a:iw2b)+l*S2; const float2 o_=LD2(w),c_=LD2(zt+2*LZ+2*l); float u=c_.x*o_.x+c_.y*exz,v=c_.x*o_.y+c_.y*eyz; ST2(w,u,v); exz+=u;eyz+=v; }
        const float2 z_=LD2(zt+2*l); const float rz=z_.x; hx[l]-=c0*rz*(ezy-eyz); hy[l]-=c1*rz*(exz-ezx); hz[l]-=c2*z_.y*(eyx-exy); }
      if(sx1) SENDF(3,j,hy,hz)
      if(sy1) SENDF(4,i,hx,hz)
      if(hz1) st2(ML(opq(b6)+5*FM*4+2*tid),hx[LZ-1],hy[LZ-1],t); }
    __syncthreads();
    if(own) EACH PUT(X,HO+l*SL,hx[l],hy[l],hz[l])
    { FETCH(hx0,opq(b)-nbx,3,hy0,opq(b)-nby,4,hz0,opq(b)-1,5,t)
      _Pragma("unroll") for(int f=0;f<NFX;f++) if(gxo[f]>=0){ float*q=gxq[f]+0; PUTA(q,0,vx[f][0],vx[f][1]); if(!(LZ&1)||q-S<2*(LZ-1)*SL) PUTA(q,SL,vx[f][2],vx[f][3]); }
      _Pragma("unroll") for(int f=0;f<NFY;f++) if(gyo[f]>=0){ float*q=gyq[f]; PUTB(q,0,vy[f][0],vy[f][1]); if(!(LZ&1)||q-S<2*(LZ-1)*SL) PUTB(q,SL,vy[f][2],vy[f][3]); } }
    __syncthreads();
    if(own){ float px=gx,py=gy; float2 cx={0,0},cy={0,0}; if(r0>=0) cx=LD2(kx+2); if(r1>=0) cy=LD2(ky+2);
      EACH{ float ya,za_,xb,zb_; GETA(X,HO+l*SL-ROW,ya,za_); GETB(YH,l*SL,xb,zb_);
        float hyx=hy[l]-ya,hzx=hz[l]-za_,hxy=hx[l]-xb,hzy=hz[l]-zb_,hxz=hx[l]-px,hyz=hy[l]-py; px=hx[l];py=hy[l];
        if(r0>=0){ float*w=w0+2*l*S0+2*V0; const float2 o_=LD2(w); float u=cx.x*o_.x+cx.y*hyx,v=cx.x*o_.y+cx.y*hzx; ST2(w,u,v); hyx+=u;hzx+=v; }
        if(r1>=0){ float*w=w1+2*l*S1+2*V1; const float2 o_=LD2(w); float u=cy.x*o_.x+cy.y*hxy,v=cy.x*o_.y+cy.y*hzy; ST2(w,u,v); hxy+=u;hzy+=v; }
        if((opq(zm)>>l)&1){ float*w=S+opq(l<opq(za)?iw2a:iw2b)+l*S2+2*V2; const float2 o_=LD2(w),c_=LD2(zt+4*LZ+2*l); float u=c_.x*o_.x+c_.y*hxz,v=c_.x*o_.y+c_.y*hyz; ST2(w,u,v); hxz+=u;hyz+=v; }
        const float2 z_=LD2(zt+6*LZ+2*l); const float rz=z_.x; hzy=e0*rz*(hzy-hyz); hxz=e1*rz*(hxz-hzx); hyx=e2*z_.y*(hyx-hxy);
        const int a_=opq(ia[l]); if(a_){ const float*T=S+(O_AT-6)+6*a_; hzy*=T[0];hxz*=T[1];hyx*=T[2]; ex[l]*=T[3];ey[l]*=T[4];ez[l]*=T[5]; }
        ex[l]+=hzy; ey[l]+=hxz; ez[l]+=hyx; }
      if(ptl>=0){ EACH if(l==ptl){ ey[l]+=p.cs[ptq]*p.src[t-1]; atomicAdd(p.out+t-1,p.wt[ptq]*ey[l]); } }
      if(sx0) SENDF(0,j,ey,ez)
      if(sy0) SENDF(1,i,ex,ez)
      if(hz0) st2(ML(opq(b6)+2*FM*4+2*tid),ex[0],ey[0],t); }
    __syncthreads();
    if(own) EACH PUT(X,l*SL,ex[l],ey[l],ez[l])
    if(p.snap && t%p.ch==0 && t>=p.ts){ float* o=p.snap+((size_t)sn*p.nb[0]*p.nb[1]*p.nb[2]+b)*p.snapw; sn++; const float ks=opf(p.kap);
      if(own) EACH{ float* r=o+(size_t)6*MX*MY*opq(l)+tid; float rz=opf(zt[2*l]),D0=c0*rz,D1=c1*rz,D2=c2*opf(zt[2*l+1]),re=opf(zt[6*LZ+2*l]); float bX=e0*re,bY=e1*re,bZ=e2*opf(zt[6*LZ+2*l+1]); { const int a_=opq(ia[l]); if(a_){ const float*T=S+(O_AT-6)+6*a_; bX*=T[0];bY*=T[1];bZ*=T[2]; } } const int M_=MX*MY;
        r[0]=ex[l]*IS(bX); r[M_]=ey[l]*IS(bY); r[2*M_]=ez[l]*IS(bZ); r[3*M_]=hx[l]*IS(D0); r[4*M_]=hy[l]*IS(D1); r[5*M_]=hz[l]*IS(D2);
        float* Q=o+(size_t)6*M_*LZ-O_P0;
        if(r0>=0){ float*w=w0+2*l*S0; float*z=Q+(w-S); z[0]=ks*w[0]*SQ(D2); z[1]=ks*w[1]*SQ(D1); z[2*V0]=ks*w[2*V0]*SQ(bZ); z[2*V0+1]=ks*w[2*V0+1]*SQ(bY); }
        if(r1>=0){ float*w=w1+2*l*S1; float*z=Q+(w-S); z[0]=ks*w[0]*SQ(D2); z[1]=ks*w[1]*SQ(D0); z[2*V1]=ks*w[2*V1]*SQ(bZ); z[2*V1+1]=ks*w[2*V1+1]*SQ(bX); }
        if((opq(zm)>>l)&1){ float*w=S+opq(l<opq(za)?iw2a:iw2b)+l*S2; float*z=Q+(w-S); z[0]=ks*w[0]*SQ(D1); z[1]=ks*w[1]*SQ(D0); z[2*V2]=ks*w[2*V2]*SQ(bY); z[2*V2+1]=ks*w[2*V2+1]*SQ(bX); } } }
    if((t&63)==0 && *(volatile int*)p.err) return;
  }
}
// stream: the one that the caller prepares its data on
extern "C" int fdtd_run(const P* q,void* stream){ P p=*q; cudaFuncSetAttribute(run,cudaFuncAttributeMaxDynamicSharedMemorySize,SHW*4);
  run<<<p.nb[0]*p.nb[1]*p.nb[2],NTH,SHW*4,(cudaStream_t)stream>>>(p); cudaError_t e=cudaStreamSynchronize((cudaStream_t)stream); if(e) printf("cuda: %s\n",cudaGetErrorString(e)); return (int)e; }
extern "C" int shared_words(){ return SHW; }
extern "C" int snap_words(){ return 6*MX*MY*LZ+SHW-O_P0; }
extern "C" int max_threads(){ cudaFuncAttributes a; if(cudaFuncGetAttributes(&a,run)) return -1; return a.maxThreadsPerBlock; }
