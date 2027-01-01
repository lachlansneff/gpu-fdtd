// Plain FDTD stepper for grids too large to stay in on-chip memory. Same equations, units and state as resident.cu, fields in ordinary GPU memory.
#include <cuda_runtime.h>
#include <cstdint>
struct Q{ int N[3]; int nport; float dm,dte; const float *d[3],*dd[3],*be[3],*ce[3],*bh[3],*chh[3]; const uint16_t* id; const float* tab; const int* port; const float *cs,*wt,*src; float *out; float *F[6]; float *PE,*PH; };
#define AT(i,j,k) (((size_t)(i)*p.N[1]+(j))*p.N[2]+(k))
#define PML(P_,a,b,c,D) if(c!=0.f){ float&w=P_[(size_t)(a)*M+q]; w=b*w+c*D; D+=w; }
__global__ void stepH(const Q p){
  const int k=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y, i=blockIdx.z*blockDim.z+threadIdx.z; if(i>=p.N[0]-1||j>=p.N[1]-1||k>=p.N[2]-1) return;
  const size_t sx=(size_t)p.N[1]*p.N[2], sy=p.N[2], q=AT(i,j,k), M=(size_t)p.N[0]*sx; const float *ex=p.F[0],*ey=p.F[1],*ez=p.F[2];
  float eyx=ey[q+sx]-ey[q],ezx=ez[q+sx]-ez[q],exy=ex[q+sy]-ex[q],ezy=ez[q+sy]-ez[q],exz=ex[q+1]-ex[q],eyz=ey[q+1]-ey[q];
  const float bx=p.bh[0][i],cx=p.chh[0][i],by=p.bh[1][j],cy=p.chh[1][j],bz=p.bh[2][k],cz=p.chh[2][k];
  PML(p.PH,0,bx,cx,eyx) PML(p.PH,1,bx,cx,ezx) PML(p.PH,2,by,cy,exy) PML(p.PH,3,by,cy,ezy) PML(p.PH,4,bz,cz,exz) PML(p.PH,5,bz,cz,eyz)
  const float d0=p.d[0][i],d1=p.d[1][j],d2=p.d[2][k],D0=p.dd[0][i],D1=p.dd[1][j],D2=p.dd[2][k];
  p.F[3][q]-=p.dm*D0/(d1*d2)*(ezy-eyz); p.F[4][q]-=p.dm*D1/(d0*d2)*(exz-ezx); p.F[5][q]-=p.dm*D2/(d0*d1)*(eyx-exy); }
__global__ void stepE(const Q p){
  const int k=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y*blockDim.y+threadIdx.y, i=blockIdx.z*blockDim.z+threadIdx.z; if(i<1||j<1||k<1||i>=p.N[0]-1||j>=p.N[1]-1||k>=p.N[2]-1) return;
  const size_t sx=(size_t)p.N[1]*p.N[2], sy=p.N[2], q=AT(i,j,k), M=(size_t)p.N[0]*sx; const float *hx=p.F[3],*hy=p.F[4],*hz=p.F[5];
  float hyx=hy[q]-hy[q-sx],hzx=hz[q]-hz[q-sx],hxy=hx[q]-hx[q-sy],hzy=hz[q]-hz[q-sy],hxz=hx[q]-hx[q-1],hyz=hy[q]-hy[q-1];
  const float bx=p.be[0][i],cx=p.ce[0][i],by=p.be[1][j],cy=p.ce[1][j],bz=p.be[2][k],cz=p.ce[2][k];
  PML(p.PE,0,bx,cx,hyx) PML(p.PE,1,bx,cx,hzx) PML(p.PE,2,by,cy,hxy) PML(p.PE,3,by,cy,hzy) PML(p.PE,4,bz,cz,hxz) PML(p.PE,5,bz,cz,hyz)
  const float d0=p.d[0][i],d1=p.d[1][j],d2=p.d[2][k],D0=p.dd[0][i],D1=p.dd[1][j],D2=p.dd[2][k];
  float a=p.dte*d0/(D1*D2)*(hzy-hyz), b=p.dte*d1/(D0*D2)*(hxz-hzx), c=p.dte*d2/(D0*D1)*(hyx-hxy); const int m=p.id[q];
  if(m){ const float*T=p.tab+6*m; p.F[0][q]=T[3]*p.F[0][q]+T[0]*a; p.F[1][q]=T[4]*p.F[1][q]+T[1]*b; p.F[2][q]=T[5]*p.F[2][q]+T[2]*c; }
  else { p.F[0][q]+=a; p.F[1][q]+=b; p.F[2][q]+=c; } }
__global__ void ports(const Q p,int t){ const int m=threadIdx.x; if(m>=p.nport) return; const size_t q=AT(p.port[3*m],p.port[3*m+1],p.port[3*m+2]); p.F[1][q]+=p.cs[m]*p.src[t]; atomicAdd(p.out+t,p.wt[m]*p.F[1][q]); }
extern "C" int plain_steps(const Q* p_,int t0,int t1){ Q p=*p_; dim3 bl(32,4,4),gr((p.N[2]+31)/32,(p.N[1]+3)/4,(p.N[0]+3)/4);
  for(int t=t0;t<t1;t++){ stepH<<<gr,bl>>>(p); stepE<<<gr,bl>>>(p); ports<<<1,256>>>(p,t); } return (int)cudaDeviceSynchronize(); }
