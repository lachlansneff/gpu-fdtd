"""Geometry, material averaging, sources and results"""
import numpy as np, torch
from .engine import Resident, Plain, DoesNotFit, dev, snapshots, BUSY
from .ringdown import port_spectrum, field_weights, TOL
C0=299792458.; M0=4e-7*np.pi; E0=1/(M0*C0*C0); ETA=M0*C0
KAPPA=(.05,.25)     # length correction for graded cells, inside and outside the span of the features: a cell in a region where sizes grow with slope s counts as (1+kappa*s^2) long. See docs/accuracy.md
def pulse(t,f0):
    tau=.17/f0*1.25; t0=4.5*tau; return -(t-t0)/tau*np.exp(.5-(t-t0)**2/2/tau**2)
class Sim:
    """x,y,z: grid lines in mm (see grid.mesh); npml: absorbing cells on every side"""
    def __init__(s,x,y,z,npml=5,kappa=KAPPA):
        s.g=[np.asarray(a,float) for a in (x,y,z)]; s.n=[len(a) for a in s.g]; s.npml=npml; s.kappa=kappa; s.span=[getattr(a,"span",None) for a in (x,y,z)]; m=[q-1 for q in s.n]; s.eps=np.ones(m); s.sig=np.zeros(m); s.pec=np.zeros([3]+s.n,bool); s.c=[(a[1:]+a[:-1])/2 for a in s.g]; s.built=False
    # ---- drawing, all in mm ----
    def near(s,a,v): return int(np.argmin(abs(s.g[a]-v)))
    def _r(s,a,lo,hi): return slice(int(np.searchsorted(s.c[a],lo)),int(np.searchsorted(s.c[a],hi)))
    def box(s,x0,x1,y0,y1,z0,z1,eps,sig=0.):
        """dielectric block; sig in S/m (2*pi*f*E0*eps*tan_delta for a loss tangent at f)"""
        q=(s._r(0,x0,x1),s._r(1,y0,y1),s._r(2,z0,z1)); s.eps[q]=eps; s.sig[q]=sig
    def paint(s,inside,eps,sig=0.,sub=3):
        """dielectric of any shape: inside(X,Y,Z) on coordinates; cells cut by the surface get the volume average from sub^3 points"""
        o=(np.arange(sub)+.5)/sub; f=np.zeros_like(s.eps); d=[np.diff(a) for a in s.g]
        for i in o:
            for j in o:
                for k in o: f+=inside((s.g[0][:-1]+d[0]*i)[:,None,None],(s.g[1][:-1]+d[1]*j)[None,:,None],(s.g[2][:-1]+d[2]*k)[None,None,:])
        f/=sub**3; s.eps+=f*(eps-s.eps); s.sig+=f*(sig-s.sig)
    def metal(s,inside):
        """perfect conductor of any shape, as steps of whole cells: every edge of a cell whose centre is inside"""
        m=np.broadcast_to(inside(s.c[0][:,None,None],s.c[1][None,:,None],s.c[2][None,None,:]),s.eps.shape); N=[slice(0,-1),slice(1,None)]
        for a in N:
            for b in N: s.pec[0][:-1,a,b]|=m; s.pec[1][a,:-1,b]|=m; s.pec[2][a,b,:-1]|=m
    def shell(s,inside,where=None):
        """thin metal skin on the surface of a shape (bent or tilted foil), as steps of whole cells; where(X,Y,Z): keep only part of it"""
        c=(s.c[0][:,None,None],s.c[1][None,:,None],s.c[2][None,None,:]); m=np.broadcast_to(inside(*c),s.eps.shape); w=np.broadcast_to(where(*c),s.eps.shape) if where else np.ones(s.eps.shape,bool)
        for a in range(3):
            lo=tuple(slice(0,-1) if q==a else slice(None) for q in range(3)); hi=tuple(slice(1,None) if q==a else slice(None) for q in range(3)); F=np.zeros(s.eps.shape,bool); F[hi]=(m[lo]!=m[hi])&w[lo]&w[hi]; b,d=[q for q in range(3) if q!=a]      # F: the lower face of a cell
            for u,v in ((b,d),(d,b)):
                for o in (slice(0,-1),slice(1,None)): s.pec[u][tuple(o if q==v else slice(0,-1) for q in range(3))]|=F
    def sheet(s,mask,z):
        """thin metal sheet at z from mask(X,Y)"""
        k=s.near(2,z); X,Y=np.meshgrid(s.c[0],s.c[1],indexing="ij"); m=mask(X,Y); s.pec[0,:-1,:-1,k]|=m; s.pec[0,:-1,1:,k]|=m; s.pec[1,:-1,:-1,k]|=m; s.pec[1,1:,:-1,k]|=m
    def rect(s,x0,x1,y0,y1,z):
        k=s.near(2,z); i=s._r(0,x0,x1); j=s._r(1,y0,y1); i1=slice(i.start,i.stop+1); j1=slice(j.start,j.stop+1)
        if i.stop>i.start and j.stop>j.start: s.pec[0,i,j1,k]=1; s.pec[1,i1,j,k]=1
    def solid(s,mask,z0,z1):
        """metal prism from z0 to z1"""
        k0,k1=s.near(2,z0),s.near(2,z1); X,Y=np.meshgrid(s.c[0],s.c[1],indexing="ij"); m=mask(X,Y)[...,None]; k=slice(k0,k1+1)
        s.pec[0,:-1,:-1,k]|=m; s.pec[0,:-1,1:,k]|=m; s.pec[1,:-1,:-1,k]|=m; s.pec[1,1:,:-1,k]|=m
        for a in (0,1):
            for b in (0,1): s.pec[2,a:s.n[0]-1+a,b:s.n[1]-1+b,k0:k1]|=m
    def ywall(s,x0,x1,y,z0,z1):
        """thin metal wall in the xz plane at y"""
        j=s.near(1,y); i0,i1=s.near(0,x0),s.near(0,x1); k0,k1=s.near(2,z0),s.near(2,z1); s.pec[0,i0:i1,j,k0:k1+1]=1; s.pec[2,i0:i1+1,j,k0:k1]=1
    def xwall(s,x,y0,y1,z0,z1):
        i=s.near(0,x); j0,j1=s.near(1,y0),s.near(1,y1); k0,k1=s.near(2,z0),s.near(2,z1); s.pec[1,i,j0:j1,k0:k1+1]=1; s.pec[2,i,j0:j1+1,k0:k1]=1
    def port(s,x0,x1,y0,y1,z,R=50.):
        """lumped port: source and resistor R along y from y0 to y1, across the nodes x0..x1; any metal there is removed"""
        s.pt=(s.near(0,x0),s.near(0,x1),s.near(1,y0),s.near(1,y1),s.near(2,z),R)
    def extent(s,a):
        """where the metal is along axis a, for grid lines that don't say what they were made for"""
        w=np.where(s.pec.any(tuple(r for r in range(4) if r!=a+1)))[0]; return (s.g[a][w[0]],s.g[a][w[-1]]) if len(w) else (0,0)
    # ---- coefficients ----
    def build(s,cfl=.98):
        g=[a*1e-3 for a in s.g]; d=[np.diff(a) for a in g]; s.dt=dt=cfl/(C0*np.sqrt(sum(1/a.min()**2 for a in d))); dd=[np.r_[a[0],(a[1:]+a[:-1])/2,a[-1]] for a in d]; s.N=list(s.n)
        i0,i1,j0,j1,k,R=s.pt; npar=i1-i0+1; nser=j1-j0; idx=np.array([(i,j,k) for i in range(i0,i1+1) for j in range(j0,j1)])
        for i in range(i0,i1+1): s.pec[0,max(i-1,i0-1):i+1,j0+1:j1,k]=0
        s.pec[1,i0:i1+1,j0:j1,k]=0
        M=torch.as_tensor(np.stack([s.eps*E0,s.sig]),dtype=torch.float64,device="cuda"); w=[torch.as_tensor(a,device="cuda") for a in d]; W=[torch.as_tensor(a,device="cuda") for a in dd]; sh=lambda v,a:v.view([1]+[-1 if q==a else 1 for q in range(3)]); pad=torch.nn.functional.pad; es=[]
        for ax in range(3):      # an edge takes the area-weighted mean of the four cells round it
            v=M
            for a in range(3):
                if a==ax: v=torch.cat([v,v.narrow(a+1,v.shape[a+1]-1,1)],a+1); continue
                pd=[0]*6; pd[2*(2-a)]=pd[2*(2-a)+1]=1; u=pad(v*sh(w[a],a),pd); L=u.shape[a+1]; v=(u.narrow(a+1,0,L-1)+u.narrow(a+1,1,L-1))/(2*sh(W[a],a))
            es.append(v)
        es=torch.stack(es); e=es[:,0].clamp(min=.25*E0); sg=es[:,1]; s.sig_edge=sg.float(); I=torch.as_tensor(idx,device="cuda"); sg=sg.clone()
        Aa=dd[0][idx[:,0]]*dd[2][k]; Re=R*npar/nser; sg[1,I[:,0],I[:,1],I[:,2]]+=torch.as_tensor(d[1][idx[:,1]]/(Re*Aa),device="cuda"); q=sg*dt/(2*e); A=(1-q)/(1+q); B=E0/e/(1+q)
        b=B[1,I[:,0],I[:,1],I[:,2]].cpu().numpy()*dt/E0
        pec=torch.as_tensor(s.pec,device="cuda"); fac=torch.cat([B,A]).masked_fill_(torch.cat([pec,pec]),0.)
        for a in range(3): fac.narrow(a+1,0,1).zero_(); fac.narrow(a+1,s.N[a]-1,1).zero_()
        # number the distinct materials: 0 is air, 1 is "never updated"
        key=torch.zeros_like(fac[0]); 
        for a,r in enumerate((.7548776662,.5698402910,.8191725134,.6710436067,.5497004779,.8566748839)): key+=torch.round(fac[a]*2**22)*r
        dull=(fac==1).all(0); dead=(fac==0).all(0); rest=(~(dull|dead)).ravel().nonzero()[:,0]; u,inv=torch.unique(key.ravel()[rest],return_inverse=True); K=u.numel(); ids=torch.zeros(key.numel(),dtype=torch.long,device="cuda"); ids[dead.ravel()]=1; ids[rest]=inv+2
        first=torch.zeros(K,dtype=torch.long,device="cuda"); first[inv]=rest; s.tab=torch.zeros((K+2,6),device="cuda"); s.tab[0]=1; s.tab[2:]=fac.view(6,-1)[:,first].T.float(); s.id=ids.view(s.N)
        if K+2>65535: raise ValueError("more than 65,000 distinct edge materials")
        # cells that grow with slope sl misjudge the decay of a near field by about kappa*sl^2
        o=[]; K=np.broadcast_to(np.asarray(s.kappa,float),(3,2))      # per axis: (inside span, outside)
        for q,a in enumerate(d): z=np.r_[a[:1],a,a[-1:]]; sl=(z[2:]-z[:-2])/(.5*z[2:]+z[1:-1]+.5*z[:-2]); sp=s.span[q] or s.extent(q); inn=(s.c[q]>sp[0])&(s.c[q]<sp[1]); o.append(a*(1+np.where(inn,K[q][0],K[q][1])*sl**2))
        s.d,s.dd=o,dd; s.dm=float(dt/M0); s.dte=float(dt/E0); s.kap=2e-3/(C0*dt); s.port_idx=idx; dy=o[1][idx[:,1]]; s.port_cs=-b/(nser*Re*Aa)*dy; s.port_wt=-d[1][idx[:,1]]/npar/dy; s.be,s.ce,s.bh,s.chh=[],[],[],[]
        for a in range(3):
            n=s.npml; L0=g[a][n]-g[a][0]; L1=g[a][-1]-g[a][-1-n]
            for pos,lb,lc in ((g[a],s.be,s.ce),(np.r_[(g[a][1:]+g[a][:-1])/2,g[a][-1]],s.bh,s.chh)):
                r=np.maximum(np.maximum((g[a][n]-pos)/L0,(pos-g[a][-1-n])/L1),0); h=np.where(pos<g[a][n],L0/n,L1/n); sp=.8*4/(ETA*h)*r**3; al=.03*(1-r)*(r>0); bb=np.exp(-(sp+al)/E0*dt); cc=np.where(r>0,sp/(sp+al+1e-30)*(bb-1),0); cc[sp==0]=0; lb.append(bb.astype(np.float32)); lc.append(cc.astype(np.float32))
        s.built=True; return s
    def weights(s):
        """update coefficients of every E and H edge, which are also the energy weights of the state"""
        d=[dev(np.r_[a,1.]) for a in s.d]; D=[dev(a) for a in s.dd]; o=lambda x,y,z:x[:,None,None]*y[None,:,None]*z[None,None,:]; T=s.tab[s.id]
        b=torch.stack([o(d[0],1/D[1],1/D[2]),o(1/D[0],d[1],1/D[2]),o(1/D[0],1/D[1],d[2])])*s.dte*T[...,:3].movedim(-1,0); c=torch.stack([o(D[0],1/d[1],1/d[2]),o(1/d[0],D[1],1/d[2]),o(1/d[0],1/d[1],D[2])])*s.dm; return b,c
    # ---- running ----
    def run(s,T=None,f0=3.5e9,fields=False,check=None,tol=.01,Tmax=None,engine=None,dsnap=None):
        """Run until the ring-down fit has settled. f0 sets the pulse: it covers roughly 0.3 to 2.2 times f0.
        T: fixed length in s, otherwise the run is lengthened until the impedance at the frequencies check (Hz, default .7*f0) changes by less than tol.
        fields: keep snapshots from the start, so that spectrum() can give E and H everywhere."""
        if not s.built: s.build()
        s.f0=f0; s.t1=9.06*.17/f0*1.25; dsnap=dsnap or .056/f0; s.ch=ch=max(1,int(round(dsnap/s.dt))); Tm=Tmax or 12*s.t1; t=T or 2.73*s.t1
        while True:
            nt=max(int(t/s.dt)//ch,8)*ch; s.t=np.arange(nt)*s.dt; s.v=pulse(s.t,f0); ts=0 if fields else int((s.t1-.02e-9*3.5e9/f0)/s.dt)//ch*ch; E=None
            if engine!="plain":
                try: E=Resident(s,nt,ch,ts,s.v)
                except DoesNotFit:
                    if engine=="resident": raise
            s.e=E or Plain(s,nt,ch,ts,s.v)
            with BUSY: s.u=s.e.run(); s.G=s.e.gram()
            s.ks=s.e.steps-1; s.T=nt*s.dt
            s.change=s.settled(np.atleast_1d(.7*f0 if check is None else check)); 
            if T or s.change<tol or t>=Tm: return s
            t=min(1.45*t,Tm)
    def _vi(s,f,t2=None,tol=TOL): return port_spectrum(f,s.u,s.v,s.dt,s.ks,s.ch,s.G,s.pt[5],s.t1,t2,tol)
    def Z(s,f): V,I=s._vi(f); return V/I
    def settled(s,f):
        """how much the answer moves when the last 15% of the fitted stretch is left out, as a reflection coefficient between the two"""
        V,I=s._vi(f); a=V/I; V,I=s._vi(f,s.T-.15*(s.T-s.t1)); b=V/I; return float(abs((a-b)/(a+b.conj())).max())
    def spectrum(s,f):
        """E [V/m] and H [A/m] on their own edges, for 1 W accepted at the port at each frequency. Shape (frequencies, 3, x, y, z). Also returns Z"""
        if s.ks[0]>=s.ch: raise ValueError("run(fields=True) first")
        f=np.atleast_1d(f); c=field_weights(f,s.dt,s.ks,s.ch,s.G,s.t1); i,step=s.e.field_index(); i=torch.as_tensor(i,device="cuda"); X=snapshots(s.e); cr=dev(c.real),dev(c.imag); Y=torch.complex(cr[0]@X,cr[1]@X); b,cH=s.weights(); q=tuple(slice(0,n-1) for n in s.N)
        V,I=s._vi(f); P=.5*(V*I.conj()).real; ph=(1+np.exp(-2j*np.pi*f*s.dt))/2; hp=np.exp(1j*np.pi*f*s.dt); d=[dev(a) for a in s.d]; D=[dev(a[:-1]) for a in s.dd]; E=[];H=[]; sh=lambda v,a:v.view([-1 if r==a else 1 for r in range(3)])
        for m in range(len(f)):
            k=1/np.sqrt(P[m]); E.append(torch.stack([Y[m][i+a*step]*b[a][q]**.5/sh(d[a],a) for a in range(3)])*complex(ph[m]*k)); H.append(torch.stack([Y[m][i+(3+a)*step]*cH[a][q]**.5/sh(D[a],a) for a in range(3)])*complex(hp[m]*ph[m]*k))
        return torch.stack(E),torch.stack(H),V/I
    def flux(s,E,H,m=None):
        """power flowing out through a closed box m cells inside the grid, W. With lost_power() it adds up to the 1 W accepted if all lossy parts are inside"""
        m=m or s.npml+1; d=[dev(np.r_[a,1.]) for a in s.d]; D=[dev(a[:-1]) for a in s.dd]; out=0      # E on the box, H half a cell inside it: this pairing keeps the discrete energy balance exact
        for a in range(3):
            b,c=(a+1)%3,(a+2)%3; r=[q for q in range(3) if q!=a]; M=[n-1-m for n in s.N]
            def part(u,v,sg):
                x={u:d[u][:-1],v:D[v]}; w=(slice(None),)+tuple(slice(m+(q==v),M[q]) for q in r); ar=x[r[0]][:,None]*x[r[1]][None,:]
                return sg*.5*sum(side*((E[:,u].select(a+1,i)*H[:,v].select(a+1,k).conj()).real*ar)[w].sum((1,2)) for side,i,k in ((-1,m,m),(1,M[a],M[a]-1)))
            out=out+part(b,c,1)+part(c,b,-1)
        return out.cpu().numpy()
    def lost_power(s,E):
        """power turned to heat in the materials, W, for fields from spectrum()"""
        q=tuple(slice(0,n-1) for n in s.N); sh=lambda v,a:v.view([-1 if r==a else 1 for r in range(3)]); d=[dev(a) for a in s.d]; D=[dev(a[:-1]) for a in s.dd]; pec=torch.as_tensor(s.pec[(slice(None),)+q],device="cuda"); out=0
        for a in range(3): o=[r for r in range(3) if r!=a]; out=out+.5*(E[:,a].abs()**2*s.sig_edge[a][q]*sh(d[a],a)*sh(D[o[0]],o[0])*sh(D[o[1]],o[1])*~pec[a]).sum((1,2,3))
        return out.cpu().numpy()
