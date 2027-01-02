"""Steppers. Resident keeps every block of the grid in one GPU core's on-chip memory for the whole run; Plain handles any size."""
import ctypes, threading, weakref, numpy as np, torch
from .build import library
I3=ctypes.c_int*3; VP=ctypes.c_void_p; V3=VP*3; CI=ctypes.c_int; CF=ctypes.c_float
def dev(a,t=torch.float32): return torch.as_tensor(np.ascontiguousarray(a),dtype=t,device="cuda")
class P(ctypes.Structure):
    _fields_=[("N",I3),("nb",I3),("m",I3),("nt",CI),("ch",CI),("ts",CI),("nport",CI),("shw",CI),("snapw",CI),("st",V3),("d",V3),("dd",V3),("be",V3),("ce",V3),("bh",V3),("chh",V3),("port",VP),("cs",VP),("wt",VP),("src",VP),("out",VP),("mail",VP),("snap",VP),("err",VP),("dm",CF),("kap",CF),("nthr",CI),("na",CI),("ida",VP),("atab",VP),("dte",CF)]
class Q(ctypes.Structure):
    _fields_=[("N",I3),("nport",CI),("dm",CF),("dte",CF),("d",V3),("dd",V3),("be",V3),("ce",V3),("bh",V3),("chh",V3),("id",VP),("tab",VP),("port",VP),("cs",VP),("wt",VP),("src",VP),("out",VP),("F",VP*6),("PE",VP),("PH",VP)]

# ---- cutting the grid into blocks ----
SHMAX=25344      # 32-bit words of shared memory one block may use (99 kB)
RB=90            # registers a thread needs besides 7 per layer
def regs(nth):
    """registers a thread can have: each quarter of a core holds 16384 and a quarter of the warps, rounded up"""
    return np.minimum(255,16384//(-(-nth//128)*32)//8*8)
def splits(n,p):
    """block sizes along one axis: equal, or with the two outer (absorbing) blocks up to 5 cells thinner"""
    o=[]
    for q in range(0,6):
        if p==1: o.append([n]); break
        inner=p-2; e=int(np.floor((n+2*q)/p))-q
        if e<2: break
        if inner==0: o.append([n//2,n-n//2]); break
        b,r=divmod(n-2*e,inner); o.append([e]+[b+1]*r+[b]*(inner-r)+[e])
    return o
def zsplit(n,p):
    h=-(-n//p); v=[h]*(p-1)+[n-h*(p-1)]; return [v] if v[-1]>0 else []
def ghost_places(mx,my): return 16*int(np.bincount([(i+1)*my%16 for i in range(mx)]).max())
def shape_words(mx,my,lz,c0,c1,c2,na,nth,dup=1):
    yg=np.vectorize(ghost_places)(mx,my); w=(((mx+1)*my+15)//16*16+yg)*lz; return (4 if dup else 3)*w+6*na+8*lz+4*mx+4*my+4*c0*my*lz+4*c1*mx*lz+4*c2*nth
def axis_options(n,pml,pmax,eq=False):
    o={}; cs=np.r_[0,np.cumsum(pml)]
    for p in range(1,pmax+1):
        for x in (zsplit(n,p) if eq else splits(n,p)):
            c=np.r_[0,np.cumsum(x)]; o.setdefault((p,max(x),int((cs[c[1:]]-cs[c[:-1]]).max())),c)
    return list(o.items())
class Layout:
    """p: blocks per axis, cuts: where they start, q: most absorbing planes per block, nth: threads, m: largest block"""
def layouts(n,pml,na,cores):
    O=[axis_options(n[0],pml[0],8),axis_options(n[1],pml[1],9),axis_options(n[2],pml[2],8,True)]; K=[np.array([k for k,_ in o]) for o in O]
    if min(map(len,O))==0: return []
    I=np.stack(np.meshgrid(*[np.arange(len(o)) for o in O],indexing="ij"),-1).reshape(-1,3); p,m,q=[np.stack([K[a][I[:,a],c] for a in range(3)],1) for c in range(3)]
    nth=(m[:,0]*m[:,1]+31)//32*32; ok=(p.prod(1)<=cores)&(m[:,2]<=16)&(m[:,2]>=2)&(nth<=512); I,p,m,q,nth=I[ok],p[ok],m[ok],q[ok],nth[ok]
    a=(m[:,0],m[:,1],m[:,2],q[:,0],q[:,1],q[:,2],na,nth); w=shape_words(*a); dup=w<=SHMAX; w=np.where(dup,w,shape_words(*a,0)); ok=(7*m[:,2]+RB<=regs(nth))&(w<=SHMAX); I,p,m,q,nth,w,dup=I[ok],p[ok],m[ok],q[ok],nth[ok],w[ok],dup[ok]
    mx,my,mz=m.T; wq=-(-nth//128)*128; cost=wq*mz+.25*(q[:,0]*my*mz+q[:,1]*mx*mz+q[:,2]*wq)+1.*(wq+my*mz+mx*mz); out=[]
    for i in np.argsort(cost,kind="stable")[:24]:
        L=Layout(); L.p=tuple(map(int,p[i])); L.cuts=[O[a][I[i,a]][1] for a in range(3)]; L.q=[int(v) for v in q[i]]; L.nth=int(nth[i]); L.dup=int(dup[i]); L.m=tuple(map(int,m[i])); L.words=int(w[i]); L.cost=float(cost[i]); L.na=na; out.append(L)
    return out

class Pool:
    """the snapshot buffer of one thread"""
    def __init__(s): s.buf=None; s.key=None; s.use=0; POOLS.add(s)
POOLS=weakref.WeakSet(); _own=threading.local(); BUSY=threading.Lock()      # BUSY: one simulation at a time may hold the cores. Two started together could each get only some of them and wait for ever
def pool():
    if not hasattr(_own,"p"): _own.p=Pool()
    return _own.p
def stream(): return VP(torch.cuda.current_stream().cuda_stream)
def pooled(shape,key):
    """One snapshot buffer per thread, held only here, reused by every run and grown when needed, so that changing grid sizes don't pile up memory. Cleared only when the layout changes, since unused words in it stay zero.
    Returns the buffer and a ticket (pool, number): the contents are valid while the number equals pool.use"""
    n=int(np.prod(shape)); P_=pool(); P_.use+=1
    if P_.buf is None or P_.buf.numel()<n: P_.buf=None; torch.cuda.empty_cache(); P_.buf=torch.empty(int(n*1.1),device="cuda"); P_.key=None
    b=P_.buf[:n].view(shape)
    if P_.key!=(shape,key): b.zero_(); P_.key=(shape,key)
    return b,(P_,P_.use)
def release():
    """give the GPU memory back"""
    for q in list(POOLS): q.buf=q.key=None; q.use+=1
    torch.cuda.empty_cache()

class DoesNotFit(Exception): pass
def common(p,g,keep):
    def ptr(t): keep.append(t); return t.data_ptr()
    p.N=I3(*g.N); p.dm=g.dm; p.dte=g.dte
    for nm in ("d","dd","be","ce","bh","chh"): setattr(p,nm,V3(*[ptr(dev(np.r_[x,np.ones(n-len(x))] if nm=="d" else x)) for x,n in zip(getattr(g,nm),g.N)]))
    p.nport=len(g.port_idx); p.port=ptr(dev(g.port_idx,torch.int32)); p.cs=ptr(dev(g.port_cs)); p.wt=ptr(dev(g.port_wt)); return ptr

class Resident:
    def __init__(s,g,nt,ch,ts,src,snap=True,layout=None):
        """g: arrays prepared by Sim.build; nt steps, a snapshot every ch steps after step ts"""
        n=[q-1 for q in g.N]; cores=torch.cuda.get_device_properties(0).multi_processor_count; pm=[((g.ce[a]!=0)|(g.chh[a]!=0))[:n[a]] for a in range(3)]; na=32
        for _ in range(3):
            if layout is None or layout.na<na:
                c=layouts(n,pm,na,cores)
                if not c: raise DoesNotFit(str(g.N))
                layout=c[0]
            ids,tab,need=s.local(g,layout)
            if need<=na: break
            na=(need+15)//16*16
        L=s.layout=layout; s.nbk=int(np.prod(L.p)); mx,my,mz=L.m
        s.lib=library("resident.cu",dict(MX=mx,MY=my,LZ=mz,C0=L.q[0],C1=L.q[1],C2=L.q[2],NA=L.na,NTH=L.nth,DUP=L.dup,YGN=ghost_places(mx,my)),int(regs(L.nth)))
        if s.lib.max_threads()<L.nth: raise DoesNotFit("threads")
        s.keep=[]; p=s.p=P(); ptr=common(p,g,s.keep); p.nb=I3(*L.p); p.m=I3(*L.m); p.nthr=L.nth; p.na=L.na; p.shw=L.words; p.snapw=s.lib.snap_words(); p.st=V3(*[ptr(dev(x,torch.int32)) for x in L.cuts])
        p.ida=ptr(ids); p.atab=ptr(tab); p.nt=nt; p.ch=ch; p.ts=ts; p.src=ptr(dev(src)); s.out=torch.zeros(nt,device="cuda"); p.out=s.out.data_ptr(); p.kap=g.kap
        fm=max(mx,my)*max(my,mz); s.mail=torch.zeros(s.nbk*6*fm*4,device="cuda"); p.mail=s.mail.data_ptr(); s.err=torch.zeros(1,dtype=torch.int32,device="cuda"); p.err=s.err.data_ptr()
        s.steps=np.array([q for q in range(ch,nt+1,ch) if q>=ts]) if snap else np.zeros(0,int)
        s.shape=(len(s.steps),s.nbk*p.snapw) if snap else None; s.ticket=0; p.snap=None
        if snap: X,s.ticket=pooled(s.shape,(L.p,L.m,L.nth,L.na,tuple(L.q),tuple(map(tuple,L.cuts)))); p.snap=X.data_ptr()
    @staticmethod
    def local(g,L):
        """material numbers per block: 0 air, 1 no update, 2.. entries of the block's own table"""
        o=[torch.as_tensor(np.searchsorted(c,np.arange(N),side="right")-1,device="cuda").clamp(max=p-1) for c,N,p in zip(L.cuts,g.N,L.p)]; nbk=int(np.prod(L.p)); K=g.tab.shape[0]
        bl=(o[0][:,None,None]*L.p[1]+o[1][None,:,None])*L.p[2]+o[2][None,None,:]; kk=bl*K+g.id; seen=torch.zeros(nbk*K,dtype=torch.bool,device="cuda"); seen[kk.ravel()]=True; seen=seen.view(nbk,K); seen[:,:2]=True
        loc=torch.cumsum(seen,1)-1; need=int(loc.max()); ids=loc.view(-1)[kk].to(torch.uint16)
        if need>L.na: return None,None,need
        T=torch.zeros((nbk,L.na+1,6),device="cuda"); b,k=seen.nonzero(as_tuple=True); T[b,loc[b,k]]=g.tab[k]; return ids,T[:,1:].contiguous(),need
    def run(s):
        torch.cuda.current_stream().synchronize(); e=s.lib.fdtd_run(ctypes.byref(s.p),stream())
        if e or s.err.item(): raise RuntimeError("the solver stalled or failed")
        u=s.out.cpu().numpy().astype(float); s.keep=[]; s.mail=None; return u
    def gram(s): return gram(snapshots(s))
    def field_index(s):
        """position in a snapshot of component 0 for every grid edge (x,y,z cells inside the blocks); components are MX*MY words apart"""
        L=s.layout; mx,my,mz=L.m; o=[np.searchsorted(c,np.arange(c[-1]),side="right")-1 for c in L.cuts]; r=[np.arange(c[-1])-c[b] for c,b in zip(L.cuts,o)]
        b=(o[0][:,None,None]*L.p[1]+o[1][None,:,None])*L.p[2]+o[2][None,None,:]; return b*s.p.snapw+6*mx*my*r[2][None,None,:]+(r[0][:,None]*my+r[1][None,:])[:,:,None], mx*my

def snapshots(e):
    if e.shape is None or not e.ticket or e.ticket[0].use!=e.ticket[1]: raise RuntimeError("these snapshots were overwritten by a later run: call spectrum() before starting another run")
    return e.ticket[0].buf[:int(np.prod(e.shape))].view(e.shape)
def gram(X,c=1<<19):
    G=torch.zeros((X.shape[0],)*2,dtype=torch.float64,device="cuda")
    for i in range(0,X.shape[1],c): Y=X[:,i:i+c]; G+=(Y@Y.T).double()
    return G.cpu().numpy()

class Plain:
    def __init__(s,g,nt,ch,ts,src,snap=True):
        s.lib=library("plain.cu"); s.g=g; s.keep=[]; p=s.p=Q(); ptr=common(p,g,s.keep); p.id=ptr(g.id.to(torch.uint16).contiguous()); p.tab=ptr(g.tab.contiguous()); p.src=ptr(dev(src)); s.out=torch.zeros(nt,device="cuda"); p.out=s.out.data_ptr()
        s.F=torch.zeros([6]+g.N,device="cuda"); p.F=(VP*6)(*[s.F[i].data_ptr() for i in range(6)]); s.PE=torch.zeros([6]+g.N,device="cuda"); s.PH=torch.zeros_like(s.PE); p.PE=s.PE.data_ptr(); p.PH=s.PH.data_ptr()
        s.nt,s.ch,s.ts,s.want=nt,ch,ts,snap; s.shape=None; s.N=list(g.N); s.steps=np.array([q for q in range(ch,nt+1,ch) if q>=ts]) if snap else np.zeros(0,int)
    def run(s):
        g=s.g
        if s.want:
            b,c=g.weights(); ib=torch.where(b>0,b.clamp(min=1e-38)**-.5,0.); ic=c**-.5; rb=b**.5*g.kap; rc=c**.5*g.kap; m=[((g.ce[a]!=0)|(g.chh[a]!=0)) for a in range(3)]
            m=[torch.as_tensor(np.broadcast_to(v.reshape([-1 if q==a else 1 for q in range(3)]),g.N).copy(),device="cuda").ravel().nonzero()[:,0] for a,v in enumerate(m)]
            # memory terms: (array, component, axis, weight)
            H=[(0,0,2),(1,0,1),(2,1,2),(3,1,0),(4,2,1),(5,2,0)]; s.shape=(len(s.steps),6*int(np.prod(g.N))+4*sum(len(v) for v in m)); X,s.ticket=pooled(s.shape,"plain")
        k=0; t=0
        for t1 in range(s.ch,s.nt+1,s.ch):
            if s.lib.plain_steps(ctypes.byref(s.p),t,t1): raise RuntimeError("the solver failed")
            t=t1
            if s.want and t1>=s.ts:
                o=X[k]; k+=1; n=ib[0].numel(); torch.stack([s.F[a]*ib[a] for a in range(3)]+[s.F[3+a]*ic[a] for a in range(3)],out=o[:6*n].view([6]+g.N)); q=6*n
                for c_,a,w in H:
                    for A,r in ((s.PH,rc),(s.PE,rb)): l=len(m[a]); o[q:q+l]=A[c_].ravel()[m[a]]*r[w].ravel()[m[a]]; q+=l
        u=s.out.cpu().numpy().astype(float); s.g=s.F=s.PE=s.PH=None; s.keep=[]; return u
    def gram(s): return gram(snapshots(s))
    def field_index(s):
        N=s.N; n=int(np.prod(N)); return np.arange(n).reshape(N)[:-1,:-1,:-1],n
