"""python tests/test_solver.py, or pytest tests/. Needs an NVIDIA GPU and nvcc"""
import json, os, sys, traceback, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,os.path.dirname(H)]
import gpufdtd as gf, tagmodel as TM, wire
REF=json.load(open(os.path.join(H,"references.json"))); F=np.array(REF["f_GHz"])*1e9
mismatch=lambda a,b:abs((a-b)/(a+np.conj(b)))
def model(name,**k):
    m=dict(REF["cases"][name]["model"]); m.setdefault("GL",46.); m={a:tuple(b) if isinstance(b,list) else b for a,b in m.items()}; return TM.model(N=5,run=False,**m,**k)
def test_resident_equals_plain():
    a=model("tag").run(T=1.5e-9,engine="resident"); b=model("tag").run(T=1.5e-9,engine="plain")
    assert abs(a.u-b.u).max()<2e-6*abs(b.u).max(); assert mismatch(a.Z(F),b.Z(F))[:8].max()<.005
def test_energy_balance():
    s=model("evb").run(fields=True); f=[2e9,2.45e9,4.9e9]; E,H,z=s.spectrum(f); total=s.lost_power(E)+s.flux(E,H,6); assert abs(total-1).max()<.005; assert abs(z-s.Z(f)).max()<1e-6
LIMITS=[("tag",.03),("evb",.035),("glass",.065),("skin",.02),("water",.09),("evb GL30",.04),("metal on",.2),("metal 6mm",.25)]     # largest error allowed at 2.4, 2.45 and 2.5 GHz
def test_accuracy_2p4_band():
    for name,limit in LIMITS:
        r=np.array([complex(*v) for v in REF["cases"][name]["Z"]]); s=model(name).run(); e=mismatch(s.Z(F),r); print("  %-10s %3.1f ns, error 2.4/2.45/2.5 GHz %s (limit %s)"%(name,s.T*1e9,e[2:5].round(3),limit)); assert e[2:5].max()<limit
def test_run_length_does_not_matter():
    """the closed-form ring-down must give the same answer whichever length the run has"""
    for name,limit in (("tag",.002),("evb",.002),("skin",.03),("metal on",.015)):
        r=model(name).run(T=4e-9).Z(F[1:5]); e=max(mismatch(model(name).run(T=t*1e-9).Z(F[1:5]),r).max() for t in (1.42,1.49,1.5,1.56,1.63)); print("  %-10s largest change %.4f (limit %s)"%(name,e,limit)); assert e<limit
def test_sweep_equals_one_by_one():
    """batch runs overlap their preparation; the answers must not notice, also when grid sizes change and one run needs the plain stepper"""
    cases=[("tag",.7),("evb",.7),("tag",.6),("tag",.7),("evb",.45),("skin",.7),("tag",.7)]; make=lambda c:model(c[0],grid=dict(g=c[1]))
    a=np.array(gf.sweep(make,cases,lambda s,c:s.Z(F[1:5]),T=1.5e-9)); b=np.array([make(c).run(T=1.5e-9).Z(F[1:5]) for c in cases]); e=mismatch(a,b).max(1); print("  largest differences",e); assert e.max()<1e-3
def test_dipole_against_wire_method():
    """flat strip 1 mm wide, 50 mm long = round wire of radius 0.25 mm; the wire method has no field grid"""
    x=gf.mesh(-35,35,[(-.5,.5,.125)]); z=gf.mesh(-35,35,[(-.25,.25,.125)]); y=gf.mesh(-60,60,[(-.5,.5,.25)],[-25,25],he=.25); s=gf.Sim(x,y,z); s.rect(-.5,.5,-25,-.5,0); s.rect(-.5,.5,.5,25,0); s.port(-.5,.5,-.5,.5,0,R=75.); s.run(f0=3e9)
    f=np.linspace(2.5e9,3.1e9,61); a=s.Z(f); b=np.array([wire.wire_z(.05,.25e-3,v) for v in f]); fa,fb=[np.interp(0,v.imag,f) for v in (a,b)]; print(fa/1e9,fb/1e9,np.interp(fa,f,a.real),np.interp(fb,f,b.real))
    assert abs(fa/fb-1)<.025; assert abs(np.interp(fa,f,a.real)-np.interp(fb,f,b.real))<2
def test_painted_shapes():
    a=TM.model("tag",N=5,GL=46.,surf=(6.5,0.),surft=3.,run=False); b=TM.model("tag",N=5,GL=46.,surf=(1.0001,0.),surft=3.,run=False); b.paint(lambda X,Y,Z:(Z<-.37)&(Z>-3.37)&(X<1e9),6.5); assert np.allclose(a.eps,b.eps)
    a=TM.model("tag",N=5,GL=46.,run=False); b=TM.model("tag",N=5,GL=46.,run=False); g=lambda X,Y:(X>2)&(X<20)&(Y>-9)&(Y<-3); a.sheet(g,0.); b.shell(lambda X,Y,Z:(Z<0)&(X<1e9)&(Y<1e9),lambda X,Y,Z:g(X,Y)&(Z<1e9)); assert (a.pec==b.pec).all()
def test_memory_and_stale_fields():
    """many grid sizes must not pile up GPU memory, and fields of an overwritten run must be refused"""
    import cupy; gf.release(); a=model("tag").run(T=1.5e-9,fields=True)
    for k in range(6): model("tag",grid=dict(g=.6+.05*k)).run(T=1.5e-9)
    assert cupy.get_default_memory_pool().total_bytes()<3e9,cupy.get_default_memory_pool().total_bytes()/1e9
    try: a.spectrum([2.45e9]); raise AssertionError("stale fields were returned")
    except RuntimeError: pass
if __name__=="__main__":
    bad=0
    for n,f in list(globals().items()):
        if n.startswith("test_"):
            try: f(); print("passed",n)
            except Exception: traceback.print_exc(); print("FAILED",n); bad=1
    sys.exit(bad)
