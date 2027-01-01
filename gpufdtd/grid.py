"""Graded grid lines. Cells are small where you ask and grow in proportion to the distance from there."""
import numpy as np
class Lines(np.ndarray):
    """grid lines that remember the span of the features they were made for"""
    span=None
    def __array_finalize__(s,o): s.span=getattr(o,"span",None)
def mesh(lo,hi,fine,pts=(),g=.6,go=None,he=.9,hmax=4.):
    """Grid lines from lo to hi.
    fine: [(a,b,h)] stretches with cells of about h.  pts: positions that must be grid lines and have cells of about he beside them (board edges, say).
    g: growth slope between features, go: slope outside all of them, hmax: largest cell."""
    go=g if go is None else go; fine=sorted((float(a),float(b),float(h)) for a,b,h in fine); pts=[round(float(p),6) for p in pts]
    P=sorted(set([float(lo),float(hi)]+pts+[v for s in fine for v in s[:2]])); a=min(pts+[fine[0][0]]); b=max(pts+[fine[-1][1]])
    X=np.linspace(lo,hi,8001); h=np.full_like(X,hmax); gs=np.where((X<a)|(X>b),go,g); cum=np.r_[0,np.cumsum((gs[1:]+gs[:-1])/2*np.diff(X))]; D=lambda p:abs(cum-np.interp(p,X,cum))
    for s in fine:
        h=np.minimum(h,s[2]+np.minimum(np.where(X<s[0],D(s[0]),np.inf),np.where(X>s[1],D(s[1]),np.inf))); q=(X>=s[0])&(X<=s[1]); h[q]=np.minimum(h[q],s[2])
    for p in pts: h=np.minimum(h,he+D(p))
    c=np.r_[0,np.cumsum((1/h[1:]+1/h[:-1])/2*np.diff(X))]; out=[float(lo)]
    for p,q in zip(P[:-1],P[1:]):
        if q-p<1e-5: continue
        sg=[s[2] for s in fine if s[0]-1e-6<=p and q<=s[1]+1e-6]
        if sg: n=max(1,int(round((q-p)/min(sg)))); out+=list(p+(q-p)*np.arange(1,n+1)/n); continue
        u,v=np.interp([p,q],X,c); n=max(1,int(np.ceil(v-u-.25))); out+=list(np.interp(u+(v-u)*np.arange(1,n+1)/n,c,X)); out[-1]=q
    r=np.array(out).view(Lines); r.span=(a,b); return r
