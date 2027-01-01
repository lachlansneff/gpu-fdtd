"""Test model: a small flexible tag with a coin cell and a helical 1206-size chip antenna, or the same antenna on an FR4 board (kind='evb'), optionally against a surface"""
import numpy as np
from gpufdtd import *
def chip_antenna(s,ax,yf,N,er,wm,tand,hz=(0.2,1.1),z0=0.,sx=1,f=2.45e9,body=True):
    """Stand-in for a 1206 chip antenna (3.2 x 1.6 x 1.3 mm): feed cap at the top end (y=yf..yf+.5), helix of N turns along y, open far end near the anchor pad.
    wm: helix width in x. ax: centre x."""
    if body: s.box(ax-.8,ax+.8,yf,yf+3.2,z0,z0+1.3,er,2*np.pi*f*E0*er*tand)
    for y0 in(yf,yf+2.7):
        s.rect(ax-.8,ax+.8,y0,y0+.5,z0); s.rect(ax-.8,ax+.8,y0,y0+.5,z0+1.3)
    s.ywall(ax-.8,ax+.8,yf,z0,z0+1.3); s.ywall(ax-.8,ax+.8,yf+3.2,z0,z0+1.3)
    if N<=0:    # second, very different family: a plain bar (length -N mm past the feed cap) whose loading coil is a lumped inductance added outside the solver
        s.rect(ax-wm/2,ax+wm/2,yf,yf+.5-N,z0+hz[1]); return
    a,b=z0+hz[0],z0+hz[1]; y=yf+.5; p={5:.4,4:.4,3:.6}.get(N,2.0/N); xl,xr=ax-wm/2,ax+wm/2; w=.1
    # feed stub from cap to the first corner
    s.rect(xl-w,xl+w,yf,y+.1,a)
    for n in range(N):
        y=yf+.5+n*p
        s.rect(xl-w,xr+w,y,y+.1,a)               # bottom run
        s.xwall(xr,y,y+.1,a,b)
        s.rect(xl-w,xr+w,y+p/2-.0,y+p/2+.1,b) ; s.rect(xr-w,xr+w,y,y+p/2+.1,b)
        s.xwall(xl,y+p/2,y+p/2+.1,a,b)
        s.rect(xl-w,xl+w,y+p/2,y+p+.1,a)
def model(kind='tag',N=4,er=7.5,wm=1.0,tand=.003,GL=37.,cell=True,tail=True,surf=None,surft=6.,cover=None,far=18.,h=.1,fr4=1.0,R=50.,cellx=8.5,pad=6.,run=True,hz=(0.2,1.1),band=None,adh=.17,npml=5,grid={},dcell=20.,tailh=1.35,gap=0.,ring=None,dy=0.,notch=6.5):
    """kind tag: 37x20 flex; evb: GL x 20 FR4. y grows from the top edge to the antenna end as in the layout (feed pad at y=15, ground edge 13.5)."""
    W=GL if kind=='evb' else 37.; H=20.; ax=W-1.7; yf=15.0; ge=13.5
    k={**dict(g=.6,he=.9,hmax=4.),**grid}
    x=mesh(-far,W+far,[(ax-1.2,ax+1.2,h)],[0,W,W-6.5]+([cellx-dcell/2,cellx+dcell/2] if kind=='tag' else []),**k); y=mesh(-far,H+far,[(ge-.1,yf+3.3,h)],[0,H,20-6.5]+([7.,13.] if kind=='tag' else []),**k)
    top=1.3+.05
    zt=[(0.,1.3,h)]
    if cover: zt=[(0.,1.3,h),(1.3,1.5,.1)]
    if kind=='tag':
        # below the copper plane: flex 0.1 (PI), stiffener+tape adh+0.1
        zb=[(-.1-.1-adh,-.1,(.1+adh)/2),(-.1,0.,.1)]
    else: zb=[(-fr4,0.,fr4/max(2,round(fr4/.25)))]
    if surf and surft<12: zb=[(zb[0][0]-gap-surft,zb[0][0]-gap,min(.5,surft/3))]+([(zb[0][0]-gap,zb[0][0],max(gap/2,.05))] if gap>0 else [])+zb
    z=mesh(-far-(surft if surf else 0),far+1,zb+zt,**k)
    s=Sim(x,y,z,npml); s.W=W; 
    w0=2*np.pi*2.45e9*E0
    if kind=='tag':
        s.box(-pad*0,W,0,H,-.1,0,3.3,w0*3.3*.008); s.box(0,W,0,H,-.2,-.1,4.4,w0*4.4*.02); s.box(-pad if surf or adh>.1 else 0,W+(pad if surf or adh>.1 else 0),-(pad if surf or adh>.1 else 0),H+(pad if surf or adh>.1 else 0),-.2-adh,-.2,3.0,w0*3.0*.03)
    else: s.box(0,W,0,H,-fr4,0,4.3,w0*4.3*.018)
    zs=zb[0][0] if not surf else (-.2-adh if kind=='tag' else -fr4)-gap
    if surf and surf!='metal':
        e,t=surf; L=1e3; s.box(-L,L,-L,L,(zs-surft) if surft<12 else -L,zs,e,w0*e*t)
    if surf=='metal':
        k=s.near(2,zs); s.pec[0,:,:,k]=1; s.pec[1,:,:,k]=1
    if cover:   # film over the whole top: on the chip's top face, sloping sides approximated as vertical film walls
        e,t=cover; s.box(ax-3.5,W+2.5,ge-2,H+2.5,1.3,1.5,e,w0*e*t); 
        s.box(W+2.4,W+2.7,ge-2,H+2.7,-.2,1.5,e,w0*e*t); s.box(ax-3.5,W+2.7,H+2.4,H+2.7,-.2,1.5,e,w0*e*t)
    chip_antenna(s,ax,yf+dy,N,er,wm,tand,hz)
    n=notch
    gnd=lambda X,Y:(X>0)&(X<W)&(Y>0)&(Y<H)&~((X>W-n)&(Y>20-n))
    s.sheet(gnd,0.)
    if kind=='evb':
        k=s.near(2,-fr4); s.sheet(gnd,-fr4); 
        # stitched edges
        X=s.near(0,W-n); s.xwall(W-n,20-n,H,-fr4,0); s.ywall(W-n,W,20-n,-fr4,0); s.ywall(0,W,0,-fr4,0); s.ywall(0,W-n,H,-fr4,0); s.xwall(0,0,H,-fr4,0); s.xwall(W,0,20-n,-fr4,0)
    if kind=='tag':
        if cell: s.solid(lambda X,Y:(X-cellx)**2+(Y-10)**2<(dcell/2)**2,0.,1.3)
        if tail: s.xwall(0.,8.,12.,0,1.3) ; s.rect(0.,cellx,8.,12.,1.3)
    s.rect(ax-.15,ax+.15,ge+.3,yf+dy+.1,0.)        # feed trace
    s.port(ax-.15,ax+.15,ge,ge+.3,0.,R=R)
    if run: s.run()
    return s
