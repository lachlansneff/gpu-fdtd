"""Finish a run analytically. After the source has died the whole field state obeys x[k+1]=A x[k]; A is fitted on full-state snapshots
(through their Gram matrix) and the rest of the ring-down is summed in closed form. This needs far less time than waiting for the port signal to die."""
import numpy as np
TOL=1e-4     # modes weaker than this, relative to the strongest, are dropped. The snapshots and their products are single precision, so far weaker ones are rounding noise and make the result jump with the run length
def fit(G,tol=TOL):
    """G: Gram matrix of consecutive snapshots. Returns the projected propagator, the basis (columns over snapshots) and the last state in it"""
    lam,U=np.linalg.eigh(G[:-1,:-1]); m=lam>tol**2*lam[-1]; lam=lam[m]; S=U[:,m]/np.sqrt(lam); w,W=np.linalg.eig(S.T@G[:-1,1:]@S)
    w=np.where(abs(w)>=.9999,w/abs(w)*.9999,w); return w,S@W,np.linalg.solve(W,S.T@G[:-1,-1])      # eigenvalues, modes over snapshots, amplitudes at the last snapshot
def port_spectrum(f,u,v,dt,ks,ch,G,R,t1,t2=None,tol=TOL):
    """Port voltage and current spectra. ks: step index of each snapshot, ch: steps between snapshots, [t1,t2]: window used for the fit"""
    sel=np.where((ks*dt>=t1)&(ks*dt<=(t2 or np.inf)))[0]; w_,M,a=fit(G[np.ix_(sel,sel)],tol); ks=ks[sel]; n0=ks[-1]
    va=np.r_[u[0]/2,(u[1:]+u[:-1])/2]; amp=(va[ks[:-1]]@M)*a; q=w_**(1/ch); w=2j*np.pi*np.atleast_1d(f)[:,None]*dt
    K=np.exp(-w*np.arange(n0)[None]); V=K@va[:n0]+(amp[None]*np.exp(-w*n0)/(1-q[None]*np.exp(-w))).sum(1); return V,(K@v[:n0]-V)/R
def field_weights(f,dt,ks,ch,G,t1,tol=TOL):
    """Weights c[f,snapshot] so that the sum over snapshots of c*x is the spectrum of the state x. Needs snapshots from the start of the run"""
    sel=np.where(ks*dt>=t1)[0]; w_,M,a=fit(G[np.ix_(sel,sel)],tol); f=np.atleast_1d(f); z=np.exp(-2j*np.pi*f*dt); n=len(ks); c=np.zeros((len(f),n),complex)
    c[:,:n-1]=ch*z[:,None]**ks[None,:-1]; c[:,sel[:-1]]+=ch*(z**ks[-1])[:,None]*((a[None]/(1-w_[None]*(z**ch)[:,None]))@M.T); return c
