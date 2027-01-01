"""Independent check: a straight thin wire by Hallen's integral equation (no field grid at all)"""
import numpy as np
def wire_z(L,a,f,n=161):
    """input impedance of a centre-fed wire, length L, radius a (m), reduced kernel, pulse basis"""
    k=2*np.pi*f/299792458.; eta=376.730313; d=L/n; z=(np.arange(n)-(n-1)/2)*d; x,w=np.polynomial.legendre.leggauss(16); A=np.zeros((n,n+1),complex)
    for i in range(n):
        for s in range(8):      # eight sub-intervals per segment resolve the near-singular kernel
            u=z-d/2+(s+.5)*d/8; t=u[:,None]+x[None]*d/16; r=np.sqrt((z[i]-t)**2+a*a); A[i,:n]+=(np.exp(-1j*k*r)/(4*np.pi*r)*w[None]*d/16).sum(1)
    # ends carry no current: drop the two end segments' unknowns in favour of I(+-L/2)=0
    A[:,n]=-np.cos(k*z)*1; b=-1j/(2*eta)*np.sin(k*abs(z)); M=np.vstack([A,np.r_[1.5,-.5,np.zeros(n-1)]]); I=np.linalg.lstsq(M,np.r_[b,0],rcond=None)[0]
    return 1/I[n//2]
