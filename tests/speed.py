"""Wall time of whole simulations, geometry to impedance. Use an otherwise idle GPU; the first run of a new grid size also compiles."""
import os,sys,time,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,os.path.dirname(H)]
import test_solver as t
for n in t.REF["cases"]:
    w=[]
    for _ in range(6): a=time.time(); s=t.model(n).run(); s.Z(t.F); w.append(time.time()-a)
    print("%-10s %s cells, %.2f ns, first %.0f ms, then %.0f ms (median)"%(n,np.prod(s.n),s.T*1e9,w[0]*1e3,np.median(w[1:])*1e3))
