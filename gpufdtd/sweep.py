"""Many simulations in a row, with the preparation of the next ones overlapping the stepping of the current one"""
import threading, torch
from concurrent.futures import ThreadPoolExecutor
def sweep(make,cases,result,workers=3,**run):
    """make(case) -> Sim, drawn but not run.  result(sim,case) -> what to keep; it is called straight after the run, while the fields are still there, and should not return the Sim.
    Further arguments go to Sim.run. Returns the results in the order of the cases. Each simulation is a full run, the same as on its own."""
    own=threading.local()
    def one(c):
        if not hasattr(own,"s"): own.s=torch.cuda.Stream()
        with torch.cuda.stream(own.s): return result(make(c).run(**run),c)
    with ThreadPoolExecutor(workers) as ex: return list(ex.map(one,cases))
