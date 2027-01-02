"""Many simulations in a row, with the preparation of the next ones overlapping the stepping of the current one"""
import queue, threading, cupy as cp
from concurrent.futures import ThreadPoolExecutor
STREAMS=queue.SimpleQueue()      # kept for the next sweep, because memory that CuPy has set aside belongs to a stream
def sweep(make,cases,result,workers=3,**run):
    """make(case) -> Sim, drawn but not run.  result(sim,case) -> what to keep; it is called straight after the run, while the fields are still there, and should not return the Sim.
    Further arguments go to Sim.run. Returns the results in the order of the cases. Each simulation is a full run, the same as on its own."""
    own=threading.local(); used=[]
    def one(c):
        if not hasattr(own,"s"):
            try: own.s=STREAMS.get_nowait()
            except queue.Empty: own.s=cp.cuda.Stream()
            used.append(own.s)
        with own.s: return result(make(c).run(**run),c)
    try:
        with ThreadPoolExecutor(workers) as ex: return list(ex.map(one,cases))
    finally:
        for q in used: STREAMS.put(q)
