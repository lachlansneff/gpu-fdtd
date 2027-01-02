"""Compile the CUDA sources on first use and cache the libraries"""
import ctypes, hashlib, os, shutil, subprocess, threading
HERE=os.path.dirname(os.path.abspath(__file__)); ONE=threading.Lock()
def cache_dir():
    d=os.environ.get("GPUFDTD_CACHE") or os.path.join(os.path.expanduser("~"),".cache","gpufdtd"); os.makedirs(d,exist_ok=True); return d
def nvcc():
    for p in (os.environ.get("NVCC"),shutil.which("nvcc"),"/usr/local/cuda/bin/nvcc"):
        if p and os.path.exists(p): return p
    raise RuntimeError("nvcc not found: install the CUDA toolkit or set NVCC")
def arch():
    import torch
    a,b=torch.cuda.get_device_capability(); return f"sm_{a}{b}"
def library(src,defs={},regs=None):
    path=os.path.join(HERE,src); code=open(path).read(); ar=arch()
    key=hashlib.sha1((code+repr(sorted(defs.items()))+str(regs)+ar).encode()).hexdigest()[:16]; so=os.path.join(cache_dir(),key+".so")
    with ONE:
        if os.path.exists(so): return ctypes.CDLL(so)
        tmp=f"{so}.{os.getpid()}"
        r=subprocess.run([nvcc(),"-O3","--use_fast_math",f"-arch={ar}","-shared","-Xcompiler","-fPIC"]+([f"-maxrregcount={regs}"] if regs else [])+[f"-D{k}={v}" for k,v in defs.items()]+["-o",tmp,path],capture_output=True,text=True)
        if r.returncode: raise RuntimeError(r.stderr[-3000:])
        os.replace(tmp,so); return ctypes.CDLL(so)
