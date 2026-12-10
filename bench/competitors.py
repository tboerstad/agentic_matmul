"""Competitor matmul bench on the bench/focus.mojo shape set.

One library and dtype per process, so OpenBLAS, MKL and PyTorch (oneDNN)
thread pools never share a process. Each epoch takes the peak GFLOPS over
REPS calls per shape. Prints one JSON line per run.

Usage: python bench/competitors.py LIB DTYPE [EPOCHS] [REPS]
  LIB    numpy (OpenBLAS), mkl (cblas via ctypes), torch (oneDNN / MKL)
  DTYPE  f64, f32 (all libs); bf16, f16 (mkl, torch)

MKL bf16 and f16 use cblas_gemm_bf16bf16f32 and cblas_gemm_f16f16f32, so C is
float32 for those two. PyTorch keeps C in the input dtype.
Summarize a JSONL file of runs with bench/competitors_summary.py.
"""
import sys, time, ctypes, glob, os, json
import numpy as np
lib, dt = sys.argv[1], sys.argv[2]
EP = int(sys.argv[3]) if len(sys.argv) > 3 else 4
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 10
SHAPES = [("decode",1,11008,2048),("prefill",96,11008,2048),("sq512",512,512,512),("sq1024",1024,1024,1024),
 ("sq2048",2048,2048,2048),("M512-g",512,4096,4096),("up-m256",256,11008,2048),("up-m512",512,11008,2048),
 ("dn-m512",512,2048,11008),("sq128",128,128,128),("sq256",256,256,256),("sq384",384,384,384),
 ("box512",512,128,512),("oddN",512,11007,2048),("sq300",300,300,300),("sq320",320,320,320)]
rng = np.random.default_rng(0)
def mk(m,n,k):
    A = rng.standard_normal((m,k)); B = rng.standard_normal((k,n))
    if lib == "torch":
        import torch
        t = {"f64":torch.float64,"f32":torch.float32,"bf16":torch.bfloat16,"f16":torch.float16}[dt]
        a = torch.from_numpy(A).to(t).contiguous(); b = torch.from_numpy(B).to(t).contiguous()
        c = torch.empty((m,n),dtype=t)
        return lambda: torch.matmul(a,b,out=c)
    if lib == "numpy":
        t = {"f64":np.float64,"f32":np.float32}[dt]
        a=A.astype(t); b=B.astype(t); c=np.empty((m,n),t)
        return lambda: np.matmul(a,b,out=c)
    if lib == "mkl":
        mkl = ctypes.CDLL(sorted(glob.glob(os.path.join(sys.prefix,"lib","libmkl_rt.so*")))[-1])
        I=ctypes.c_int; P=ctypes.c_void_p
        if dt in ("f64","f32"):
            t = np.float64 if dt=="f64" else np.float32
            f = mkl.cblas_dgemm if dt=="f64" else mkl.cblas_sgemm
            S = ctypes.c_double if dt=="f64" else ctypes.c_float
            a=np.ascontiguousarray(A.astype(t)); b=np.ascontiguousarray(B.astype(t)); c=np.empty((m,n),t)
            args=(I(101),I(111),I(111),I(m),I(n),I(k),S(1.0),P(a.ctypes.data),I(k),P(b.ctypes.data),I(n),S(0.0),P(c.ctypes.data),I(n))
            keep = (a, b, c)  # the closure must own the buffers it passes by address
            return lambda: (keep, f(*args))
        # bf16/f16 inputs, f32 output
        if dt=="bf16":
            a=(A.astype(np.float32).view(np.uint32)>>16).astype(np.uint16); b=(B.astype(np.float32).view(np.uint32)>>16).astype(np.uint16)
            f=mkl.cblas_gemm_bf16bf16f32
        else:
            a=A.astype(np.float16); b=B.astype(np.float16); f=mkl.cblas_gemm_f16f16f32
        a=np.ascontiguousarray(a); b=np.ascontiguousarray(b); c=np.empty((m,n),np.float32)
        F=ctypes.c_float
        args=(I(101),I(111),I(111),I(m),I(n),I(k),F(1.0),P(a.ctypes.data),I(k),P(b.ctypes.data),I(n),F(0.0),P(c.ctypes.data),I(n))
        keep = (a, b, c)  # the closure must own the buffers it passes by address
        return lambda: (keep, f(*args))
res = {}
fns = {}
for name,m,n,k in SHAPES:
    fn = mk(m,n,k); fns[name]=(fn,m,n,k)
    for _ in range(3): fn()
for e in range(EP):
    for name,(fn,m,n,k) in fns.items():
        best=1e9
        for _ in range(REPS):
            t0=time.perf_counter(); fn(); dtm=time.perf_counter()-t0
            best=min(best,dtm)
        res.setdefault(name,[]).append(2*m*n*k/best/1e9)
print(json.dumps({"lib":lib,"dtype":dt,"res":res}))
