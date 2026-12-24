import ctypes
from pathlib import Path
import subprocess
import sys
import time

import torch

import os
tools = Path(__file__).resolve().parents[1]
repo = tools.parents[1]
root = Path(os.environ.get("STRATA_DSPINE2_ARTIFACTS", repo.parent))
sys.path.insert(0, str(tools))
from gpu_draft import CudaHandle, CudaView, NativeWY7, check
from reference import bf

device = torch.device("cuda")
torch.cuda.init()
lib = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.12")
lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), CudaHandle, ctypes.c_uint]
lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(CudaHandle), ctypes.c_void_p]
lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.cudaFree.argtypes = [ctypes.c_void_p]

if len(sys.argv) == 2:
    handle = CudaHandle.from_buffer_copy(sys.stdin.buffer.read(64))
    pointer = ctypes.c_void_p()
    check(lib.cudaIpcOpenMemHandle(ctypes.byref(pointer), handle, 1), "import")
    view = torch.as_tensor(CudaView(pointer.value, (7,), "<i4"), device=device)
    assert view.data_ptr() == pointer.value
    view.copy_(torch.arange(7, dtype=torch.int32, device=device))
    torch.cuda.synchronize()
    del view
    check(lib.cudaIpcCloseMemHandle(pointer), "close")
    sys.exit(0)

pointer = ctypes.c_void_p()
check(lib.cudaMalloc(ctypes.byref(pointer), 28), "allocate")
try:
    handle = CudaHandle()
    check(lib.cudaIpcGetMemHandle(ctypes.byref(handle), pointer), "export")
    subprocess.run([sys.executable, __file__, "--child"], input=bytes(handle), check=True, timeout=15)
    view = torch.as_tensor(CudaView(pointer.value, (7,), "<i4"), device=device)
    assert view.tolist() == list(range(7))
    del view
    print("GPU IPC verified across two processes with zero-copy tensor and device-write", flush=True)
finally:
    check(lib.cudaFree(pointer), "free")

wy7 = NativeWY7(root / "libstrata-dspine2-wy7.so")
torch.manual_seed(20261224)
scale = 128 ** -0.5
for case in ("warm", "cold", "large decay", "zero beta"):
    q, k, v = [torch.randn((7, 32, 128), device=device) * 0.1 for _ in range(3)]
    q, k = [x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (q, k)]
    native = torch.randn((128, 32, 128), device=device) * 0.04
    g = -torch.rand((7, 32), device=device)
    beta = torch.rand((7, 32), device=device)
    if case == "cold":
        native.zero_()
    elif case == "large decay":
        g.fill_(-150.0)
    elif case == "zero beta":
        beta.zero_()
    state = native.clone()
    out = wy7(q, k, v, g, beta, native)
    torch.cuda.synchronize()
    assert torch.equal(native, state)
    qh, kh, vh = (x.transpose(0, 1) for x in (q, k, v))
    st = bf(native.permute(1, 0, 2).contiguous())
    rq, rk = bf(qh) @ st, bf(kh) @ st
    cg = g.t().cumsum(-1)
    eye = torch.eye(7, device=device)
    lower = torch.ones_like(eye).tril(-1).bool()
    pd = (cg[:, :, None] - cg[:, None, :]).masked_fill(~lower, -torch.inf).exp()
    decay = cg[..., None].exp()
    be = beta.t()[..., None]
    lower_sys = (kh @ kh.transpose(-1, -2)) * be * pd
    rhs = (vh - rk * decay) * be
    delta = torch.linalg.solve_triangular(lower_sys, rhs, upper=False, unitriangular=True)
    expected = ((rq * scale) * decay + (((qh * scale) @ kh.transpose(-1, -2)) * (pd + eye)) @ delta).transpose(0, 1)
    torch.testing.assert_close(out, expected, atol=2e-6, rtol=2e-5)
    print(case, "max absolute error", (out - expected).abs().max().item(), flush=True)
for _ in range(5):
    wy7(q, k, v, g, beta, native)
torch.cuda.synchronize()
a = torch.cuda.Event(enable_timing=True)
b = torch.cuda.Event(enable_timing=True)
a.record()
for _ in range(100):
    wy7(q, k, v, g, beta, native)
b.record()
b.synchronize()
print(f"WY7 {a.elapsed_time(b)/100:.4f} CUDA event ms per launch", flush=True)
