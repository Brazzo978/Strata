import ctypes
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile

import torch

import os
tools = Path(__file__).resolve().parents[1]
repo = tools.parents[1]
root = Path(os.environ.get("STRATA_DSPINE2_ARTIFACTS", repo.parent))
sys.path.insert(0, str(tools))
from gpu_draft import CudaHandle, CudaView, check

torch.cuda.init()
lib = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so.12")
lib.cudaIpcGetMemHandle.argtypes = [ctypes.POINTER(CudaHandle), ctypes.c_void_p]
lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.cudaFree.argtypes = [ctypes.c_void_p]
lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
head = 0
boundary = 2048 * 4
recurrent = boundary + 3 * 7 * 2048 * 4
qsa = recurrent + 2 * 128 * 32 * 128 * 4
ids = qsa + 5 * 2 * 512 * 2 * 4 * 256 * 2
size = ids + 28 + 3 * 7 * 2048 * 4
device = torch.device("cuda")
pointer = ctypes.c_void_p()
check(lib.cudaMalloc(ctypes.byref(pointer), size), "allocate")
try:
    check(lib.cudaMemset(pointer, 0, size), "initialize")
    buffer = torch.as_tensor(CudaView(pointer.value + head, (2048,), "<f4"), device=device)
    torch.manual_seed(24)
    buffer.normal_(0, 0.02)
    assert buffer.data_ptr() == pointer.value
    proposals = torch.as_tensor(CudaView(pointer.value + ids, (7,), "<i4"), device=device)
    handle = CudaHandle()
    check(lib.cudaIpcGetMemHandle(ctypes.byref(handle), pointer), "export")
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "d.sock"
        proc = subprocess.Popen([sys.executable, tools / "serve_draft.py", "serve",
                                 root / "checkpoint", root / "target-vocab-bf16.safetensors", path,
                                 "--wy7", root / "libstrata-dspine2-wy7.so"], stdout=subprocess.PIPE, text=True)
        try:
            assert proc.stdout.readline().strip() == "READY cuda"
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(12)
                conn.connect(str(path))
                conn.sendall(bytes(handle) + struct.pack("<6Q", size, head, boundary, recurrent, qsa, ids))
                assert conn.recv(1) == b"K"
                for length in (32, 96):
                    conn.sendall(struct.pack("<ii", 1045, length))
                    assert conn.recv(1) == b"K"
                    out = proposals.tolist()
                    assert all(0 <= token < 248320 for token in out) and len(set(out)) > 1, out
                    print(proc.stdout.readline().strip(), out, flush=True)
                conn.sendall(struct.pack("<ii", -1, 0))
                assert conn.recv(1) == b"K"
            print("Real checkpoint native WY7 worker, device state and GPU proposals verified")
        finally:
            proc.terminate()
            proc.wait(timeout=8)
    del buffer, proposals
finally:
    check(lib.cudaFree(pointer), "free")
