"""Read-only CUDA IPC state views and a native WY7 forward for the Volta experiment."""
import ctypes
import os
from pathlib import Path
import struct
import time

import torch

from reference import DraftInputs, QSA_LAYERS, GDN_LAYERS
from serve_draft import AUX, BOUNDARY, H, VOCAB


class CudaHandle(ctypes.Structure):
    _fields_ = [("bytes", ctypes.c_char * 64)]


class CudaView:
    def __init__(self, pointer, shape, typestr):
        self.__cuda_array_interface__ = {
            "shape": shape, "strides": None, "typestr": typestr,
            "data": (pointer, False), "version": 3,
        }


class SharedState:
    def __init__(self, handle, offsets, device):
        path = os.environ.get("STRATA_DSPINE2_CUDART", "/usr/local/cuda/lib64/libcudart.so.12")
        self.lib = ctypes.CDLL(path)
        self.lib.cudaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), CudaHandle, ctypes.c_uint]
        self.lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        imported = ctypes.c_void_p()
        check(self.lib.cudaIpcOpenMemHandle(ctypes.byref(imported), CudaHandle.from_buffer_copy(handle), 1),
              "import CUDA IPC allocation")
        self.ptr = imported.value
        size, head, boundary, recurrent, qsa, ids = offsets
        try:
            assert 0 <= head < boundary < recurrent < qsa < ids < size and ids + 28 <= size
            self.device = device
            self.head = self.tensor(head, (H,), "<f4")
            self.taps = self.tensor(boundary, (3, 7, H), "<f4")
            self.recurrent = self.tensor(recurrent, (2, 128, 32, 128), "<f4")
            self.qsa = self.tensor(qsa, (5, 2, 512, 2, 4, 256), "<f2")
            self.ids = self.tensor(ids, (7,), "<i4")
            self.valid = torch.ones(3, dtype=torch.bool, device=device)
        except BaseException:
            self.close()
            raise

    def tensor(self, offset, shape, typestr):
        pointer = self.ptr + offset
        view = torch.as_tensor(CudaView(pointer, shape, typestr), device=self.device)
        if view.data_ptr() != pointer:
            raise RuntimeError("CUDA IPC tensor view unexpectedly copied")
        return view

    def close(self):
        for name in ("head", "taps", "recurrent", "qsa", "ids", "valid"):
            if hasattr(self, name):
                delattr(self, name)
        check(self.lib.cudaIpcCloseMemHandle(ctypes.c_void_p(self.ptr)), "close CUDA IPC allocation")

    def inputs(self, anchor, cells):
        if not (0 <= anchor < VOCAB and 3 <= cells <= 2048):
            raise ValueError("invalid CUDA IPC window")
        raw = dict(zip(GDN_LAYERS, self.recurrent.unbind(0), strict=True))
        state = {layer: x.permute(1, 2, 0) for layer, x in raw.items()}
        pages = (cells + 3) // 4
        pools = self.qsa[:, :, :pages].transpose(3, 4).flatten(2, 3)[:, :, :cells]
        return DraftInputs(anchor, cells, self.head, self.taps[-1, AUX, :],
                           {layer: self.taps[:, tap, :].contiguous()
                            for layer, tap in zip(GDN_LAYERS, BOUNDARY, strict=True)},
                           self.valid, state,
                           {layer: pools[i, 0] for i, layer in enumerate(QSA_LAYERS)},
                           {layer: pools[i, 1] for i, layer in enumerate(QSA_LAYERS)}, raw)


def check(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation}: CUDA error {status}")


class NativeWY7:
    def __init__(self, library):
        self.lib = ctypes.CDLL(str(Path(library).resolve()))
        self.fn = self.lib.strata_wy7
        self.fn.restype = ctypes.c_int
        self.fn.argtypes = [ctypes.c_void_p] * 8

    def __call__(self, q, k, v, g, beta, state):
        q, k, v, g, beta = tuple(t.contiguous() for t in (q, k, v, g, beta))
        out = torch.empty_like(v)
        stream = torch.cuda.current_stream(q.device)
        check(self.fn(*(t.data_ptr() for t in (q, k, v, g, beta, state, out)), stream.cuda_stream),
              "launch WY7")
        return out


def serve_connection(connection, model, read_exact):
    handle = read_exact(connection, 64)
    layout = struct.unpack("<6Q", read_exact(connection, 48))
    state = SharedState(handle, layout, model.device)
    connection.sendall(b"K")
    normal_end = False
    try:
        while True:
            anchor, cells = struct.unpack("<ii", read_exact(connection, 8))
            if anchor == -1:
                normal_end = True
                break
            start = time.perf_counter()
            result = model.draft(state.inputs(anchor, cells))
            state.ids.copy_(result.tokens)
            torch.cuda.current_stream(model.device).synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            connection.sendall(b"K")
            print(f"draft cells={cells} ms={elapsed:.3f} transport=cuda-ipc wy7=2", flush=True)
    finally:
        torch.cuda.current_stream(model.device).synchronize()
        state.close()
        if normal_end:
            connection.sendall(b"K")
