"""Experimental single-request draft worker for the Qwen4 Volta fork."""
import argparse
import os
from pathlib import Path
import socket
import struct
import time

import numpy as np
import torch

from reference import DraftInputs, DSpine2Reference, QSA_LAYERS, GDN_LAYERS

AUX = (0, 1, 2, 3, 5)
BOUNDARY = (4, 6)
H = 2048
VOCAB = 248320
MAGIC = 0x32505344


def export_tables(gguf_path, output):
    from gguf import GGUFReader, dequantize
    from safetensors.torch import save_file

    names = ("token_embd.weight", "output.weight")
    tables = {}
    for tensor in GGUFReader(gguf_path).tensors:
        if tensor.name not in names:
            continue
        if tuple(tensor.shape) != (H, VOCAB):
            raise ValueError(f"{tensor.name}: Qwen4 table shape mismatch")
        dest = torch.empty((VOCAB, H), dtype=torch.bfloat16)
        for start in range(0, VOCAB, 2048):
            end = min(start + 2048, VOCAB)
            dest[start:end] = torch.from_numpy(dequantize(tensor.data[start:end], tensor.tensor_type))
        tables[tensor.name] = dest
    if set(tables) != set(names):
        raise ValueError("Both vocabulary tables are required")
    temporary = output.with_suffix(".tmp")
    save_file(tables, temporary)
    os.replace(temporary, output)


def read_exact(connection, count):
    data = bytearray(count)
    received = 0
    while received < count:
        size = connection.recv_into(memoryview(data)[received:])
        if not size:
            raise ConnectionError("Target closed the request early")
        received += size
    return data


def inputs(connection, device):
    magic, anchor, cells = struct.unpack("<Iii", read_exact(connection, 12))
    if magic != MAGIC or not (0 <= anchor < VOCAB and 3 <= cells <= 2048):
        raise ValueError("Invalid target state header")

    def tensor(shape, dtype="<f4"):
        raw = read_exact(connection, np.prod(shape).item() * np.dtype(dtype).itemsize)
        return torch.from_numpy(np.frombuffer(raw, dtype=dtype).reshape(shape))

    hidden = tensor((H,))
    taps = tensor((3, 7, H))
    state = {
        layer: tensor((128, 32, 128)).permute(1, 2, 0).contiguous().to(device)
        for layer in GDN_LAYERS
    }
    keys, values = {}, {}
    pages = (cells + 3) // 4
    for layer in QSA_LAYERS:
        for dest in (keys, values):
            pool = tensor((pages, 2, 4, 256), "<f2")
            dest[layer] = pool.transpose(1, 2).reshape(-1, 2, 256)[:cells].to(device)
    return DraftInputs(anchor, cells, hidden.to(device), taps[-1, AUX, :].to(device),
                       {layer: taps[:, tap, :].contiguous().to(device)
                        for layer, tap in zip(GDN_LAYERS, BOUNDARY, strict=True)},
                       torch.ones(3, dtype=torch.bool, device=device), state, keys, values)


def serve(args):
    from safetensors.torch import load_file

    tables = load_file(args.tables)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    model = DSpine2Reference(args.checkpoint, tables["token_embd.weight"],
                             tables["output.weight"], device=args.device)
    del tables
    if args.wy7:
        from gpu_draft import NativeWY7, serve_connection
        model.native_wy7 = NativeWY7(args.wy7)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(args.socket))
        try:
            listener.listen(1)
            print(f"READY {model.device}", flush=True)
            with torch.inference_mode():
                while True:
                    connection, _ = listener.accept()
                    with connection:
                        connection.settimeout(30)
                        if args.wy7:
                            serve_connection(connection, model, read_exact)
                            continue
                        state = inputs(connection, model.device)
                        start = time.perf_counter()
                        result = model.draft(state)
                        elapsed = (time.perf_counter() - start) * 1000
                        connection.sendall(struct.pack("<7i", *result.tokens))
                        print(f"draft cells={state.position} ms={elapsed:.3f} tokens={result.tokens}", flush=True)
        finally:
            args.socket.unlink(missing_ok=True)


parser = argparse.ArgumentParser(description=__doc__)
cmd = parser.add_subparsers(dest="action", required=True)
export = cmd.add_parser("export-tables")
export.add_argument("gguf", type=Path)
export.add_argument("output", type=Path)
worker = cmd.add_parser("serve")
worker.add_argument("checkpoint", type=Path)
worker.add_argument("tables", type=Path)
worker.add_argument("socket", type=Path)
worker.add_argument("--device", default="cuda")
worker.add_argument("--threads", type=int, default=4)
worker.add_argument("--wy7", type=Path)
if __name__ == "__main__":
    args = parser.parse_args()
    if args.action == "export-tables":
        export_tables(args.gguf, args.output)
    else:
        serve(args)
