# Qwen4 DSpine2-b8 Volta experiment

The experimental Strata binary uses `STRATA_DSPINE2_SOCKET` to connect its serial
greedy verifier to `serve_draft.py` over a private Unix socket. Use a short
text-only Qwen4-35B-A3B request, four split stages, `--spec 8`, fully resident
private FP16 KV, and no MTP, DFlash2, suffix drafts or pipelined windows. The
first three verifier windows establish the GDN boundary histories.

The worker uses the Tencent Qwen4-35B-A3B-DSpine2-b8 checkpoint and converts the
same target GGUF embedding/head to BF16 with its `export-tables` command.
`reference.py` is adapted from Infernix commit
`1dc8c1175439ccf28ea77d0b01911e154b18fd64`, under Apache-2.0
(`LICENSE.infernix`). The full-vocabulary projection converts its weight shards
to FP32 in chunks to bound temporary memory on a 16 GiB card.

The readbacks, socket round-trip and eager FP32 forward are part of the measured
decode time. Supported context is at most 2048 tokens. Production Q4 or streamed
KV, longer contexts and parallel requests require additional implementation.

## CUDA IPC and native WY7

Compile the kernel with the CUDA compiler used by the Strata build:

    nvcc -O3 -arch=sm_70 -shared -Xcompiler -fPIC wy7.cu -o libstrata-dspine2-wy7.so

Start the local worker using its existing checkpoint, tables and socket
arguments, with an additional option:

    --wy7 /absolute/path/to/libstrata-dspine2-wy7.so

For this worker the engine requires both STRATA_DSPINE2_SOCKET and
STRATA_DSPINE2_GPU=1. The worker must see the physical GPU holding the last
target stage. The engine requires CUDA peer access from each other stage to
that board and back. The Unix socket carries the CUDA IPC handle, layout
metadata, anchor, context length, and completion notifications. The tapped
activations, FP16 QSA KV, FP32 GDN state and seven proposals live in VRAM.
The verifier stages its embedding tokens from the GPU proposals and only
mirrors the proposal IDs on the host for PLE prefetch, acceptance and commit.

WY7 handles the two in-block recurrence readers in CUDA with FP32 accumulation
and BF16 rounding at the same state-product inputs as the reference. It never
updates the target's GDN state. The remaining layers still use Torch on CUDA,
including batched QSA heads and the causal tail. The host-transport reference
worker is still available through its original invocation.
