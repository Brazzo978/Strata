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
