# Qwen4 DSpine2 causal-spine golden fixture

This fixture models the fused causal spine between the input bridge projections
and the downstream writeback projection. The checkpoint uses seven proposal
positions with eight heads and a 512-element spine. The two fixtures cover the
first hop and a later recurrent hop.

The NumPy online reference follows Tencent's
[fused causal spine](https://github.com/Tencent/DSpine/blob/63d70e56a381c0e11c648a1a57746f9bbdb273a7/sglang_dspine/qwen4/kernels.py#L1348-L1423).
The independent dense FP64 oracle uses a triangular mask and stable softmax.
The [model loop](https://github.com/Tencent/DSpine/blob/63d70e56a381c0e11c648a1a57746f9bbdb273a7/sglang_dspine/models/qwen4_dspine2.py#L1731-L1803)
shows the input packing, recurrent alias and steering outputs.

Run with Python and NumPy.

    python -m unittest -v test_spine_bridge
    python spine_bridge.py --export spine-golden-warm.bin
    python spine_bridge.py --cold --export spine-golden-cold.bin

Both files contain synthetic data in little-endian row-major order. The four
uint32 header elements are batch, embedding stride, has previous state, and
has steering. The shipped files use batch 2 and embedding stride 2560.
The binary has no padding.

| Field | Type | Shape and condition |
| --- | --- | --- |
| hn | BF16 bits | [batch, 7, 1536] |
| en | BF16 bits | [batch, 7, embedding stride] |
| previous state | FP32 | [batch, 7, 512], if flagged |
| ALiBi | FP32 | [8, 7, 7] |
| gate bias | FP32 | [512] |
| recurrence bias | FP32 | [512] |
| expected u_next | FP32 | [batch, 7, 512] |
| expected u_mod | BF16 bits | [batch, 7, 512] |
| expected steer_in | BF16 bits | [batch, 7, 1024], if flagged |

Expected FP32 u_next matches at atol=2e-6 and rtol=2e-6. For these values, BF16
u_mod and the recurrent half of steer_in match within one BF16 ULP. The first
half of steer_in copies the input embedding latent bit for bit.

The tests cover causal masking, request isolation, recurrence, the optional
steering path, round-to-nearest-even conversion and binary layout. The fixture
provides expected results for this kernel's mathematical contract. A native
runner can verify CUDA outputs against the binary. The complete drafter also
needs the codebook projection, embeddings, target-state capture, writeback and
native verifier.
